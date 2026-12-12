"""A backend's own quantizer and scaled product import as contract operations with the types it declares."""
from typing import Optional

import pytest
import torch

from m2m import contract_tile
from m2m.api import convert
from m2m.bundle import _tensor_entry
from m2m.contract_tile import Binding, BindingError, bind_operator
from m2m.ir.contract import ContractMapOp, ContractQuantizeOp, ContractScaledTileOp
from m2m.ir.import_fx import fx_to_xdsl
from m2m.ir.text import parse_module

PINS = dict(unit="example", design_sha256="1" * 64)
CODES, SCALE = "tensor<2x4xf8E4M3FN>", "tensor<1x1xui8>"


@torch.library.custom_op("m2m_bind_test::quantize", mutates_args=())
def quantize(x: torch.Tensor, exponent: Optional[int]) -> tuple[torch.Tensor, torch.Tensor]:
    codes = (x * 2.0 ** -exponent).to(torch.float8_e4m3fn).view(torch.uint8)
    return codes, torch.tensor(exponent, dtype=torch.int32)


@quantize.register_fake
def _(x, exponent):
    return x.new_empty(x.shape, dtype=torch.uint8), x.new_empty((), dtype=torch.int32)


@torch.library.custom_op("m2m_bind_test::scaled_mm", mutates_args=())
def scaled_mm(x: torch.Tensor, x_exp: torch.Tensor, w: torch.Tensor, w_exp: torch.Tensor,
              bias: Optional[torch.Tensor]) -> torch.Tensor:
    decode = lambda codes, exp: codes.view(torch.float8_e4m3fn).float() * torch.exp2(exp.float())  # noqa: E731
    product = (decode(x, x_exp) @ decode(w, w_exp).T).to(torch.bfloat16)
    return product if bias is None else product + bias


@scaled_mm.register_fake
def _(x, x_exp, w, w_exp, bias):
    return x.new_empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16)


def declare_quantize(args, kwargs, *, operand="tensor<2x4xbf16>"):
    x, exponent = args
    return Binding(**PINS, mapping="quantize", contract_sha256="2" * 64, operands=(0,), operand_types=(operand,),
                   result_types=(CODES, SCALE), configuration={"scale_code": exponent + 127})


def declare_product(args, kwargs):
    return Binding(**PINS, mapping="product", contract_sha256="3" * 64, operands=(0, 1, 2, 3, 4),
                   operand_types=(CODES, SCALE, "tensor<3x4xf8E4M3FN>", "tensor<3x1xi32>", "tensor<3xbf16>"),
                   result_types=("tensor<2x3xbf16>",))


class Model(torch.nn.Module):
    def __init__(self, call=None):
        super().__init__()
        self.register_buffer("w", torch.tensor([[0x38, 0x40, 0xB8, 0x00]] * 3, dtype=torch.uint8))
        self.register_buffer("w_exp", torch.tensor([[-1], [0], [1]], dtype=torch.int32))
        self.bias = torch.nn.Parameter(torch.ones(3, dtype=torch.bfloat16))
        self.call = call or (lambda m, codes, exp: scaled_mm(codes, exp, m.w, m.w_exp, m.bias))

    def forward(self, x):
        codes, exponent = quantize(x, -3)
        return torch.relu(self.call(self, codes, exponent))


@pytest.fixture(autouse=True)
def bindings(monkeypatch):
    monkeypatch.setattr(contract_tile, "_bindings", {})
    bind_operator(torch.ops.m2m_bind_test.quantize.default, "quantize", declare_quantize)
    bind_operator(torch.ops.m2m_bind_test.scaled_mm.default, "scaled_tile", declare_product)


ARGS = (torch.linspace(-1, 1, 8, dtype=torch.bfloat16).reshape(2, 4),)


def _convert(model):
    return convert(torch.export.export(model, ARGS), ARGS)


def test_bound_calls_take_the_types_their_contracts_declare():
    graph = _convert(Model())
    assert not graph.opaque_calls
    module = parse_module(graph.mlir_text)
    module.verify()
    [quantizer] = [op for op in module.walk() if isinstance(op, ContractQuantizeOp)]
    [product] = [op for op in module.walk() if isinstance(op, ContractScaledTileOp)]
    assert [str(r.type) for r in quantizer.results] == [CODES, SCALE]
    assert quantizer.configuration.data["scale_code"].value.data == 124
    assert product.lhs is quantizer.codes and product.lhs_scale is quantizer.scale and product.bias is not None
    assert (product.mapping.data, product.contract_sha256.data) == ("product", "3" * 64)
    weight = next(a for a in graph.arguments if a.target == "w")
    assert str(product.rhs.type) == "tensor<3x4xf8E4M3FN>" == f"tensor<3x4x{_tensor_entry(weight.value)['dtype']}>"
    assert torch.equal(weight.value.view(torch.uint8), Model().w)


def test_an_elementwise_call_binds_as_a_map(monkeypatch):
    bind_operator(torch.ops.aten.relu.default, "map", lambda args, kwargs: Binding(
        **PINS, mapping="rectify", contract_sha256="4" * 64, operands=(0,), operand_types=("tensor<2x3xbf16>",),
        result_types=("tensor<2x3xbf16>",)))
    graph = _convert(Model())
    assert not graph.opaque_calls
    module = parse_module(graph.mlir_text)
    module.verify()
    [product] = [op for op in module.walk() if isinstance(op, ContractScaledTileOp)]
    [rectify] = [op for op in module.walk() if isinstance(op, ContractMapOp)]
    assert rectify.input is product.output and rectify.mapping.data == "rectify"
    assert not any(op.name == "linalg.generic" for op in module.walk())


def test_a_declaration_may_leave_a_call_unbound(monkeypatch):
    monkeypatch.setattr(contract_tile, "_bindings", {})
    bind_operator(torch.ops.m2m_bind_test.quantize.default, "quantize", lambda args, kwargs: None)
    assert "m2m_bind_test_quantize_default" in _convert(Model()).opaque_calls


def test_a_keyword_operand_is_refused():
    exported = torch.export.export(Model(), ARGS)
    node = next(n for n in exported.graph.nodes if n.target == torch.ops.m2m_bind_test.scaled_mm.default)
    node.kwargs, node.args = {"bias": node.args[4]}, node.args[:4]
    with pytest.raises(BindingError, match="operand 4 is passed by keyword"):
        fx_to_xdsl(exported)


def test_a_none_operand_is_refused():
    with pytest.raises(BindingError, match="operand 4 is None"):
        _convert(Model(lambda m, codes, exp: scaled_mm(codes, exp, m.w, m.w_exp, None)))


def test_an_operand_of_another_type_is_refused(monkeypatch):
    monkeypatch.setitem(contract_tile._bindings, "m2m_bind_test.quantize.default",
                        ("quantize", lambda args, kwargs: declare_quantize(args, kwargs, operand="tensor<2x4xf32>")))
    with pytest.raises(BindingError, match="operand 0 is tensor<2x4xbf16>, the contract declares tensor<2x4xf32>"):
        _convert(Model())


def test_an_argument_of_another_width_is_refused():
    model = Model()
    model.w_exp = model.w_exp.to(torch.int16)
    with pytest.raises(BindingError, match="operand 3 is tensor<3x1xi16>, the contract declares tensor<3x1xi32>"):
        _convert(model)


def test_a_result_read_outside_the_contracts_as_another_type_is_refused():
    with pytest.raises(BindingError, match="result 1 is read as tensor<i32>, the contract declares tensor<1x1xui8>"):
        _convert(Model(lambda m, codes, exp: scaled_mm(codes, exp, m.w, m.w_exp, m.bias) + exp))


def test_binding_refuses_a_conflicting_contract_and_an_unknown_kind():
    op = torch.ops.m2m_bind_test.quantize.default
    with pytest.raises(ValueError, match="different contract"):
        bind_operator(op, "quantize", declare_product)
    with pytest.raises(ValueError, match="unknown contract kind"):
        bind_operator(op, "dequantize", declare_quantize)


def test_a_declaration_with_the_wrong_operand_or_result_count_is_refused(monkeypatch):
    one_result = lambda args, kwargs: Binding(**{**vars(declare_quantize(args, kwargs)), "result_types": (CODES,)})  # noqa: E731
    monkeypatch.setitem(contract_tile._bindings, "m2m_bind_test.quantize.default", ("quantize", one_result))
    with pytest.raises(BindingError, match=r"quantize takes \(1,\) operands and 2 results"):
        _convert(Model())
