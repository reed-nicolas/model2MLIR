"""A backend's own quantizer and scaled product, bound to contract operations, import as such."""
import torch

from m2m.api import convert
from m2m.contract_tile import bind_operator
from m2m.ir.contract import ContractQuantizeOp, ContractScaledTileOp
from m2m.ir.text import parse_module


@torch.library.custom_op("m2m_bind_test::pow2_quantize", mutates_args=())
def pow2_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    exponent = torch.ceil(torch.log2(x.abs().amax().clamp_min(2.0 ** -126) / 127)).to(torch.int32)
    codes = torch.round(x / torch.exp2(exponent.float())).clamp(-127, 127).to(torch.int8)
    return codes, exponent


@pow2_quantize.register_fake
def _(x):
    return x.new_empty(x.shape, dtype=torch.int8), x.new_empty((), dtype=torch.int32)


@torch.library.custom_op("m2m_bind_test::scaled_mm", mutates_args=())
def scaled_mm(x: torch.Tensor, x_exp: torch.Tensor, w: torch.Tensor, w_exp: torch.Tensor,
              bias: torch.Tensor) -> torch.Tensor:
    product = (x.float() @ w.float().T) * torch.exp2((x_exp + w_exp).float())
    return product + bias


@scaled_mm.register_fake
def _(x, x_exp, w, w_exp, bias):
    return x.new_empty((x.shape[0], w.shape[0]), dtype=torch.float32)


def test_bound_quantizer_and_scaled_product():
    pins = ("example", "1" * 64)
    bind_operator(torch.ops.m2m_bind_test.pow2_quantize.default, "quantize", pins[0], "quantize",
                  pins[1], "2" * 64, operands=[0])
    bind_operator(torch.ops.m2m_bind_test.scaled_mm.default, "scaled_tile", pins[0], "product",
                  pins[1], "3" * 64, operands=[0, 1, 2, 3, 4])

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("w", torch.arange(12, dtype=torch.int8).reshape(4, 3))
            self.register_buffer("w_exp", torch.tensor(-3, dtype=torch.int32))
            self.bias = torch.nn.Parameter(torch.ones(4))

        def forward(self, x):
            codes, exponent = pow2_quantize(x)
            return torch.relu(scaled_mm(codes, exponent, self.w, self.w_exp, self.bias))

    args = (torch.linspace(-1, 1, 6).reshape(2, 3),)
    graph = convert(torch.export.export(Model(), args), args)
    assert not graph.opaque_calls
    module = parse_module(graph.mlir_text)
    module.verify()
    [quantize] = [op for op in module.walk() if isinstance(op, ContractQuantizeOp)]
    [product] = [op for op in module.walk() if isinstance(op, ContractScaledTileOp)]
    assert [str(r.type) for r in quantize.results] == ["tensor<2x3xi8>", "tensor<i32>"]
    assert product.lhs is quantize.codes and product.lhs_exponent is quantize.exponent
    assert product.seed is not None
    assert (quantize.unit.data, quantize.mapping.data, quantize.contract_sha256.data) == ("example", "quantize", "2" * 64)
    assert (product.mapping.data, product.design_sha256.data) == ("product", "1" * 64)


def test_binding_refuses_a_conflicting_contract():
    import pytest

    op = torch.ops.m2m_bind_test.pow2_quantize.default
    bind_operator(op, "quantize", "example", "quantize", "1" * 64, "2" * 64, operands=[0])
    with pytest.raises(ValueError, match="different contract"):
        bind_operator(op, "quantize", "example", "quantize", "1" * 64, "4" * 64, operands=[0])
    with pytest.raises(ValueError, match="unknown contract kind"):
        bind_operator(op, "dequantize", "example", "quantize", "1" * 64, "2" * 64, operands=[0])
