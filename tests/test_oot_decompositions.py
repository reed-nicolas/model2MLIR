"""An out-of-tree lowering can retain typed tuple results, tensor positions, and scalar arguments."""
import hashlib

import pytest
import torch
from safetensors.torch import load_file
from xdsl.dialects.tensor import CastOp
from xdsl.ir import Dialect
from xdsl.irdl import IRDLOperation, irdl_op_definition, operand_def, result_def
from xdsl.utils.exceptions import ParseError

from m2m import convert
from m2m.bundle import validate_bundle
from m2m.capture import CaptureError, capture
from m2m.ir.decompositions import DecompResult
from m2m.ir.text import parse_module
from m2m.workload import Program, Workload


library = torch.library.Library("m2m_test", "FRAGMENT")
library.define("reverse_pair(Tensor left, str tag, *, Tensor right) -> (Tensor, Tensor)")


@torch.library.impl(library, "reverse_pair", "CompositeExplicitAutograd")
def reverse_pair(left, tag, *, right):
    return right.clone(), left.clone()


@torch.library.register_fake("m2m_test::reverse_pair")
def fake_pair(left, tag, *, right):
    return torch.empty_like(right), torch.empty_like(left)


def test_external_multi_result_source_reaches_distinct_returns():
    class Pair(torch.nn.Module):
        def forward(self, lhs, rhs):
            return torch.ops.m2m_test.reverse_pair(lhs, "both", right=rhs)

    def lower(operands, meta, name):
        assert name == "reverse_pair"
        assert meta["_fx_schema"].name == "m2m_test::reverse_pair"
        assert meta["_fx_args"][1] == "both"
        lhs, rhs = operands
        assert meta["_fx_ssa_args"] == {0: lhs, 2: rhs}
        assert meta["_fx_result_types"] == (rhs.type, lhs.type)
        return DecompResult(ops=[], result=rhs, results=[rhs, lhs], region_ids=[])

    args = torch.ones(3, dtype=torch.int32), torch.zeros(2, 4)
    result = convert(Pair(), args, decompositions={"m2m_test.reverse_pair.default": lower})
    result.module.verify()
    assert result.opaque_calls == {}
    function = next(op for op in result.module.walk() if op.name == "func.func")
    assert list(function.body.block.last_op.operands) == list(function.body.block.args)[::-1]


@irdl_op_definition
class ReversePairOp(IRDLOperation):
    name = "m2m_test.reverse_pair"
    left = operand_def()
    right = operand_def()
    first = result_def()
    second = result_def()


def test_bundle_verifies_registered_provider_operations(tmp_path, monkeypatch):
    class Pair(torch.nn.Module):
        def forward(self, lhs, rhs):
            return torch.ops.m2m_test.reverse_pair(lhs, "typed", right=rhs)

    def lower(operands, meta, name):
        op = ReversePairOp.create(operands=operands, result_types=meta["_fx_result_types"])
        return DecompResult(ops=[op], result=op.first, results=list(op.results))

    dialect = Dialect("m2m_test", [ReversePairOp], [])
    inputs = (torch.tensor([0, 126, 254], dtype=torch.uint8), torch.ones(2))
    config = {"schema": "m2m.workload", "name": "extension", "entry": "model:build"}
    (tmp_path / "workload.toml").write_text('schema = "m2m.workload"\n')
    workload = Workload("extension", tmp_path, "model:build", 0, {}, config=config)
    monkeypatch.setattr(Workload, "build", lambda self, *, seed: [Program("forward", Pair(), inputs)])
    root = capture(workload, format="as_authored", out=tmp_path / "capture",
                   decompositions={"m2m_test.reverse_pair.default": lower}, dialects=(dialect,))
    (program,) = validate_bundle(root, dialects=(dialect,))["programs"]
    assert not program["census"]["opaque_calls"]
    assert program["arguments"][0]["dtype"] == program["results"][1]["dtype"] == "ui8"
    assert "tensor<3xi8>" in (root / program["dir"] / "model.mlir").read_text()
    with pytest.raises(ParseError, match="Operation m2m_test.reverse_pair is not registered"):
        validate_bundle(root)


def test_external_rule_keeps_original_source_site_in_emitted_ir():
    class Pair(torch.nn.Module):
        def forward(self, lhs, rhs):
            return torch.ops.m2m_test.reverse_pair(lhs, "source", right=rhs)

    source_sites = []

    def lower(operands, meta, name):
        source_sites.extend(meta["_original_sites"])
        lhs, rhs = operands
        casts = [CastOp(value, value.type) for value in (rhs, lhs)]
        values = [cast.dest for cast in casts]
        return DecompResult(ops=casts, result=values[0], results=values)

    args = (torch.ones(3, dtype=torch.int32), torch.zeros(2, 4))
    target = "m2m_test.reverse_pair.default"
    result = convert(torch.export.export(Pair(), args), args, decompositions={target: lower})
    (site,) = result.original_aten_sites
    assert site["overload"] == target
    assert site["schema"] == str(torch.ops.m2m_test.reverse_pair.default._schema)
    assert site["args"][1] == "source"
    assert site["kwargs"]["right"]["shape"] == ["2", "4"]
    assert source_sites == [site["site"]]
    assert site["decomposed_nodes"] == ["reverse_pair", "getitem", "getitem_1"]
    module = parse_module(result.mlir_text)
    module.verify()
    casts = [op for op in module.walk() if isinstance(op, CastOp)]
    assert len(casts) == 2
    assert [[attr.data for attr in op.attributes["prov.original_sites"]] for op in casts] == [source_sites] * 2


@pytest.mark.parametrize("failure", ["missing", "swapped", "wrong_primary", "exception"])
def test_external_rule_refuses_invalid_result_abi(failure):
    class Pair(torch.nn.Module):
        def forward(self, lhs, rhs):
            return torch.ops.m2m_test.reverse_pair(lhs, "typed", right=rhs)

    def lower(operands, meta, name):
        lhs, rhs = operands
        if failure == "missing":
            return DecompResult(result=rhs)
        if failure == "swapped":
            return DecompResult(result=lhs, results=[lhs, rhs])
        if failure == "wrong_primary":
            return DecompResult(result=lhs, results=[rhs, lhs])
        raise TypeError("unsupported provider signature")

    args = (torch.ones(3, dtype=torch.int32), torch.zeros(2, 4))
    with pytest.raises(ValueError, match="Out-of-tree decomposition m2m_test.reverse_pair.default"):
        convert(Pair(), args, decompositions={"m2m_test.reverse_pair.default": lower})


def test_capture_saved_authored_export_with_typed_rule(tmp_path, monkeypatch):
    class Dropout(torch.nn.Module):
        def forward(self, x):
            return torch.dropout(x, 0.0, False)

    class Authored(torch.nn.Module):
        def __init__(self, codes, exponents):
            super().__init__()
            self.register_buffer("codes", codes)
            self.register_buffer("exponents", exponents, persistent=False)
            self.dropout = Dropout()

        def forward(self, x):
            codes, exponents = torch.ops.m2m_test.reverse_pair(self.exponents, "raw", right=self.codes)
            return self.dropout(x), codes, exponents

    raw = torch.tensor([0, 128, 1, 56, 126, 255], dtype=torch.uint8)
    exponents = torch.tensor([-4, 2], dtype=torch.int32)
    args = (torch.tensor([-0.0, 1.0], dtype=torch.bfloat16),)
    source = torch.export.export(Authored(raw.view(torch.float8_e4m3fn), exponents), args,
                                 preserve_module_call_signature=("dropout",))
    archive = tmp_path / "authored.pt2"
    torch.export.save(source, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    restored = torch.export.load(archive)
    original_graph = str(restored.graph)
    original_signature = str(restored.graph_signature)
    assert len(restored.module_call_graph) == 2
    config = {"schema": "m2m.workload", "name": "authored", "entry": "model:build"}
    (tmp_path / "workload.toml").write_text('schema = "m2m.workload"\nname = "authored"\nentry = "model:build"\n')
    workload = Workload("authored", tmp_path, "model:build", 0, {}, config=config)
    monkeypatch.setattr(Workload, "build", lambda self, *, seed: [Program("forward", restored, args)])

    rejected = tmp_path / "unlowered"
    with pytest.raises(CaptureError, match="opaque calls"):
        capture(workload, format="as_authored", out=rejected)
    assert not rejected.exists()

    calls = []

    def lower(operands, meta, name):
        calls.append(name)
        lhs, rhs = operands
        assert meta["_fx_args"][1] == "raw"
        assert meta["_fx_ssa_args"] == {0: lhs, 2: rhs}
        assert meta["_fx_result_types"] == (rhs.type, lhs.type)
        return DecompResult(ops=[], result=rhs, results=[rhs, lhs], region_ids=[])

    bundle = capture(workload, format="as_authored", out=tmp_path / "bundle",
                     decompositions={"m2m_test.reverse_pair.default": lower})
    assert calls == ["reverse_pair"]
    (program,) = validate_bundle(bundle)["programs"]
    directory = bundle / program["dir"]
    weights = load_file(directory / "weights.safetensors")
    state = {row["target"]: weights[row["key"]] for row in program["arguments"] if row["kind"] == "buffer"}
    assert torch.equal(state["codes"].view(torch.uint8), raw)
    assert torch.equal(state["exponents"], exponents)
    outputs = load_file(directory / "outputs.safetensors")
    assert torch.equal(outputs["out0"].view(torch.uint16), args[0].view(torch.uint16))
    assert torch.equal(outputs["out1"].view(torch.uint8), raw)
    assert torch.equal(outputs["out2"], exponents)
    assert str(restored.graph) == original_graph
    assert str(restored.graph_signature) == original_signature
    assert len(restored.module_call_graph) == 2
    assert torch.equal(restored.state_dict["codes"].view(torch.uint8), raw)
    assert torch.equal(restored.constants["exponents"], exponents)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == digest


def test_saved_export_with_state_mutation_is_refused_before_replay(tmp_path, monkeypatch):
    class Mutates(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("value", torch.zeros(2))

        def forward(self, x):
            self.value.add_(x)
            return self.value

    args = (torch.ones(2),)
    source = torch.export.export(Mutates(), args)
    assert not source.graph_signature.buffers_to_mutate
    workload = Workload("mutates", tmp_path, "model:build", 0, {})
    monkeypatch.setattr(Workload, "build", lambda self, *, seed: [Program("forward", source, args)])
    out = tmp_path / "bundle"
    with pytest.raises(CaptureError, match="mutations"):
        capture(workload, format="as_authored", out=out)
    assert not out.exists()
    assert torch.equal(source.state_dict["value"], torch.zeros(2))


def test_saved_export_keeps_builtin_placeholder_name(tmp_path):
    inputs = (torch.ones(2, 3),)
    source = torch.export.export(torch.nn.Linear(3, 2), inputs)
    archive = tmp_path / "linear.pt2"
    torch.export.save(source, archive)
    restored = torch.export.load(archive)
    (user_input,) = restored.graph_signature.user_inputs
    assert user_input == "input"
    result = convert(restored, inputs)
    assert result.opaque_calls == {}
    result.module.verify()
    assert result.arguments[-1].name == user_input
    assert restored.graph_signature.user_inputs == (user_input,)
