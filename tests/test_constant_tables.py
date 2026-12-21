"""Closed FX tables become stored tensor arguments. Their consumers stay live."""

import hashlib

import pytest
import torch
from safetensors.torch import load_file, save_file

from m2m import convert
from m2m.api import _arguments
from m2m.bundle import BundleError, validate_bundle
from m2m.capture import capture
from m2m.ir.import_fx import FXImporter
from m2m.workload import Program, Workload


class Rotary(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("freq", torch.tensor([0.5, 0.25]), persistent=False)

    def forward(self, x):
        positions = torch.arange(4)
        angles = positions.unsqueeze(1) * self.freq
        cos = angles.cos().bfloat16()
        sin = angles.sin().bfloat16()
        return x * cos + x.neg() * sin


class Mask(torch.nn.Module):
    def forward(self, x):
        positions = torch.arange(4)
        keep = positions.unsqueeze(0) <= positions.unsqueeze(1)
        return x + torch.where(keep, torch.zeros((), dtype=x.dtype), torch.finfo(x.dtype).min)


class Frequencies(torch.nn.Module):
    def forward(self, timestep):
        table = torch.exp(torch.arange(4) * -0.125)
        return (timestep.unsqueeze(1) * table.unsqueeze(0)).sin()


def _bytes(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


@pytest.mark.parametrize("module,x,expected", [
    (Rotary(), torch.ones(4, 2, dtype=torch.bfloat16), ["to", "to_1"]),
    (Mask(), torch.ones(4, 4, dtype=torch.bfloat16), ["where"]),
    (Frequencies(), torch.ones(1), ["unsqueeze_1"]),
])
def test_folded_bytes_in_capture(module, x, expected, tmp_path, monkeypatch):
    exported = torch.export.export(module, (x,))
    reference = torch.fx.Interpreter(exported.graph_module, garbage_collect_values=False)
    reference.run(*exported._graph_module_flat_inputs((x,), {}))
    values = {n.name: t for n, t in reference.env.items()}

    (tmp_path / "workload.toml").write_text('schema = "m2m.workload"\n')
    program = Program("forward", exported, (x,))
    monkeypatch.setattr(Workload, "build", lambda self, *, seed: [program])
    workload = Workload("saved", tmp_path, "model:build", 0, {})
    root = capture(workload, format="as_authored", out=tmp_path / "bundle")
    (entry,) = validate_bundle(root)["programs"]
    sites = {s["site"]: s for s in entry["deployed_aten_sites"] if "folded_sha256" in s}
    for name, site in sites.items():
        assert site["folded_sha256"] == hashlib.sha256(_bytes(values[name])).hexdigest()
        assert not site["decomposed_nodes"]
    path = root / entry["dir"] / "weights.safetensors"
    weights = load_file(path)
    constants = {r["target"]: weights[r["key"]] for r in entry["arguments"] if r["kind"] == "constant"}
    assert set(constants) == {sites[name]["folded_target"] for name in expected}
    for name in expected:
        assert name in sites
        tensor = constants[sites[name]["folded_target"]]
        assert tensor.dtype == values[name].dtype and tensor.shape == values[name].shape
        assert _bytes(tensor) == _bytes(values[name])
    tensor.view(torch.uint8).reshape(-1)[0] ^= 1
    save_file(weights, path)
    with pytest.raises(BundleError, match="weights.safetensors sha256 differs"):
        validate_bundle(root)


def test_live_input_is_never_bound_from_the_example():
    result = convert(Frequencies(), (torch.zeros(1),))
    assert result.aten_ops["aten.sin.default"] == result.aten_ops["aten.mul.Tensor"] == 1
    live = torch.tensor([2.0])
    actual = result.exported_program.module()(live)
    assert _bytes(actual) == _bytes(Frequencies()(live))
    assert actual.count_nonzero()


def test_functionalized_buffer_update_stays_live():
    class Counter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("step", torch.zeros(4))

        def forward(self, x):
            value = self.step.cos()
            self.step.add_(1)
            return x + value

    args = (torch.zeros(4),)
    exported = torch.export.export(Counter(), args).run_decompositions({})
    assert "step" in exported.graph_signature.buffers_to_mutate.values()
    result = convert(exported, args)
    assert not any("folded_sha256" in site for site in result.original_aten_sites)
    module = result.exported_program.module()
    assert torch.equal(module(*args), torch.ones(4))
    assert torch.equal(module(*args), torch.ones(4).cos())


def test_shared_table_is_stored_once_before_views_and_casts():
    class Shared(torch.nn.Module):
        def forward(self, x):
            table = torch.arange(4).cos()
            return x * table.unsqueeze(0) + x * table.unsqueeze(1) + x * table.bfloat16()

    args = (torch.ones(4, 4),)
    result = convert(Shared(), args)
    assert [s["site"] for s in result.original_aten_sites if "folded_target" in s] == ["cos"]
    assert _bytes(result.exported_program.module()(*args)) == _bytes(Shared()(*args))


def test_rotation_still_reads_both_tables():
    x = torch.ones(4, 2, dtype=torch.bfloat16)
    result = convert(Rotary(), (x,))
    ep = result.exported_program
    assert result.aten_ops["aten.mul.Tensor"] == 2
    tables = [arg.value for arg in result.arguments if arg.kind == "constant"]
    assert len(tables) == 2
    for value in tables:
        saved = value.clone()
        value.zero_()
        assert _bytes(ep.module()(x)) != _bytes(Rotary()(x))
        value.copy_(saved)


def test_lifted_literal_can_feed_a_table():
    class Literal(torch.nn.Module):
        def forward(self, x):
            return x + torch.tensor([-1., 0.5]).exp()

    args = (torch.ones(2),)
    result = convert(Literal(), args)
    assert result.aten_ops == {"aten.add.Tensor": 1}
    assert _bytes(result.exported_program.module()(*args)) == _bytes(Literal()(*args))


def test_random_factory_is_not_a_constant():
    class Random(torch.nn.Module):
        def forward(self, x):
            return x + torch.rand(4).cos()

    result = convert(Random(), (torch.zeros(4),))
    assert not any("folded_sha256" in site for site in result.original_aten_sites)
    assert "aten.cos.default" in result.aten_ops


def test_get_attr_imports_the_backing_tensor():
    x = torch.ones(3)
    exported = torch.export.export(torch.nn.Identity(), (x,))
    value = torch.tensor([-0., 1., -2.])
    exported.graph_module.register_buffer("literal", value)
    output = next(n for n in exported.graph.nodes if n.op == "output")
    with exported.graph.inserting_before(output):
        attr = exported.graph.get_attr("literal")
        attr.meta["val"] = value
    output.args = ((attr,),)
    exported.graph_signature.output_specs[0].arg.name = attr.name
    module = FXImporter().import_graph(exported)
    constant, user = _arguments(exported, (x,))
    assert constant.kind == "constant" and _bytes(constant.value) == _bytes(value)
    assert user.kind == "input"
    assert "tensor.empty" not in str(module)
