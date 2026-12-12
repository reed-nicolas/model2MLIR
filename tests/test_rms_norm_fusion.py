"""A decomposed BF16 RMSNorm becomes the single ``aten.rms_norm`` it computes."""

from __future__ import annotations

import pytest
import torch

from m2m.export import export_module, fuse_decomposed_rms_norms, prepare_program


class Decomposed(torch.nn.Module):
    def __init__(self, width, epsilon=1e-5, exponent=2, axis=-1, reuse=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(0.5, 1.5, width).to(torch.bfloat16))
        self.epsilon, self.exponent, self.axis, self.reuse = epsilon, exponent, axis, reuse

    def forward(self, x):
        dtype = x.dtype
        h = x.to(torch.float32)
        variance = h.pow(self.exponent).mean(self.axis, keepdim=True)
        normalized = h * torch.rsqrt(variance + self.epsilon)
        out = self.weight * normalized.to(dtype)
        return (out, h) if self.reuse else out


def _targets(program):
    return [str(node.target) for node in program.graph.nodes if node.op == "call_function"]


def _bits(value):
    return value.view(torch.int16)


@pytest.mark.parametrize("width,epsilon", [(2048, 1e-5), (960, 1e-5), (720, 1e-6), (33, 1e-5)])
def test_decomposed_norm_becomes_rms_norm_with_the_same_bits(width, epsilon):
    model = Decomposed(width, epsilon)
    x = (torch.randn(2, 7, width, generator=torch.Generator().manual_seed(width)) * 3).to(torch.bfloat16)
    x[0, 0, 0] = 0.0
    exported = export_module(model, (x,))
    assert list(fuse_decomposed_rms_norms(exported)) == ["rms_norm_default"]
    targets = _targets(exported)
    assert targets.count("aten.rms_norm.default") == 1
    assert not {"aten.mean.dim", "aten.rsqrt.default", "aten.pow.Tensor_Scalar"} & set(targets)
    norm = next(node for node in exported.graph.nodes if node.target is torch.ops.aten.rms_norm.default)
    assert norm.args[1:] == ([width], None, epsilon)
    assert torch.equal(_bits(exported.module()(x)), _bits(model(x)))
    prepared = prepare_program(exported, (x,))
    assert torch.equal(_bits(prepared.module()(x)), _bits(model(x)))


@pytest.mark.parametrize("change", [dict(exponent=3), dict(exponent=2.0), dict(axis=-2), dict(axis=None),
                                    dict(reuse=True)])
def test_other_graphs_are_unchanged(change):
    model = Decomposed(64, **change)
    x = torch.randn(4, 64).to(torch.bfloat16)
    exported = export_module(model, (x,))
    before = _targets(exported)
    assert fuse_decomposed_rms_norms(exported) == {}
    assert _targets(exported) == before


def test_float32_input_is_unchanged():
    model = Decomposed(64)
    x = torch.randn(4, 64)
    exported = export_module(model, (x,))
    assert fuse_decomposed_rms_norms(exported) == {}


def test_conversion_keeps_the_norm_and_its_mean_as_one_source_site():
    import m2m

    x = torch.randn(64, 2048).to(torch.bfloat16)
    result = m2m.convert(Decomposed(2048), (x,))
    tagged = [line for line in result.mlir_text.splitlines()
              if "tensor.empty" in line and "prov.original_sites" in line]
    norm = [line for line in tagged if '["rms_norm_default"]' in line]
    assert len(norm) == 8 and len(tagged) == 9
    assert any('prov.aten = "aten.mean.dim"' in line for line in norm)


class Chained(torch.nn.Module):
    def forward(self, x):
        for _ in range(2):
            h = x.to(torch.float32)
            x = (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
        return x


def test_chained_norms_returned_as_the_output_convert():
    import m2m

    model = Chained()
    x = (torch.randn(4, 64, generator=torch.Generator().manual_seed(1)) * 3).to(torch.bfloat16)
    exported = export_module(model, (x,))
    assert list(fuse_decomposed_rms_norms(exported)) == ["rms_norm_default", "rms_norm_default_1"]
    exported.validate()
    assert torch.equal(_bits(exported.module()(x)), _bits(model(x)))
    assert "rms_norm_default_1" in m2m.convert(model, (x,)).mlir_text
