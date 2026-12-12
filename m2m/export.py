"""PyTorch program capture: ``nn.Module`` -> decomposed ``torch.export`` program.

The FX importer consumes the result. Every step either succeeds or raises; a
failed export is never replaced by a different program.
"""

from __future__ import annotations

import copy
import operator
from typing import Any

import torch
from torch.fx.traceback import NodeSource, NodeSourceAction

from m2m.coverage import carry_lineage
from m2m.ir.export_decomps import export_gap_decompositions, inline_set_grad_hops

_HOP_FIXPOINT_LIMIT = 8
# Export errors that strict mode raises for valid inference programs (for example
# data-dependent image tile counts). Non-strict export keeps them as runtime guards.
_NON_STRICT_RETRY = ("FakeTensor", "GuardOnDataDependentSymNode", "data-dependent")


def is_exported_program(value: Any) -> bool:
    return hasattr(value, "graph_signature") and hasattr(value, "graph_module")


def copy_exported_program(exported: Any, *, memo: dict[int, Any] | None = None) -> Any:
    """Copy the graph and signature, sharing tensor payloads by default."""
    if memo is None:
        payloads = (*exported.state_dict.values(), *exported.constants.values(), exported.example_inputs)
        memo = {id(value): value for value in payloads}
    for module in exported.graph_module.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        graph = copy.deepcopy(module.graph, memo)
        for original, cloned in zip(module.graph.nodes, graph.nodes, strict=True):
            if cloned.name != original.name:
                cloned.name = original.name
                graph._graph_namespace._rename_object(cloned, original.name)
    return copy.deepcopy(exported, memo)


def export_module(model: torch.nn.Module, example_inputs: tuple[Any, ...]) -> Any:
    """Export ``model`` on CPU in inference mode."""
    model.eval()
    inputs = tuple(t.to("cpu") if isinstance(t, torch.Tensor) else t for t in example_inputs)
    try:
        return torch.export.export(model, inputs)
    except Exception as exc:  # noqa: BLE001 - retried once, otherwise re-raised
        if not any(marker in str(exc) for marker in _NON_STRICT_RETRY):
            raise
        return torch.export.export(model, inputs, strict=False)


def _inline_grad_regions(exported: Any) -> None:
    for _ in range(_HOP_FIXPOINT_LIMIT):
        if not inline_set_grad_hops(exported.graph_module, graph_signature=exported.graph_signature):
            return
        exported.validate()
    raise RuntimeError("grad-mode region inlining did not reach a fixed point")


# Operators the importer lowers as the framework kernel computes them, where Torch's reference
# decomposition rounds differently. ATen's silu_kernel divides once, x / (1 + exp(-x)); the
# decomposition x * sigmoid(x) rounds the sigmoid and then the product (1 to 3 ulp in FP32).
_FRAMEWORK_KERNELS = (torch.ops.aten.silu.default, torch.ops.aten.silu_.default)


def _decomposition_table(exported: Any) -> dict[Any, Any]:
    table = dict(torch.export.default_decompositions())
    for kernel in _FRAMEWORK_KERNELS:
        table.pop(kernel, None)
    table.update(export_gap_decompositions())
    default_assert = torch.ops.aten._assert_async.default
    if any(node.op == "call_function" and node.target is default_assert
           for module in exported.graph_module.modules()
           if isinstance(module, torch.fx.GraphModule)
           for node in module.graph.nodes):
        from m2m.ir.finite_checks import preserve_default_assert

        table[default_assert] = preserve_default_assert
    return table


def _drop_submodule_call_signatures(exported: Any) -> None:
    """Keep only the root call signature.

    Decomposition erases identity ops (inference dropout, no-op ``type_as``) that can
    appear as submodule call boundaries, which makes ``run_decompositions`` reject the
    stale signatures. Those signatures only serve ``torch.export.unflatten``; the
    imported MLIR is a single flat function, so they carry no information here.
    """
    entries = list(exported.module_call_graph)
    root = [entry for entry in entries if entry.fqn == ""]
    if len(root) == 1 and len(entries) > 1:
        exported._module_call_graph = root


_SIZE_CHECKS = {torch.ops.aten.sym_size.int, torch.ops.aten.sym_constrain_range_for_size.default,
                torch.ops.aten._assert_scalar.default, operator.ge, operator.le, operator.gt, operator.lt,
                operator.eq}


def _same_value(a: Any, b: Any) -> bool:
    """``a`` and ``b`` are one value: the same node, or one non-mutating op on the same values."""
    if a is b:
        return True
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(map(_same_value, a, b))
    if not (isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node)):
        return type(a) is type(b) and a == b
    return (a.op == b.op == "call_function" and a.target is b.target
            and isinstance(a.target, torch._ops.OpOverload) and not a.target._schema.is_mutable
            and a.kwargs == b.kwargs and _same_value(list(a.args), list(b.args)))


def _size_check_closure(node: Any) -> list[Any] | None:
    """``node`` and the size reads and assertions that only it feeds, or None if anything else reads it."""
    closure, pending = [node], [node]
    while pending:
        for user in pending.pop().users:
            if user in closure:
                continue
            if user.target not in _SIZE_CHECKS:
                return None
            closure.append(user)
            pending.append(user)
    return closure


def _masked_copies_to_select(exported: Any) -> int:
    """Rewrite ``dst[mask] = src[mask]`` as ``where(mask, src, dst)``.

    Export spells a boolean-mask copy as ``index_put(dst, [mask], index(src, [mask]))``,
    whose intermediate has a data-dependent length. When ``mask``, ``src`` and ``dst``
    have one shape, the dtypes agree and the copy does not accumulate, the result is
    exactly the static elementwise select. Size reads and assertions on the removed
    intermediate go with it; they constrain only that value.
    """
    graph = exported.graph
    index, index_put = torch.ops.aten.index.Tensor, torch.ops.aten.index_put.default
    rewritten = 0
    for node in list(graph.nodes):
        if node.target is not index_put or (len(node.args) > 3 and node.args[3]):
            continue
        destination, indices, values = node.args[:3]
        if (len(indices) != 1 or not isinstance(values, torch.fx.Node) or values.target is not index
                or len(values.args[1]) != 1 or not _same_value(indices[0], values.args[1][0])):
            continue
        mask, source = indices[0], values.args[0]
        tensors = [n.meta.get("val") for n in (mask, source, destination)]
        if (any(t is None for t in tensors) or tensors[0].dtype is not torch.bool
                or not tensors[0].shape == tensors[1].shape == tensors[2].shape
                or tensors[1].dtype is not tensors[2].dtype):
            continue
        with graph.inserting_before(node):
            select = graph.call_function(torch.ops.aten.where.self, (mask, source, destination))
        select.meta = dict(node.meta)
        node.replace_all_uses_with(select)
        graph.erase_node(node)
        closure = _size_check_closure(values)
        for dead in reversed(closure or []):
            graph.erase_node(dead)
        rewritten += 1
    if rewritten:
        exported.graph_module.recompile()
    return rewritten


_CASTS = (torch.ops.aten.to.dtype, torch.ops.aten._to_copy.default)
_METADATA_ASSERT = torch.ops.aten._assert_tensor_metadata.default


def _cast_source(node: Any, dtype: Any) -> Any:
    """The input of ``node`` if it only converts one tensor to ``dtype``, else None."""
    if not isinstance(node, torch.fx.Node) or node.op != "call_function" or node.target not in _CASTS:
        return None
    if node.target is torch.ops.aten.to.dtype:
        if len(node.args) != 2 or node.kwargs or node.args[1] is not dtype:
            return None
    elif len(node.args) != 1 or set(node.kwargs) - {"dtype", "layout", "device"} or node.kwargs.get("dtype") is not dtype:
        return None
    value = node.meta.get("val")
    source = node.args[0]
    if (value is None or value.dtype is not dtype or not isinstance(source, torch.fx.Node)
            or (node.kwargs.get("device") not in (None, value.device))
            or (node.kwargs.get("layout") not in (None, torch.strided))):
        return None
    return source


def _only_users(node: Any, users: set[Any]) -> bool:
    return set(node.users) == users


def _rms_norm_site(cast_back: Any) -> tuple[Any, int, float, list[Any]] | None:
    """Match ``(x.float() * rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)``."""
    normalized = _cast_source(cast_back, torch.bfloat16)
    if (normalized is None or normalized.target is not torch.ops.aten.mul.Tensor
            or len(normalized.args) != 2 or normalized.kwargs):
        return None
    asserts = [user for user in normalized.users if user is not cast_back]
    if any(user.target is not _METADATA_ASSERT or user.users or user.args[0] is not normalized
           or user.kwargs.get("dtype", user.args[3] if len(user.args) > 3 else None) not in (None, torch.float32)
           for user in asserts):
        return None
    for wide, inverse in (normalized.args, normalized.args[::-1]):
        if not (isinstance(inverse, torch.fx.Node) and inverse.target is torch.ops.aten.rsqrt.default):
            continue
        x = _cast_source(wide, torch.float32)
        if x is None or x.meta.get("val") is None or x.meta["val"].dtype is not torch.bfloat16:
            continue
        shape = x.meta["val"].shape
        if not shape or not all(type(size) is int and size > 0 for size in shape):
            continue
        shifted = inverse.args[0] if len(inverse.args) == 1 and not inverse.kwargs else None
        if (not isinstance(shifted, torch.fx.Node) or shifted.target is not torch.ops.aten.add.Tensor
                or len(shifted.args) != 2 or shifted.kwargs or type(shifted.args[1]) not in (int, float)):
            continue
        mean = shifted.args[0]
        if (not isinstance(mean, torch.fx.Node) or mean.target is not torch.ops.aten.mean.dim
                or len(mean.args) != 3 or mean.kwargs or mean.args[2] is not True
                or [axis % len(shape) for axis in mean.args[1]] != [len(shape) - 1]):
            continue
        square = mean.args[0]
        if (not isinstance(square, torch.fx.Node) or square.target is not torch.ops.aten.pow.Tensor_Scalar
                or square.args != (wide, 2) or square.kwargs):
            continue
        chain = (square, mean, shifted, inverse)
        if not (_only_users(wide, {square, normalized}) and all(
                _only_users(node, {after}) for node, after in zip(chain, (*chain[1:], normalized)))):
            continue
        dead = [cast_back, *asserts, normalized, inverse, shifted, mean, square, wide]
        return x, shape[-1], float(shifted.args[1]), dead
    return None


def fuse_decomposed_rms_norms(exported: Any) -> dict[str, list[str]]:
    """Rewrite a decomposed BF16 RMSNorm as the one ``aten.rms_norm`` it computes.

    ``(x.float() * rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)).to(bfloat16)`` is
    ``aten.rms_norm(x, [x.shape[-1]], None, eps)`` for a BF16 ``x``: the framework kernel widens,
    squares, takes the same mean, adds the same scalar, and narrows once. Keeping the norm whole
    lets a backend bind it before its mean becomes a loop. Any other reader, exponent, axis,
    epsilon operand or dtype leaves the graph unchanged. Returns, for each new node name, the names
    of the nodes it replaced, cast back first, so a consumer can bind each norm by lineage.
    """
    graph = exported.graph
    rewritten = {}
    for node in list(graph.nodes):
        site = _rms_norm_site(node) if node.op == "call_function" else None
        if site is None:
            continue
        x, width, epsilon, dead = site
        with graph.inserting_before(node):
            norm = graph.call_function(torch.ops.aten.rms_norm.default, (x, [width], None, epsilon))
        norm.meta = dict(node.meta)
        norm.meta["from_node"] = [NodeSource(erased, "fuse_decomposed_rms_norms", NodeSourceAction.REPLACE)
                                  for erased in dead if erased.target is not _METADATA_ASSERT]
        carry_lineage(norm, *dead)
        node.replace_all_uses_with(norm)
        rewritten[norm.name] = [erased.name for erased in dead]
        for erased in dead:
            graph.erase_node(erased)
    if rewritten:
        exported.graph_module.recompile()
    return rewritten


def prepare_program(model: Any, example_inputs: tuple[Any, ...]) -> Any:
    """Return a decomposed, flat ``ExportedProgram`` ready for the FX importer."""
    exported = model if is_exported_program(model) else export_module(model, example_inputs)
    exported.validate()
    _inline_grad_regions(exported)
    _drop_submodule_call_signatures(exported)
    prepared = exported.run_decompositions(_decomposition_table(exported))
    _inline_grad_regions(prepared)
    _masked_copies_to_select(prepared)
    return prepared


__all__ = ["export_module", "fuse_decomposed_rms_norms", "is_exported_program", "prepare_program"]
