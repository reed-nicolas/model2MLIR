"""Evaluate closed tensor computations on the source runtime before decomposition."""

import hashlib

import torch
from torch.export.graph_signature import InputKind, InputSpec, TensorArgument

aten = torch.ops.aten
# Only pure overloads. Absence of FX inputs alone does not imply determinism.
_MATH = {
    aten.sin.default, aten.cos.default, aten.exp.default, aten.where.ScalarOther,
    aten.add.Tensor, aten.sub.Tensor, aten.mul.Tensor, aten.diff.default, aten.cumsum.default,
}
_VIEWS_AND_CASTS = {
    aten.slice.Tensor, aten.unsqueeze.default, aten.expand.default,
    aten.to.dtype, aten.to.device, aten.to.dtype_layout,
}
_PURE = _MATH | _VIEWS_AND_CASTS | {
    aten.arange.default, aten.zeros.default, aten.new_ones.default,
    aten.le.Tensor, aten.ne.Scalar, aten.eq.Tensor, aten.__and__.Tensor, aten.index.Tensor,
    aten.cat.default, aten.lift_fresh_copy.default, aten.detach_.default,
}


def _lift(exported, values):
    """Give tensor constants the same argument and storage path as lifted literals."""
    graph, signature = exported.graph, exported.graph_signature
    specs = signature.input_specs
    index = next((i for i, s in enumerate(specs) if s.kind == InputKind.USER_INPUT), len(specs))
    anchor = list(graph.nodes)[index]
    targets = {}
    with graph.inserting_before(anchor):
        for node, value in values.items():
            arg = graph.placeholder(f"c_{node.name}")
            arg.meta["val"] = node.meta["val"]
            target = targets[node] = arg.name
            if target in exported.constants or target in exported.state_dict:
                raise ValueError(f"constant target already in use: {target}")
            exported.constants[target] = value
            specs.insert(index, InputSpec(InputKind.CONSTANT_TENSOR, TensorArgument(arg.name), target))
            index += 1
            node.replace_all_uses_with(arg)
            signature.replace_all_uses(node.name, arg.name)
    return targets


@torch.no_grad()
def fold_constants(exported, sites, overrides=()):
    """Fold any closed allowlisted math over stored tensors, including non-table results."""
    graph = exported.graph
    nodes = list(graph.nodes)
    for node in nodes:
        # Export wraps tensor literals in detach_ on a fresh private copy.
        if node.target is aten.detach_.default and node.all_input_nodes[0].target is aten.lift_fresh_copy.default:
            continue
        if isinstance(node.target, torch._ops.OpOverload) and node.target._schema.is_mutable:
            return

    interpreter = torch.fx.Interpreter(exported.graph_module)
    env = interpreter.env
    signature = exported.graph_signature
    mutated = set(signature.buffers_to_mutate.values())
    stored = {name: key for name, key in signature.inputs_to_buffers.items() if key not in mutated}
    stored.update(signature.inputs_to_lifted_tensor_constants)
    closed, tables = set(), set()
    for node in nodes:
        val = node.meta.get("val")
        if not isinstance(val, torch.Tensor) or val.device.type != "cpu":
            continue
        if node.op == "placeholder" and node.name in stored:
            key = stored[node.name]
            env[node] = exported.state_dict[key] if key in exported.state_dict else exported.constants[key]
            closed.add(node)
        elif node.op == "get_attr":
            env[node] = interpreter.run_node(node)
            closed.add(node)
        if (node.op != "call_function" or node.target not in _PURE
                or str(node.target) in overrides or not closed.issuperset(node.all_input_nodes)
                or any(type(d) is not int for d in val.shape)):
            continue
        closed.add(node)
        # Store a shared result once, before its consumers' views and casts.
        if node.target in _VIEWS_AND_CASTS and any(
                user is not node and user.target != aten._assert_tensor_metadata.default
                for user in node.all_input_nodes[0].users):
            continue
        if node.target in _MATH or tables.intersection(node.all_input_nodes):
            tables.add(node)

    # Leave unrelated views and casts of stored weights alone.
    for node in reversed(nodes):
        if node in tables:
            tables.update(n for n in node.all_input_nodes if n.op == "call_function")
    if not tables:
        return
    guards = {user for n in tables for user in n.users
              if user.target == aten._assert_tensor_metadata.default and user.all_input_nodes == [n]}
    outputs = {}
    for node in nodes:
        if node in guards:
            interpreter.run_node(node)
        if node not in tables:
            continue
        value = env[node] = interpreter.run_node(node)
        meta = node.meta["val"]
        if value.dtype != meta.dtype or value.shape != meta.shape:
            raise ValueError(f"{node.name}: folded tensor disagrees with export")
        data = value.contiguous().reshape(-1).view(torch.uint8).numpy()
        sites[id(graph), node.name, str(node.target)]["folded_sha256"] = hashlib.sha256(data).hexdigest()
        if any(user not in tables and user not in guards for user in node.users):
            outputs[node] = value

    for node, target in _lift(exported, outputs).items():
        sites[id(graph), node.name, str(node.target)]["folded_target"] = target
    for node in reversed(nodes):
        if node in tables or node in guards:
            graph.erase_node(node)
    exported.graph_module.recompile()


def lift_tensor_attrs(exported):
    """Preserve tensor attributes left by inlining instead of emitting empty tensors."""
    attrs = [n for n in exported.graph.nodes if n.op == "get_attr" and isinstance(n.meta.get("val"), torch.Tensor)]
    if attrs:
        interpreter = torch.fx.Interpreter(exported.graph_module)
        _lift(exported, {n: interpreter.run_node(n) for n in attrs})
        for node in attrs:
            exported.graph.erase_node(node)
        exported.graph_module.recompile()
