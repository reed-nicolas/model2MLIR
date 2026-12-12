"""Export an explicitly selected numerical implementation across the FX/MLIR boundary.

The backend registers both its executable reference and its abstract shape/dtype
function for a particular design and contract digest before export or execution.
"""
import torch

_implementations = {}


def register_implementation(unit, mapping, design_sha256, contract_sha256, implementation, *, fake):
    key = (unit, mapping, design_sha256, contract_sha256)
    if key in _implementations and _implementations[key] != (implementation, fake):
        raise ValueError(f"a different implementation is already registered for {key}")
    _implementations[key] = implementation, fake


@torch.library.custom_op("merlin_contract::tile", mutates_args=())
def tile(lhs: torch.Tensor, rhs: torch.Tensor, unit: str, mapping: str, design_sha256: str,
         contract_sha256: str, seed: torch.Tensor | None = None) -> torch.Tensor:
    implementation, _ = _implementations[unit, mapping, design_sha256, contract_sha256]
    return implementation(lhs, rhs, seed)


@tile.register_fake
def _fake(lhs, rhs, unit, mapping, design_sha256, contract_sha256, seed=None):
    _, abstract = _implementations[unit, mapping, design_sha256, contract_sha256]
    return abstract(lhs, rhs, seed)


#: A backend's own exported operator bound to a contract operation. Each entry is
#: ``operator name -> (kind, attributes, operand positions)``; ``kind`` is
#: ``quantize`` (one value -> codes and exponent) or ``scaled_tile``
#: (lhs, lhs exponent, rhs, rhs exponent, optional seed).
_bindings = {}
_KINDS = {"quantize": 1, "scaled_tile": 5}


def bind_operator(operator, kind, unit, mapping, design_sha256, contract_sha256, operands):
    """Declare that ``operator`` (``ns::name`` or an OpOverload) is a contract operation.

    ``operands`` lists the operator's argument positions that become the contract
    operands, in the contract's order; non-tensor arguments are covered by the
    contract digest. The FX importer then emits ``m2m_contract.<kind>``.
    """
    if kind not in _KINDS:
        raise ValueError(f"unknown contract kind {kind!r}; expected one of {sorted(_KINDS)}")
    operands = tuple(operands)
    if not (_KINDS[kind] - (kind == "scaled_tile") <= len(operands) <= _KINDS[kind]):
        raise ValueError(f"{kind} takes {_KINDS[kind]} operands, got {len(operands)}")
    name = str(getattr(operator, "_name", operator)).replace("::", ".")
    name = name if name.count(".") > 1 else f"{name}.default"
    entry = kind, dict(unit=unit, mapping=mapping, design_sha256=design_sha256,
                       contract_sha256=contract_sha256), operands
    if name in _bindings and _bindings[name] != entry:
        raise ValueError(f"a different contract is already bound to {name}")
    _bindings[name] = entry


def binding(target):
    """The contract bound to an FX target string (``ns.name.overload``), or None."""
    return _bindings.get(target)
