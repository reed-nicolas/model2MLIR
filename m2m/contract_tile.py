"""Export an explicitly selected numerical implementation across the FX/MLIR boundary.

The backend registers both its executable reference and its abstract shape/dtype
function for a particular design and contract digest before export or execution.
"""
from dataclasses import dataclass, field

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


class BindingError(ValueError):
    """A bound call that cannot import as its declared contract."""


@dataclass(frozen=True)
class Binding:
    """One call of a backend operator as a contract operation; types are MLIR type strings from the design."""

    unit: str
    mapping: str
    design_sha256: str
    contract_sha256: str
    operands: tuple[int, ...]
    operand_types: tuple[str, ...]
    result_types: tuple[str, ...]
    configuration: dict = field(default_factory=dict)


#: kind -> (admitted operand counts, result count)
KINDS = {"quantize": ((1,), 2), "map": ((1,), 1), "scaled_tile": ((4, 5), 1)}
_bindings = {}


def bind_operator(operator, kind, declare):
    """Import calls of ``operator`` as ``m2m_contract.<kind>``.

    ``declare(args, kwargs)`` receives the call's arguments with each tensor as its fake
    value and returns the call's ``Binding``, or None to leave the call unbound.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown contract kind {kind!r}; expected one of {sorted(KINDS)}")
    name = str(getattr(operator, "_name", operator)).replace("::", ".")
    name = name if name.count(".") > 1 else f"{name}.default"
    if _bindings.get(name, (kind, declare)) != (kind, declare):
        raise ValueError(f"a different contract is already bound to {name}")
    _bindings[name] = kind, declare


def binding(target):
    """``(kind, declare)`` bound to an FX target string (``ns.name.overload``), or None."""
    return _bindings.get(target)
