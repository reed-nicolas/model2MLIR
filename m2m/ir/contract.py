"""Source IR for calls to explicitly authorized numerical contracts."""
from xdsl.dialects.builtin import StringAttr, TensorType
from xdsl.ir import Dialect
from xdsl.irdl import (
    IRDLOperation,
    attr_def,
    irdl_op_definition,
    operand_def,
    opt_operand_def,
    result_def,
)


@irdl_op_definition
class ContractTileOp(IRDLOperation):
    name = "m2m_contract.tile"
    lhs = operand_def(TensorType)
    rhs = operand_def(TensorType)
    seed = opt_operand_def(TensorType)
    output = result_def(TensorType)
    unit = attr_def(StringAttr)
    mapping = attr_def(StringAttr)
    design_sha256 = attr_def(StringAttr)
    contract_sha256 = attr_def(StringAttr)


@irdl_op_definition
class ContractQuantizeOp(IRDLOperation):
    """One quantizer of a design: a value becomes its codes and their scale exponent."""

    name = "m2m_contract.quantize"
    input = operand_def(TensorType)
    codes = result_def(TensorType)
    exponent = result_def(TensorType)
    unit = attr_def(StringAttr)
    mapping = attr_def(StringAttr)
    design_sha256 = attr_def(StringAttr)
    contract_sha256 = attr_def(StringAttr)


@irdl_op_definition
class ContractScaledTileOp(IRDLOperation):
    """A tile whose operands are quantizer codes, each with its scale exponent."""

    name = "m2m_contract.scaled_tile"
    lhs = operand_def(TensorType)
    lhs_exponent = operand_def(TensorType)
    rhs = operand_def(TensorType)
    rhs_exponent = operand_def(TensorType)
    seed = opt_operand_def(TensorType)
    output = result_def(TensorType)
    unit = attr_def(StringAttr)
    mapping = attr_def(StringAttr)
    design_sha256 = attr_def(StringAttr)
    contract_sha256 = attr_def(StringAttr)


Contract = Dialect("m2m_contract", [ContractTileOp, ContractQuantizeOp, ContractScaledTileOp], [])
