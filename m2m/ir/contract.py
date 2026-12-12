"""Source IR for calls to explicitly authorized numerical contracts."""
from xdsl.dialects.builtin import DictionaryAttr, StringAttr, TensorType
from xdsl.ir import Dialect
from xdsl.irdl import (IRDLOperation, attr_def, irdl_op_definition, operand_def, opt_attr_def, opt_operand_def,
                        result_def)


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
    """A design's quantizer: one value to its codes and their scale; ``configuration`` holds per-call values."""

    name = "m2m_contract.quantize"
    input = operand_def(TensorType)
    codes = result_def(TensorType)
    scale = result_def(TensorType)
    unit = attr_def(StringAttr)
    mapping = attr_def(StringAttr)
    design_sha256 = attr_def(StringAttr)
    contract_sha256 = attr_def(StringAttr)
    configuration = opt_attr_def(DictionaryAttr)


@irdl_op_definition
class ContractMapOp(IRDLOperation):
    """A design's elementwise map of one value."""

    name = "m2m_contract.map"
    input = operand_def(TensorType)
    output = result_def(TensorType)
    unit = attr_def(StringAttr)
    mapping = attr_def(StringAttr)
    design_sha256 = attr_def(StringAttr)
    contract_sha256 = attr_def(StringAttr)


@irdl_op_definition
class ContractScaledTileOp(IRDLOperation):
    """A tile of quantizer codes, each operand with its scale, and an optional bias."""

    name = "m2m_contract.scaled_tile"
    lhs = operand_def(TensorType)
    lhs_scale = operand_def(TensorType)
    rhs = operand_def(TensorType)
    rhs_scale = operand_def(TensorType)
    bias = opt_operand_def(TensorType)
    output = result_def(TensorType)
    unit = attr_def(StringAttr)
    mapping = attr_def(StringAttr)
    design_sha256 = attr_def(StringAttr)
    contract_sha256 = attr_def(StringAttr)


Contract = Dialect("m2m_contract", [ContractTileOp, ContractQuantizeOp, ContractMapOp, ContractScaledTileOp], [])
