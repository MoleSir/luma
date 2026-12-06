use super::{TvmCompileError, TvmCompileResult, utils};
use crate::{Graph, Node, NodeOp};
use luma_tensor::ReduceOp;
use luma_tvm::ir::{te, tir};

pub fn lower_node(graph: &Graph, index: usize, node: &Node) -> TvmCompileResult<tir::Function> {
    let out_id = *node.outputs.first().ok_or(TvmCompileError::NoOutputs)?;
    let out_value = graph.value(out_id);

    let inputs = node
        .inputs
        .iter()
        .enumerate()
        .map(|(i, &id)| -> TvmCompileResult<te::Tensor> {
            let value = graph.value(id);
            let dtype = utils::to_data_type(value.dtype)?;
            Ok(te::placeholder(value.shape.dims().to_vec(), dtype, format!("in{i}"))?)
        })
        .collect::<TvmCompileResult<Vec<_>>>()?;

    let out = match &node.op {
        NodeOp::Binary(op) => {
            require_arity(&inputs, 2, index, &node.op)?;
            te::ops::binary(&inputs[0], &inputs[1], utils::to_binary_op(*op))?
        }
        NodeOp::BinaryScalarRhs(scalar, op) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::binary_scalar_rhs(&inputs[0], utils::to_scalar_expr(*scalar), utils::to_binary_op(*op))?
        }
        NodeOp::BinaryScalarLhs(scalar, op) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::binary_scalar_lhs(utils::to_scalar_expr(*scalar), &inputs[0], utils::to_binary_op(*op))?
        }
        NodeOp::Cmp(op) => {
            require_arity(&inputs, 2, index, &node.op)?;
            te::ops::cmp(&inputs[0], &inputs[1], utils::to_cmp_op(*op))?
        }
        NodeOp::CmpScalar(scalar, op) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::cmp_scalar(&inputs[0], utils::to_scalar_expr(*scalar), utils::to_cmp_op(*op))?
        }
        NodeOp::Cast(dtype) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::cast(&inputs[0], utils::to_data_type(*dtype)?)?
        }
        NodeOp::FloatUnary(op) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::float_unary(&inputs[0], utils::to_float_unary_op(*op))?
        }
        NodeOp::And => {
            require_arity(&inputs, 2, index, &node.op)?;
            te::ops::and(&inputs[0], &inputs[1])?
        }
        NodeOp::Or => {
            require_arity(&inputs, 2, index, &node.op)?;
            te::ops::or(&inputs[0], &inputs[1])?
        }
        NodeOp::Xor => {
            require_arity(&inputs, 2, index, &node.op)?;
            te::ops::xor(&inputs[0], &inputs[1])?
        }
        NodeOp::Not => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::not(&inputs[0])?
        }
        NodeOp::Matmul => {
            require_arity(&inputs, 2, index, &node.op)?;
            te::ops::matmul(&inputs[0], &inputs[1])?
        }
        NodeOp::Reduce(op, dims) => {
            require_arity(&inputs, 1, index, &node.op)?;
            let kind = match op {
                ReduceOp::Sum => te::ReduceKind::Sum,
                ReduceOp::Max => te::ReduceKind::Max,
                ReduceOp::Min => te::ReduceKind::Min,
                ReduceOp::Mean | ReduceOp::Prod => {
                    return Err(TvmCompileError::UnsupportedNode { node: index, op: node.op.to_string() });
                }
            };
            if dims.len() != 1 {
                return Err(TvmCompileError::UnsupportedNode { node: index, op: format!("{} only supports one reduce axis", node.op) });
            }
            let keepdim = out_value.shape.rank() == inputs[0].shape().len();
            te::ops::reduce(&inputs[0], kind, dims[0], keepdim)?
        }
        NodeOp::Reshape => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::reshape(&inputs[0], out_value.shape.dims().to_vec())?
        }
        NodeOp::Transpose(d1, d2) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::transpose(&inputs[0], *d1, *d2)?
        }
        NodeOp::Permute(dims) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::permute(&inputs[0], dims)?
        }
        NodeOp::Broadcast => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::broadcast(&inputs[0], out_value.shape.dims().to_vec())?
        }
        NodeOp::Squeeze(dim) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::squeeze(&inputs[0], *dim)?
        }
        NodeOp::Unsqueeze(dim) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::unsqueeze(&inputs[0], *dim)?
        }
        other => return Err(TvmCompileError::UnsupportedNode { node: index, op: other.to_string() }),
    };

    if out.shape() != out_value.shape.dims() {
        return Err(TvmCompileError::UnsupportedNode { node: index, op: format!("{} output shape mismatch", node.op) });
    }
    if out.dtype()? != utils::to_data_type(out_value.dtype)? {
        return Err(TvmCompileError::UnsupportedNode { node: index, op: format!("{} output dtype mismatch", node.op) });
    }

    te::lower(&out).map_err(Into::into)
}

fn require_arity(inputs: &[te::Tensor], expected: usize, index: usize, op: &NodeOp) -> TvmCompileResult<()> {
    if inputs.len() == expected {
        Ok(())
    } else {
        Err(TvmCompileError::UnsupportedNode { node: index, op: format!("{op} with {} inputs, expected {expected}", inputs.len()) })
    }
}
