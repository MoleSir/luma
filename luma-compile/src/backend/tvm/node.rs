use super::{TvmCompileError, TvmCompileResult, utils};
use crate::{Graph, Node, NodeOp};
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
            if inputs.len() != 2 {
                return Err(TvmCompileError::UnsupportedNode { node: index, op: format!("Binary({op:?}) with {} inputs", inputs.len()) });
            }
            te::binary(&inputs[0], &inputs[1], utils::to_binary_op(*op))?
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
