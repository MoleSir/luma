use crate::graph::Scalar;
use crate::{
    Graph, ValueId,
    backend::tvm::{TvmCompileError, TvmCompileResult},
};
use luma_tensor::{BinaryOp, DType};
use luma_tvm::ir::{self, FloatDType, IntDType, TensorType, relax, te};
use std::collections::HashMap;

pub fn to_binary_op(op: BinaryOp) -> ir::BinaryOp {
    match op {
        BinaryOp::Add => ir::BinaryOp::Add,
        BinaryOp::Mul => ir::BinaryOp::Mul,
        BinaryOp::Sub => ir::BinaryOp::Sub,
        BinaryOp::Div => ir::BinaryOp::Div,
        BinaryOp::Maximum => ir::BinaryOp::Max,
        BinaryOp::Minimum => ir::BinaryOp::Min,
    }
}

pub fn to_scalar_expr(scalar: Scalar) -> TvmCompileResult<te::Expr> {
    Ok(match scalar {
        Scalar::F64(value) => te::Expr::FloatImm { dtype: FloatDType::F32, value },
        Scalar::I64(value) => te::Expr::IntImm {
            dtype: IntDType::I32,
            value: i32::try_from(value).map_err(|_| TvmCompileError::ScalarOutOfRange(value))? as i64,
        },
        Scalar::Bool(value) => te::Expr::BoolImm(value),
    })
}

pub fn to_data_type(dtype: DType) -> TvmCompileResult<DType> {
    match dtype {
        DType::F32 => Ok(DType::F32),
        DType::I32 => Ok(DType::I32),
        DType::Bool => Ok(DType::Bool),
        other => Err(TvmCompileError::UnsupportedDType(other)),
    }
}

pub fn tensor_type(value: &crate::Value) -> TvmCompileResult<TensorType> {
    Ok(TensorType::new(value.shape.dims().to_vec(), to_data_type(value.dtype)?))
}

pub fn output_type(graph: &Graph) -> TvmCompileResult<relax::ValueType> {
    if graph.outputs.is_empty() {
        return Err(TvmCompileError::NoOutputs);
    }
    let types = graph
        .outputs
        .iter()
        .map(|&id| tensor_type(graph.value(id)).map(relax::ValueType::Tensor))
        .collect::<TvmCompileResult<Vec<_>>>()?;
    Ok(if types.len() == 1 { types.into_iter().next().expect("one output") } else { relax::ValueType::Tuple(types) })
}

pub fn build_ret(outputs: &[ValueId], env: &HashMap<ValueId, relax::Value>) -> TvmCompileResult<relax::Expr> {
    if outputs.is_empty() {
        return Err(TvmCompileError::NoOutputs);
    }
    let values = outputs
        .iter()
        .map(|id| env.get(id).map(|value| value.expr()).ok_or(TvmCompileError::MissingValue(*id)))
        .collect::<TvmCompileResult<Vec<_>>>()?;
    Ok(if values.len() == 1 { values.into_iter().next().expect("one output") } else { relax::Expr::Tuple(values) })
}
