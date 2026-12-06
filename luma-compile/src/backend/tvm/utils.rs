use crate::graph::Scalar;
use crate::{
    Graph, ValueId,
    backend::tvm::{TvmCompileError, TvmCompileResult},
};
use luma_tensor::{BinaryOp as LumaBinaryOp, CmpOp as LumaCmpOp, DType, FloatUnaryOp as LumaFloatUnaryOp};
use luma_tvm::ir::{DataType, FloatDType, IntDType, TensorType, relax, te, tir};
use std::collections::HashMap;

pub fn to_binary_op(op: LumaBinaryOp) -> tir::BinaryOp {
    match op {
        LumaBinaryOp::Add => tir::BinaryOp::Add,
        LumaBinaryOp::Mul => tir::BinaryOp::Mul,
        LumaBinaryOp::Sub => tir::BinaryOp::Sub,
        LumaBinaryOp::Div => tir::BinaryOp::Div,
        LumaBinaryOp::Maximum => tir::BinaryOp::Max,
        LumaBinaryOp::Minimum => tir::BinaryOp::Min,
    }
}

pub fn to_cmp_op(op: LumaCmpOp) -> tir::CmpOp {
    match op {
        LumaCmpOp::Eq => tir::CmpOp::Eq,
        LumaCmpOp::Ne => tir::CmpOp::Ne,
        LumaCmpOp::Le => tir::CmpOp::Le,
        LumaCmpOp::Ge => tir::CmpOp::Ge,
        LumaCmpOp::Lt => tir::CmpOp::Lt,
        LumaCmpOp::Gt => tir::CmpOp::Gt,
    }
}

pub fn to_float_unary_op(op: LumaFloatUnaryOp) -> tir::FloatUnaryOp {
    match op {
        LumaFloatUnaryOp::Exp => tir::FloatUnaryOp::Exp,
        LumaFloatUnaryOp::Ln => tir::FloatUnaryOp::Ln,
        LumaFloatUnaryOp::Sin => tir::FloatUnaryOp::Sin,
        LumaFloatUnaryOp::Cos => tir::FloatUnaryOp::Cos,
        LumaFloatUnaryOp::Tanh => tir::FloatUnaryOp::Tanh,
        LumaFloatUnaryOp::Sqr => tir::FloatUnaryOp::Sqr,
        LumaFloatUnaryOp::Sqrt => tir::FloatUnaryOp::Sqrt,
        LumaFloatUnaryOp::Recip => tir::FloatUnaryOp::Recip,
        LumaFloatUnaryOp::Gelu => tir::FloatUnaryOp::Gelu,
        LumaFloatUnaryOp::GeluErf => tir::FloatUnaryOp::GeluErf,
        LumaFloatUnaryOp::Erf => tir::FloatUnaryOp::Erf,
        LumaFloatUnaryOp::Relu => tir::FloatUnaryOp::Relu,
        LumaFloatUnaryOp::LeakyRelu(slope) => tir::FloatUnaryOp::LeakyRelu(slope),
        LumaFloatUnaryOp::Silu => tir::FloatUnaryOp::Silu,
        LumaFloatUnaryOp::Sigmoid => tir::FloatUnaryOp::Sigmoid,
        LumaFloatUnaryOp::Floor => tir::FloatUnaryOp::Floor,
        LumaFloatUnaryOp::Ceil => tir::FloatUnaryOp::Ceil,
        LumaFloatUnaryOp::Round => tir::FloatUnaryOp::Round,
    }
}

pub fn to_scalar_expr(scalar: Scalar) -> te::Expr {
    match scalar {
        Scalar::F64(value) => te::Expr::FloatImm { dtype: FloatDType::F32, value },
        Scalar::I64(value) => te::Expr::IntImm { dtype: IntDType::I64, value },
        Scalar::Bool(value) => te::Expr::BoolImm(value),
    }
}

pub fn to_data_type(dtype: DType) -> TvmCompileResult<DataType> {
    match dtype {
        DType::F32 => Ok(DataType::Float32),
        DType::I32 => Ok(DataType::Int32),
        DType::Bool => Ok(DataType::Bool),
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
        .map(|id| env.get(id).map(|value| relax::Expr::Value(value.id)).ok_or(TvmCompileError::MissingValue(*id)))
        .collect::<TvmCompileResult<Vec<_>>>()?;
    Ok(if values.len() == 1 { values.into_iter().next().expect("one output") } else { relax::Expr::Tuple(values) })
}
