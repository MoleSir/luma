use crate::{ValueId, frontend::verify::VerifyError};
use luma_tensor::DType;
use luma_tvm::ir::{relax, tirx};

#[derive(Debug, thiserror::Error)]
pub enum TvmCompileError {
    #[error(transparent)]
    Verify(#[from] VerifyError),

    #[error("node {node} uses unsupported op: {op}")]
    UnsupportedNode { node: usize, op: String },

    #[error("unsupported dtype: {0:?}")]
    UnsupportedDType(DType),

    #[error("scalar value {0} does not fit in an i32 TIR literal")]
    ScalarOutOfRange(i64),

    #[error("value {0} is not available")]
    MissingValue(ValueId),

    #[error("graph has no outputs")]
    NoOutputs,

    #[error("expected {expected} graph inputs, got {got}")]
    InputCount { expected: usize, got: usize },

    #[error(transparent)]
    Relax(#[from] relax::Error),

    #[error(transparent)]
    Te(#[from] luma_tvm::ir::te::Error),

    #[error(transparent)]
    Tir(#[from] tirx::Error),

    #[error(transparent)]
    Tensor(#[from] luma_tensor::Error),

    #[error(transparent)]
    Module(#[from] luma_tvm::module::ModuleError),

    #[error(transparent)]
    Runtime(#[from] luma_tvm::runtime::RuntimeError),
}

pub type TvmCompileResult<T> = std::result::Result<T, TvmCompileError>;
