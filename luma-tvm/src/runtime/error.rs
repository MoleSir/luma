use crate::{ModuleError, ir::relax};

pub type RuntimeResult<T> = std::result::Result<T, RuntimeError>;

#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    #[error(transparent)]
    Module(#[from] ModuleError),

    #[error(transparent)]
    Tensor(#[from] luma_tensor::Error),

    #[error("backend error: {0}")]
    Backend(String),

    #[error("module has no entry function")]
    NoEntry,

    #[error("function {0} is not in the module")]
    UnknownFunction(String),

    #[error("no compiled kernel for function {0}")]
    MissingKernel(String),

    #[error("input count mismatch: expected {expected}, got {got}")]
    InputCount { expected: usize, got: usize },

    #[error("input {index} type mismatch: expected {expected:?}, got {got}")]
    InputType { index: usize, expected: relax::ValueType, got: String },

    #[error("value {0} is not defined")]
    UnknownValue(relax::ValueId),

    #[error("register {0} is not initialized")]
    UninitializedRegister(usize),

    #[error("invalid bytecode: {0}")]
    InvalidBytecode(String),

    #[error("call_tir argument {0} is not a tensor")]
    ArgumentNotTensor(usize),

    #[error("call_tir output count mismatch: expected {expected}, got {got}")]
    OutputCount { expected: usize, got: usize },

    #[error("value is not a tuple")]
    NotATuple,

    #[error("tuple index {index} out of range for tuple of length {len}")]
    TupleIndexOutOfRange { index: usize, len: usize },

    #[error("unsupported: {0}")]
    Unsupported(String),
}
