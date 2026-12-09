use crate::ir::relax;
use crate::ir::tirx;

#[derive(Debug, thiserror::Error)]
pub enum ModuleError {
    #[error("duplicate function name `{0}`")]
    DuplicateName(String),

    #[error("function name cannot be empty")]
    EmptyFunctionName,

    #[error("module has no entry function")]
    NoEntry,

    #[error("entry function {0} is not in the module")]
    MissingEntry(String),

    #[error("function {0} is not in the module")]
    UnknownFunction(String),

    #[error("value {0} is not defined")]
    UnknownValue(relax::Value),

    #[error("function {func} has the wrong kind: expected {expected}")]
    WrongFunctionKind { func: String, expected: &'static str },

    #[error("function {func} argument count mismatch: expected {expected}, got {got}")]
    ArityMismatch { func: String, expected: usize, got: usize },

    #[error("function {func} parameter count mismatch: expected {expected}, got {got}")]
    ParamCountMismatch { func: String, expected: usize, got: usize },

    #[error("parameter {index} of function {func} has the wrong role: expected {expected}")]
    WrongParamRole { func: String, index: usize, expected: &'static str },

    #[error("function {func} output count mismatch: expected {expected}, got {got}")]
    OutputCountMismatch { func: String, expected: usize, got: usize },

    #[error("type mismatch in {context}: expected {expected:?}, got {got:?}")]
    TypeMismatch { context: String, expected: relax::ValueType, got: relax::ValueType },

    #[error("value is not a tuple: {0:?}")]
    NotATuple(relax::ValueType),

    #[error("tuple index {index} out of range for tuple of length {len}")]
    TupleIndexOutOfRange { index: usize, len: usize },

    #[error("recursive Relax call involving function {0}")]
    RecursiveCall(String),

    #[error("unsupported: {0}")]
    Unsupported(String),

    #[error(transparent)]
    Tir(#[from] tirx::Error),

    #[error(transparent)]
    Relax(#[from] relax::Error),
}

pub type ModuleResult<T> = std::result::Result<T, ModuleError>;
