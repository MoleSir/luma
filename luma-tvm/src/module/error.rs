use super::FuncId;
use crate::ir::relax::{self, ValueId, ValueType};
use crate::ir::tir;

#[derive(Debug, thiserror::Error)]
pub enum ModuleError {
    #[error("duplicate function name `{0}`")]
    DuplicateName(String),

    #[error("module has no entry function")]
    NoEntry,

    #[error("entry function {0} is not in the module")]
    MissingEntry(FuncId),

    #[error("function {0} is not in the module")]
    UnknownFunction(FuncId),

    #[error("value {0} is not defined")]
    UnknownValue(ValueId),

    #[error("function {func} has the wrong kind: expected {expected}")]
    WrongFunctionKind { func: FuncId, expected: &'static str },

    #[error("function {func} argument count mismatch: expected {expected}, got {got}")]
    ArityMismatch { func: FuncId, expected: usize, got: usize },

    #[error("function {func} parameter count mismatch: expected {expected}, got {got}")]
    ParamCountMismatch { func: FuncId, expected: usize, got: usize },

    #[error("parameter {index} of function {func} has the wrong role: expected {expected}")]
    WrongParamRole { func: FuncId, index: usize, expected: &'static str },

    #[error("function {func} output count mismatch: expected {expected}, got {got}")]
    OutputCountMismatch { func: FuncId, expected: usize, got: usize },

    #[error("type mismatch in {context}: expected {expected:?}, got {got:?}")]
    TypeMismatch { context: String, expected: ValueType, got: ValueType },

    #[error("value is not a tuple: {0:?}")]
    NotATuple(ValueType),

    #[error("tuple index {index} out of range for tuple of length {len}")]
    TupleIndexOutOfRange { index: usize, len: usize },

    #[error("recursive Relax call involving function {0}")]
    RecursiveCall(FuncId),

    #[error("unsupported: {0}")]
    Unsupported(String),

    #[error(transparent)]
    Tir(#[from] tir::Error),

    #[error(transparent)]
    Relax(#[from] relax::Error),
}

pub type ModuleResult<T> = std::result::Result<T, ModuleError>;
