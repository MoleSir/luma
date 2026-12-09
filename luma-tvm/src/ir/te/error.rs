use crate::ir::VarType;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("unsupported: {0}")]
    Unsupported(String),

    #[error("dtype mismatch: {lhs:?} vs {rhs:?}")]
    DTypeMismatch { lhs: VarType, rhs: VarType },

    #[error("index count mismatch for tensor `{tensor}`: expected {expected}, got {got}")]
    IndexCountMismatch { tensor: String, expected: usize, got: usize },

    #[error("invalid reduce axis `{0}`")]
    InvalidReduceAxis(String),

    #[error("duplicate tensor name `{0}`")]
    DuplicateName(String),

    #[error("tensor `{0}` is not in this schedule")]
    UnknownTensor(String),

    #[error("invalid axis for stage `{0}`")]
    InvalidAxis(String),

    #[error(transparent)]
    Tir(#[from] crate::ir::tirx::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
