use super::{ValueId, ValueType};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("duplicate value name `{0}`")]
    DuplicateName(String),

    #[error("duplicate value id `{0}`")]
    DuplicateValue(ValueId),

    #[error("value `{0}` is used before definition")]
    UnknownValue(ValueId),

    #[error("function has no return value")]
    MissingReturn,

    #[error("call_tir must have at least one output")]
    EmptyCallTirOutput,

    #[error("binding `{name}` type mismatch: declared {declared:?}, inferred {inferred:?}")]
    BindingTypeMismatch { name: String, declared: ValueType, inferred: ValueType },

    #[error("return type mismatch: declared {declared:?}, inferred {inferred:?}")]
    ReturnTypeMismatch { declared: ValueType, inferred: ValueType },

    #[error("value is not a tuple: {0:?}")]
    NotATuple(ValueType),

    #[error("tuple index {index} out of range for tuple of length {len}")]
    TupleIndexOutOfRange { index: usize, len: usize },

    #[error("cannot infer type of expression")]
    CannotInferType,
}

pub type Result<T> = std::result::Result<T, Error>;
