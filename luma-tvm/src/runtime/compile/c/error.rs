use crate::tir::{BufferId, DataType, VarId};

#[derive(Debug, thiserror::Error)]
pub enum CCompileError {
    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error(transparent)]
    Tensor(#[from] luma_tensor::Error),

    #[error("unsupported dtype for C lowering: {0:?}")]
    UnsupportedDtype(DataType),

    #[error("buffer {0:?} is not registered")]
    UnknownBuffer(BufferId),
    
    #[error("buffer {0:?} is referenced but not declared (not a param or block alloc_buffer)")]
    UndeclaredBuffer(BufferId),
    
    #[error("function name `{0}` collides with a generated helper function")]
    ReservedSymbol(String),
    
    #[error("variable {0:?} is not bound")]
    UnknownVar(VarId),
    
    #[error("index count mismatch for buffer `{buffer}`: expected {expected}, got {got}")]
    IndexCountMismatch { buffer: String, expected: usize, got: usize },
    
    #[error("buffer `{0}` is too large to linearize")]
    BufferTooLarge(String),
    
    #[error("unsupported: {0}")]
    Unsupported(String),
    
    #[error("malformed IR: {0}")]
    MalformedIr(String),

    #[error("C compiler `{0}` not found")]
    CompilerNotFound(String),

    #[error("C compilation failed: {command}\n{stderr}")]
    CompileFailed { command: String, status: String, stderr: String, c_source: String },

    #[error("failed to load `{path}`: {message}")]
    Load { path: String, message: String },

    #[error("symbol `{0}` not found")]
    SymbolNotFound(String),

    #[error("the C runtime is only supported on Unix-like systems")]
    UnsupportedPlatform,

    #[error("scalar parameter {index} (`{name}`, {dtype:?}) is not supported by execute(); use invoke_raw")]
    ScalarParamUnsupported { index: usize, name: String, dtype: DataType },

    #[error("kernel expects {expected} arguments, got {got}")]
    ArgCount { expected: usize, got: usize },

    #[error("expected {expected} inputs, got {got}")]
    InputCount { expected: usize, got: usize },

    #[error("input {index} dtype mismatch: expected {expected:?}, got {got:?}")]
    InputDtype { index: usize, expected: luma_tensor::DType, got: luma_tensor::DType },

    #[error("input {index} shape mismatch: expected {expected:?}, got {got:?}")]
    InputShape { index: usize, expected: Vec<usize>, got: Vec<usize> },

    #[error("non-empty buffers {first} and {second} share the same pointer")]
    AliasedArguments { first: usize, second: usize },

    #[error("argument {index} (`{name}`) is null but the buffer has {numel} elements")]
    NullArgument { index: usize, name: String, numel: usize },

    #[error("the kernel has no output buffer")]
    NoOutputs,

    #[error("buffer {0:?} appears more than once in params")]
    DuplicateParam(BufferId),
}

pub type CCompileResult<T> = Result<T, CCompileError>;
