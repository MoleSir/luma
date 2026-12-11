#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("block `{0}` has no body")]
    MissingBody(String),

    #[error("duplicate block name `{0}`")]
    DuplicateBlockName(String),

    #[error("block `{0}` not found")]
    BlockNotFound(String),

    #[error("loop `{0}` is no longer in the IR (it may have been split or fused)")]
    LoopNotFound(String),

    #[error("split factor must be positive, got {0}")]
    InvalidFactor(usize),

    #[error("invalid split factors: {0}")]
    InvalidFactors(String),

    #[error("cannot fuse loops: {0}")]
    InvalidFuse(String),

    #[error("reorder order is not a permutation of the loops of block `{0}`")]
    InvalidReorder(String),

    #[error("loop `{loop_}` is not an ancestor of block `{block}`")]
    LoopNotAncestor { block: String, loop_: String },

    #[error("cannot compute block `{0}` at this loop: {1}")]
    InvalidComputeAt(String, String),

    #[error("cache_read index {index} out of range for block `{block}` with {reads} reads")]
    CacheReadIndexOutOfRange { block: String, index: usize, reads: usize },

    #[error("malformed IR: {0}")]
    MalformedIr(String),

    #[error("unsupported: {0}")]
    Unsupported(String),

    #[error("index count mismatch for buffer `{buffer}`: expected {expected}, got {got}")]
    IndexCountMismatch { buffer: String, expected: usize, got: usize },

    #[error("compile error: {0}")]
    Compile(String),
}

pub type Result<T> = std::result::Result<T, Error>;
