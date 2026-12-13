//! Errors raised by the MLIR backend.

use crate::ValueId;
use luma_tensor::{DType, Shape};
use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum MlirError {
    #[error("mlir: unsupported node {node}: {op}")]
    UnsupportedNode { node: usize, op: String },

    #[error("mlir: unsupported: {0}")]
    Unsupported(String),

    #[error("mlir: value %{0} has no producer, input, or constant")]
    MissingValue(ValueId),

    #[error("mlir: expected {expected} inputs, got {got}")]
    InputCountMismatch { expected: usize, got: usize },

    #[error("mlir: input {idx} mismatch — graph expects {expected_dtype:?} {expected_shape:?}, got {got_dtype:?} {got_shape:?}")]
    InputMismatch { idx: usize, expected_dtype: DType, expected_shape: Shape, got_dtype: DType, got_shape: Shape },

    #[error("mlir: {stage}: `{tool}` exited with {status}\nstdout:\n{stdout}\nstderr:\n{stderr}")]
    ToolFailed { stage: &'static str, tool: String, status: String, stdout: String, stderr: String },

    #[error("mlir: {stage}: failed to run `{tool}`: {source}")]
    ToolSpawn {
        stage: &'static str,
        tool: String,
        #[source]
        source: std::io::Error,
    },

    #[error("mlir: failed to load shared library {path}: {source}")]
    LoadLibrary {
        path: PathBuf,
        #[source]
        source: libloading::Error,
    },

    #[error("mlir: shared library does not export `luma_run`: {source}")]
    MissingSymbol {
        #[source]
        source: libloading::Error,
    },

    #[error("mlir: io: {0}")]
    Io(#[from] std::io::Error),

    #[error("mlir: tensor: {0}")]
    Tensor(#[from] luma_tensor::Error),

    #[error("mlir: IR: {0}")]
    Ir(#[from] mlirs::MlirError),
}

pub type MlirResult<T> = std::result::Result<T, MlirError>;

impl MlirError {
    pub fn input_mismatch(idx: usize, expected_dtype: DType, expected_shape: Shape, got_dtype: DType, got_shape: Shape) -> Self {
        Self::InputMismatch { idx, expected_dtype, expected_shape, got_dtype, got_shape }
    }
}