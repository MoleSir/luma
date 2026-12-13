//! MLIR/LLVM backend (M1).
//!
//! M1 is a **CPU-only, whole-graph** backend:
//!
//! - the graph becomes one `func.func` over `memref`s, built with `mlirs`;
//! - elementwise ops become `linalg.generic`;
//! - reshape/transpose/permute/narrow/slice/squeeze/unsqueeze are materialized
//!   by `linalg.generic` copies (zero-copy memref layouts come later);
//! - MLIR/LLVM command-line tools produce a shared library;
//! - [`MlirGraphBackend`] calls the exported `luma_run(void **args)`.
//!
//! This first milestone intentionally does not cover matmul/reduce/softmax,
//! broadcast, indexing ops, or graph-level fusion.

mod error;
mod lower;
mod compile;

#[cfg(test)]
mod tests;

use crate::Graph;
use crate::backend::GraphBackend;
use crate::backend::mlir::compile::CompiledLibrary;
use luma_cpu::Cpu;
use luma_tensor::{DType, DynTensor, Shape};
use lower::ModuleBuilder;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
pub use error::{MlirError, MlirResult};
pub use compile::MlirConfig;

pub struct MlirGraphBackend {
    _library: libloading::Library,
    run: unsafe extern "C" fn(*mut *mut c_void),
    constants: Vec<DynTensor<Cpu>>,
    inputs: Vec<(DType, Shape)>,
    outputs: Vec<(DType, Shape)>,
    workdir: PathBuf,
}

impl GraphBackend for MlirGraphBackend {
    type Dev = Cpu;
    type Err = MlirError;

    fn compile(graph: &Graph, device: &Self::Dev) -> Result<Self, Self::Err> {
        Self::compile_with(graph, device, &MlirConfig::from_env())
    }

    fn run(&mut self, inputs: &[DynTensor<Cpu>], device: &Cpu) -> Result<Vec<DynTensor<Cpu>>, Self::Err> {
        self.run(inputs, device)
    }
}

impl MlirGraphBackend {
    /// Compile with an explicit toolchain configuration.
    pub fn compile_with(graph: &Graph, device: &Cpu, config: &MlirConfig) -> MlirResult<Self> {
        // 1. 将 graph lower 到 kernel source
        // 2. 将 kernel source 编译为 library
        let source = ModuleBuilder::new(graph)?.build()?;
        let built = CompiledLibrary::build(&source, config)?;

        // 常量数据留在 graph 里，这里只在编译时物化一次。
        let constants = source.signature
            .constants().iter()
            .map(|arg| {
                let data = graph.value(arg.id).data.as_ref().expect("constant arg");
                DynTensor::from_bytes(&data.0, arg.dtype, arg.shape.clone(), device)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;

        // 收集输入输出的 type & shape
        let inputs = source.signature
            .inputs().iter().map(|arg| (arg.dtype, arg.shape.clone())).collect();
        let outputs = source.signature
            .outputs().iter().map(|arg| (arg.dtype, arg.shape.clone())).collect();

        Ok(Self { _library: built.library, run: built.run, constants, inputs, outputs, workdir: built.workdir })
    }

    fn run(&mut self, inputs: &[DynTensor<Cpu>], device: &Cpu) -> Result<Vec<DynTensor<Cpu>>, MlirError> {
        // 检查输入长度、shape 和 dtype
        if inputs.len() != self.inputs.len() {
            return Err(MlirError::InputCountMismatch { expected: self.inputs.len(), got: inputs.len() });
        }
        for (idx, ((dtype, shape), tensor)) in self.inputs.iter().zip(inputs).enumerate() {
            if tensor.dtype() != *dtype || tensor.dims() != shape.dims() {
                Err(MlirError::input_mismatch(idx, *dtype, shape.clone(), tensor.dtype(), tensor.shape().clone()))?;
            }
        }

        // 输入封装为 Dyn
        let contiguous = inputs.iter()
            .map(DynTensor::contiguous)
            .collect::<std::result::Result<Vec<_>, _>>()?;

        // 申请输出
        let outputs = self.outputs.iter()
            .map(|(dtype, shape)| DynTensor::zeros(shape, *dtype, device))
            .collect::<luma_tensor::Result<Vec<_>>>()?;

        // 收集 [输入，常量，输出] 的指针
        let mut args = vec![];
        for t in contiguous.iter().chain(self.constants.iter()).chain(outputs.iter()) {
            args.push(tensor_ptr(t)?);
        }

        // SAFETY: `args` points at live, contiguous CPU buffers for the duration
        // of the call; the compiled function's signature and argument order were
        // fixed at compile time.
        unsafe { (self.run)(args.as_mut_ptr()) };

        Ok(outputs)
    }

    /// Directory containing `kernel.mlir`, `kernel.ll`, `kernel.o`, `wrapper.c`,
    /// and the shared library. Useful for studying the pipeline.
    pub fn workdir(&self) -> &Path {
        &self.workdir
    }
}

fn tensor_ptr(tensor: &DynTensor<Cpu>) -> MlirResult<*mut c_void> {
    match tensor {
        DynTensor::Float(t) => Ok(t.storage_read().map(|s| s.ptr())?),
        DynTensor::Int(t) => Ok(t.storage_read().map(|s| s.ptr())?),
        DynTensor::Bool(t) => Ok(t.storage_read().map(|s| s.ptr())?),
    }
}
