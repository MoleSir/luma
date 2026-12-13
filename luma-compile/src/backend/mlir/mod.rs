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

mod emit;
mod error;
mod expr;
mod pipeline;
mod types;

#[cfg(test)]
mod tests;

use crate::Graph;
use crate::backend::GraphBackend;
use emit::Emitted;
use luma_cpu::{Cpu, CpuBoolStorage, CpuFloatStorage, CpuIntStorage};
use luma_tensor::dtype::BoolDType;
use luma_tensor::{Bool, DType, DTypeKindTag, DynTensor, Float, Int, Shape, Tensor};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::{RwLockReadGuard, RwLockWriteGuard};

pub use error::{MlirError, MlirResult};
pub use pipeline::MlirConfig;

pub struct MlirGraphBackend {
    _library: libloading::Library,
    run: unsafe extern "C" fn(*mut *mut c_void),
    constants: Vec<DynTensor<Cpu>>,
    inputs: Vec<(DType, Shape)>,
    outputs: Vec<(DType, Shape)>,
    workdir: PathBuf,
}

impl MlirGraphBackend {
    /// Compile with an explicit toolchain configuration.
    pub fn compile_with(graph: &Graph, device: &Cpu, config: &MlirConfig) -> MlirResult<Self> {
        let emitted: Emitted = emit::emit(graph)?;
        let built = pipeline::build(&emitted, config)?;

        let constants = emitted
            .constants
            .iter()
            .map(|spec| DynTensor::from_bytes(&spec.data.0, spec.dtype, spec.shape.clone(), device))
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(Self {
            _library: built.library,
            run: built.run,
            constants,
            inputs: emitted.input_specs,
            outputs: emitted.output_specs,
            workdir: built.workdir,
        })
    }

    /// Directory containing `kernel.mlir`, `kernel.ll`, `kernel.o`, `wrapper.c`,
    /// and the shared library. Useful for studying the pipeline.
    pub fn workdir(&self) -> &Path {
        &self.workdir
    }
}

impl GraphBackend for MlirGraphBackend {
    type Dev = Cpu;
    type Err = MlirError;

    fn compile(graph: &Graph, device: &Self::Dev) -> Result<Self, Self::Err> {
        Self::compile_with(graph, device, &MlirConfig::from_env())
    }

    fn run(&mut self, inputs: &[DynTensor<Cpu>], device: &Cpu) -> Result<Vec<DynTensor<Cpu>>, Self::Err> {
        if inputs.len() != self.inputs.len() {
            return Err(MlirError::InputCountMismatch { expected: self.inputs.len(), got: inputs.len() });
        }

        for (idx, ((dtype, shape), tensor)) in self.inputs.iter().zip(inputs).enumerate() {
            if tensor.dtype() != *dtype || tensor.dims() != shape.dims() {
                return Err(MlirError::InputMismatch {
                    idx,
                    expected_dtype: *dtype,
                    expected_shape: shape.clone(),
                    got_dtype: tensor.dtype(),
                    got_shape: tensor.shape().clone(),
                });
            }
        }

        // MLIR sees identity-layout memrefs; materialize contiguous copies for
        // non-contiguous inputs (same policy as the C/TVM backend).
        let contiguous = inputs.iter().map(DynTensor::contiguous).collect::<std::result::Result<Vec<_>, _>>()?;

        let mut outputs = self.outputs.iter().map(|(dtype, shape)| alloc_output(*dtype, shape, device)).collect::<MlirResult<Vec<_>>>()?;

        let mut read_holds = Vec::with_capacity(contiguous.len() + self.constants.len());
        for tensor in contiguous.iter().chain(self.constants.iter()) {
            read_holds.push(ReadHold::new(tensor)?);
        }
        let mut write_holds = outputs.iter_mut().map(WriteHold::new).collect::<MlirResult<Vec<_>>>()?;

        let mut args = Vec::with_capacity(read_holds.len() + write_holds.len());
        args.extend(read_holds.iter().map(ReadHold::ptr));
        args.extend(write_holds.iter_mut().map(WriteHold::ptr));
        debug_assert_eq!(args.len(), self.inputs.len() + self.constants.len() + self.outputs.len());

        // SAFETY: `args` points at live, contiguous CPU buffers for the duration
        // of the call; the compiled function's signature and argument order were
        // fixed at compile time.
        unsafe { (self.run)(args.as_mut_ptr()) };

        drop(write_holds);
        drop(read_holds);
        Ok(outputs)
    }
}

fn alloc_output(dtype: DType, shape: &Shape, device: &Cpu) -> MlirResult<DynTensor<Cpu>> {
    Ok(match dtype.kind() {
        DTypeKindTag::Float => Tensor::<Cpu, Float>::zeros(shape.clone(), (device, dtype.as_float()))?.into(),
        DTypeKindTag::Int => Tensor::<Cpu, Int>::zeros(shape.clone(), (device, dtype.as_int()))?.into(),
        DTypeKindTag::Bool => Tensor::<Cpu, Bool>::zeros(shape.clone(), (device, BoolDType::Bool))?.into(),
    })
}

enum ReadHold<'a> {
    Float(RwLockReadGuard<'a, CpuFloatStorage>),
    Int(RwLockReadGuard<'a, CpuIntStorage>),
    Bool(RwLockReadGuard<'a, CpuBoolStorage>),
}

impl<'a> ReadHold<'a> {
    fn new(tensor: &'a DynTensor<Cpu>) -> MlirResult<Self> {
        Ok(match tensor {
            DynTensor::Float(t) => Self::Float(t.storage_read()?),
            DynTensor::Int(t) => Self::Int(t.storage_read()?),
            DynTensor::Bool(t) => Self::Bool(t.storage_read()?),
        })
    }

    fn ptr(&self) -> *mut c_void {
        match self {
            Self::Float(g) => match &**g {
                CpuFloatStorage::F32(v, _) => v.as_ptr() as *mut c_void,
                CpuFloatStorage::F64(v, _) => v.as_ptr() as *mut c_void,
                CpuFloatStorage::F16(v, _) => v.as_ptr() as *mut c_void,
                CpuFloatStorage::BF16(v, _) => v.as_ptr() as *mut c_void,
            },
            Self::Int(g) => match &**g {
                CpuIntStorage::I32(v, _) => v.as_ptr() as *mut c_void,
                CpuIntStorage::U32(v, _) => v.as_ptr() as *mut c_void,
                CpuIntStorage::U8(v, _) => v.as_ptr() as *mut c_void,
            },
            Self::Bool(g) => g.0.as_ptr() as *mut c_void,
        }
    }
}

enum WriteHold<'a> {
    Float(RwLockWriteGuard<'a, CpuFloatStorage>),
    Int(RwLockWriteGuard<'a, CpuIntStorage>),
    Bool(RwLockWriteGuard<'a, CpuBoolStorage>),
}

impl<'a> WriteHold<'a> {
    fn new(tensor: &'a mut DynTensor<Cpu>) -> MlirResult<Self> {
        Ok(match tensor {
            DynTensor::Float(t) => Self::Float(t.storage_write()?),
            DynTensor::Int(t) => Self::Int(t.storage_write()?),
            DynTensor::Bool(t) => Self::Bool(t.storage_write()?),
        })
    }

    fn ptr(&mut self) -> *mut c_void {
        match self {
            Self::Float(g) => match &mut **g {
                CpuFloatStorage::F32(v, _) => v.as_mut_ptr() as *mut c_void,
                CpuFloatStorage::F64(v, _) => v.as_mut_ptr() as *mut c_void,
                CpuFloatStorage::F16(v, _) => v.as_mut_ptr() as *mut c_void,
                CpuFloatStorage::BF16(v, _) => v.as_mut_ptr() as *mut c_void,
            },
            Self::Int(g) => match &mut **g {
                CpuIntStorage::I32(v, _) => v.as_mut_ptr() as *mut c_void,
                CpuIntStorage::U32(v, _) => v.as_mut_ptr() as *mut c_void,
                CpuIntStorage::U8(v, _) => v.as_mut_ptr() as *mut c_void,
            },
            Self::Bool(g) => g.0.as_mut_ptr() as *mut c_void,
        }
    }
}
