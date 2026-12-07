mod codegen;
mod error;
mod kernel;
use super::CompileBackend;
use crate::ir::tir::{DataType, Function, ParamKind};
pub use codegen::{GenerateC, generate_c};
pub use error::{CCompileError, CCompileResult};
pub use kernel::CompiledKernel;
use luma_cpu::{Cpu, CpuBoolStorage, CpuFloatStorage, CpuIntStorage};
use luma_tensor::DynTensor;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::{RwLockReadGuard, RwLockWriteGuard};

/// C JIT backend targeting luma's CPU device.
pub struct CCompileBackend {
    device: Cpu,
    kernel: CompiledKernel,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OpenMpPolicy {
    /// Use OpenMP when the generated kernel has parallel/vectorized loops and
    /// fall back to a serial build if the compiler rejects the flag.
    #[default]
    Auto,
    /// Always pass `-fopenmp`; do not retry on failure.
    Enable,
    /// Never pass `-fopenmp`.
    Disable,
}

#[derive(Clone, Debug, Default)]
pub struct CCompileOptions {
    /// C compiler executable. `None` reads `$LUMA_TVM_CC`, then falls back to `cc`.
    pub cc: Option<PathBuf>,
    /// Extra compiler flags appended after the defaults.
    pub extra_flags: Vec<String>,
    pub openmp: OpenMpPolicy,
    /// Keep the generated source (and the temporary directory) for debugging.
    pub keep_source: bool,
}

impl CCompileBackend {
    pub fn compile_with(func: &Function, device: &Cpu, options: &CCompileOptions) -> CCompileResult<Self> {
        for param in &func.params {
            match &param.kind {
                ParamKind::Scalar(var) => {
                    return Err(CCompileError::ScalarParamUnsupported { index: param.index, name: param.name.clone(), dtype: var.dtype });
                }
                ParamKind::Input(buffer) | ParamKind::Output(buffer) => {
                    data_to_dtype(buffer.ty.dtype)?;
                }
            }
        }
        if !func.params.iter().any(|param| param.is_output()) {
            return Err(CCompileError::NoOutputs);
        }

        let kernel = CompiledKernel::compile(func, options)?;
        Ok(Self { device: device.clone(), kernel })
    }

    pub fn device(&self) -> &Cpu {
        &self.device
    }

    pub fn kernel(&self) -> &CompiledKernel {
        &self.kernel
    }

    fn execute_impl(&self, args: &[DynTensor<Cpu>]) -> CCompileResult<()> {
        let params = self.kernel.params();

        if args.len() != params.len() {
            return Err(CCompileError::ArgCount { expected: params.len(), got: args.len() });
        }

        // The low-level ABI is: every parameter position receives a tensor.
        // Inputs are materialized contiguous; outputs must already be
        // contiguous because the kernel writes directly into caller storage.
        let mut prepared = Vec::with_capacity(args.len());
        for (index, (arg, param)) in args.iter().zip(params).enumerate() {
            let buffer = param.buffer().expect("only tensor params are supported");
            let expected = data_to_dtype(buffer.ty.dtype)?;
            if arg.dtype() != expected {
                return Err(CCompileError::InputDtype { index, expected, got: arg.dtype() });
            }
            if arg.dims() != buffer.ty.shape.as_slice() {
                return Err(CCompileError::InputShape { index, expected: buffer.ty.shape.clone(), got: arg.dims().to_vec() });
            }

            if param.is_output() {
                if !tensor_is_contiguous(arg) {
                    return Err(CCompileError::Unsupported(format!("output argument {index} must be contiguous")));
                }
                prepared.push(arg.clone());
            } else {
                prepared.push(arg.contiguous()?);
            }
        }

        // Keep the storage guards alive for the duration of the C call:
        // inputs are read-locked, outputs are write-locked.
        let mut held = Vec::with_capacity(prepared.len());
        for (tensor, param) in prepared.iter().zip(params) {
            held.push(prepare_argument(tensor, param.is_output())?);
        }
        let mut c_args: Vec<*mut c_void> = held.iter().map(PreparedArgument::pointer).collect();

        // Safety: every pointer comes from a live guard held in `held`, its
        // dtype/shape was checked above, and output pointers are mutable.
        // `invoke_raw` checks count/null/alias.
        unsafe { self.kernel.invoke_raw(&mut c_args)? };

        Ok(())
    }
}

fn tensor_is_contiguous(tensor: &DynTensor<Cpu>) -> bool {
    match tensor {
        DynTensor::Float(tensor) => tensor.is_contiguous(),
        DynTensor::Int(tensor) => tensor.is_contiguous(),
        DynTensor::Bool(tensor) => tensor.is_contiguous(),
    }
}

enum PreparedArgument<'a> {
    F32Read { _guard: RwLockReadGuard<'a, CpuFloatStorage>, pointer: *mut c_void },
    F32Write { _guard: RwLockWriteGuard<'a, CpuFloatStorage>, pointer: *mut c_void },
    I32Read { _guard: RwLockReadGuard<'a, CpuIntStorage>, pointer: *mut c_void },
    I32Write { _guard: RwLockWriteGuard<'a, CpuIntStorage>, pointer: *mut c_void },
    BoolRead { _guard: RwLockReadGuard<'a, CpuBoolStorage>, pointer: *mut c_void },
    BoolWrite { _guard: RwLockWriteGuard<'a, CpuBoolStorage>, pointer: *mut c_void },
}

impl PreparedArgument<'_> {
    fn pointer(&self) -> *mut c_void {
        match self {
            PreparedArgument::F32Read { pointer, .. }
            | PreparedArgument::F32Write { pointer, .. }
            | PreparedArgument::I32Read { pointer, .. }
            | PreparedArgument::I32Write { pointer, .. }
            | PreparedArgument::BoolRead { pointer, .. }
            | PreparedArgument::BoolWrite { pointer, .. } => *pointer,
        }
    }
}

fn prepare_argument<'a>(tensor: &'a DynTensor<Cpu>, writable: bool) -> CCompileResult<PreparedArgument<'a>> {
    match tensor {
        DynTensor::Float(tensor) => {
            let offset = tensor.layout().start_offset();
            if writable {
                let mut guard = tensor.storage_write()?;
                let pointer = match &mut *guard {
                    CpuFloatStorage::F32(values, _) => (unsafe { values.as_mut_ptr().add(offset) }) as *mut c_void,
                    _ => return Err(CCompileError::MalformedIr("unexpected float storage variant".to_string())),
                };
                Ok(PreparedArgument::F32Write { _guard: guard, pointer })
            } else {
                let guard = tensor.storage_read()?;
                let pointer = match &*guard {
                    CpuFloatStorage::F32(values, _) => (unsafe { values.as_ptr().add(offset) }) as *mut c_void,
                    _ => return Err(CCompileError::MalformedIr("unexpected float storage variant".to_string())),
                };
                Ok(PreparedArgument::F32Read { _guard: guard, pointer })
            }
        }
        DynTensor::Int(tensor) => {
            let offset = tensor.layout().start_offset();
            if writable {
                let mut guard = tensor.storage_write()?;
                let pointer = match &mut *guard {
                    CpuIntStorage::I32(values, _) => (unsafe { values.as_mut_ptr().add(offset) }) as *mut c_void,
                    _ => return Err(CCompileError::MalformedIr("unexpected int storage variant".to_string())),
                };
                Ok(PreparedArgument::I32Write { _guard: guard, pointer })
            } else {
                let guard = tensor.storage_read()?;
                let pointer = match &*guard {
                    CpuIntStorage::I32(values, _) => (unsafe { values.as_ptr().add(offset) }) as *mut c_void,
                    _ => return Err(CCompileError::MalformedIr("unexpected int storage variant".to_string())),
                };
                Ok(PreparedArgument::I32Read { _guard: guard, pointer })
            }
        }
        DynTensor::Bool(tensor) => {
            let offset = tensor.layout().start_offset();
            if writable {
                let mut guard = tensor.storage_write()?;
                let pointer = (unsafe { guard.0.as_mut_ptr().add(offset) }) as *mut c_void;
                Ok(PreparedArgument::BoolWrite { _guard: guard, pointer })
            } else {
                let guard = tensor.storage_read()?;
                let pointer = (unsafe { guard.0.as_ptr().add(offset) }) as *mut c_void;
                Ok(PreparedArgument::BoolRead { _guard: guard, pointer })
            }
        }
    }
}

impl CompileBackend for CCompileBackend {
    type Dev = Cpu;
    type Options = CCompileOptions;
    type Error = CCompileError;

    fn compile(func: &Function, device: &Cpu, options: &CCompileOptions) -> CCompileResult<Self> {
        Self::compile_with(func, device, options)
    }

    fn execute(&self, args: &[DynTensor<Cpu>]) -> CCompileResult<()> {
        self.execute_impl(args)
    }
}

fn data_to_dtype(dtype: DataType) -> CCompileResult<luma_tensor::DType> {
    match dtype {
        DataType::Float32 => Ok(luma_tensor::DType::F32),
        DataType::Int32 => Ok(luma_tensor::DType::I32),
        DataType::Bool => Ok(luma_tensor::DType::Bool),
        other => Err(CCompileError::UnsupportedDtype(other)),
    }
}
