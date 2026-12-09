mod codegen;
mod codegenx;
mod error;
use super::CompiledKernel;
use crate::ir::tir;
use crate::ir::tir::{DType, ParamKind};
pub use codegen::{GenerateC, generate_c};
pub use codegenx::{GenerateCX, generate_cx};
pub use error::{CCompileError, CCompileResult};
use luma_cpu::{Cpu, CpuBoolStorage, CpuFloatStorage, CpuIntStorage};
use luma_tensor::DynTensor;
use std::ffi::c_void;
use std::path::PathBuf;
#[cfg(unix)]
use std::process::Command;
use std::sync::{RwLockReadGuard, RwLockWriteGuard};

// ===================================================================================================== //
//                      Type
// ===================================================================================================== //

pub type KernelFn = unsafe extern "C" fn(*mut *mut c_void);

pub struct CCompiledKernel {
    function_name: String,
    function: KernelFn,
    params: Vec<tir::Param>,
    _library: &'static libloading::Library,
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

// ===================================================================================================== //
//                      traits
// ===================================================================================================== //

impl CompiledKernel for CCompiledKernel {
    type Dev = Cpu;
    type Error = CCompileError;
    type Options = CCompileOptions;

    #[cfg(not(unix))]
    fn compile(func: &tir::Function, options: &Self::Options) -> Result<Self, Self::Error> {
        Err(CCompileError::UnsupportedPlatform)
    }

    #[cfg(unix)]
    fn compile(func: &tir::Function, options: &Self::Options) -> Result<Self, Self::Error> {
        use libloading::os::unix::{Library as UnixLibrary, RTLD_LOCAL, RTLD_NOW};

        let generated = generate_c(func)?;

        let dir = tempfile::tempdir()?;
        let source_path = dir.path().join("kernel.c");
        std::fs::write(&source_path, &generated.source)?;
        let library_path = dir.path().join(format!("kernel{}", std::env::consts::DLL_SUFFIX));

        let cc = options.cc.clone().or_else(|| std::env::var_os("LUMA_TVM_CC").map(PathBuf::from)).unwrap_or_else(|| PathBuf::from("cc"));

        let use_openmp = match options.openmp {
            OpenMpPolicy::Enable => true,
            OpenMpPolicy::Disable => false,
            OpenMpPolicy::Auto => generated.needs_parallel || generated.needs_simd,
        };

        let build = |openmp: bool| -> CCompileResult<std::process::Output> {
            let mut command = Command::new(&cc);
            command.args(["-O3", "-std=c11", "-fPIC", "-shared"]);
            if openmp {
                command.arg("-fopenmp");
            }
            command.arg(&source_path).arg("-o").arg(&library_path).arg("-lm");
            command.args(&options.extra_flags);
            command.output().map_err(|error| {
                if error.kind() == std::io::ErrorKind::NotFound {
                    CCompileError::CompilerNotFound(cc.display().to_string())
                } else {
                    CCompileError::Io(error)
                }
            })
        };

        let mut output = build(use_openmp)?;
        if !output.status.success() && use_openmp && options.openmp == OpenMpPolicy::Auto {
            let with_openmp = String::from_utf8_lossy(&output.stderr).into_owned();
            output = build(false)?;
            if !output.status.success() {
                let without_openmp = String::from_utf8_lossy(&output.stderr).into_owned();
                return Err(CCompileError::CompileFailed {
                    command: cc.display().to_string(),
                    status: output.status.to_string(),
                    stderr: format!("without -fopenmp:\n{without_openmp}\nwith -fopenmp:\n{with_openmp}"),
                    c_source: generated.source.clone(),
                });
            }
        } else if !output.status.success() {
            return Err(CCompileError::CompileFailed {
                command: cc.display().to_string(),
                status: output.status.to_string(),
                stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
                c_source: generated.source.clone(),
            });
        }

        if options.keep_source {
            let kept = dir.keep();
            eprintln!("luma-tvm: C source kept at {}", kept.display());
        }

        let library = unsafe { UnixLibrary::open(Some(&library_path), RTLD_NOW | RTLD_LOCAL) }
            .map_err(|error| CCompileError::Load { path: library_path.display().to_string(), message: error.to_string() })?;
        let library: libloading::Library = library.into();
        let function = unsafe {
            let symbol = library
                .get::<KernelFn>(generated.function.as_bytes())
                .map_err(|_| CCompileError::SymbolNotFound(generated.function.clone()))?;
            *symbol
        };
        let library = Box::leak(Box::new(library));

        Ok(Self { params: func.params.clone(), function_name: generated.function.clone(), function, _library: library })
    }

    fn run(&self, args: &[DynTensor<Self::Dev>]) -> Result<(), Self::Error> {
        let params = self.params();

        // `CompiledKernel::compile` produces a raw kernel and also supports
        // scalar parameters via `invoke_raw`. The tensor-based `execute` ABI
        // below is stricter: every parameter must be a buffer, and at least
        // one output buffer must exist.
        for param in params {
            if let ParamKind::Scalar(var) = &param.kind {
                return Err(CCompileError::ScalarParamUnsupported { index: param.index, name: param.name.to_string(), dtype: var.vtype });
            }
        }
        if !params.iter().any(|param| param.is_output()) {
            return Err(CCompileError::NoOutputs);
        }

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
            if arg.dims() != buffer.ty.shape.dims() {
                return Err(CCompileError::InputShape { index, expected: buffer.ty.shape.dims().to_vec(), got: arg.dims().to_vec() });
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
        unsafe { self.invoke_raw(&mut c_args)? };

        Ok(())
    }
}

// ===================================================================================================== //
//                      api
// ===================================================================================================== //

impl CCompiledKernel {
    /// # Safety
    /// `args` must match the kernel parameter list in number, dtype and shape,
    /// and every pointer must stay valid for the duration of the call.
    pub(crate) unsafe fn invoke(&self, args: &mut [*mut c_void]) -> CCompileResult<()> {
        unsafe { (self.function)(args.as_mut_ptr()) };
        Ok(())
    }

    /// Invoke the raw kernel. `args[i]` corresponds to `Function::params[i]`.
    ///
    /// Buffer parameters must point to contiguous elements of the matching
    /// dtype/shape; output buffer pointers must be writable. Scalar parameters
    /// point to a value of the parameter dtype; for a `Handle` scalar the
    /// pointer itself is the value (matching the generated C).
    ///
    /// # Safety
    /// The caller is responsible for pointer validity, dtype/shape correctness,
    /// and keeping the pointed-to storage alive for the duration of the call.
    /// Non-empty buffer pointers must not alias each other.
    pub unsafe fn invoke_raw(&self, args: &mut [*mut c_void]) -> CCompileResult<()> {
        let expected = self.params().len();
        if args.len() != expected {
            return Err(CCompileError::ArgCount { expected, got: args.len() });
        }

        let mut non_empty = Vec::new();
        for (index, param) in self.params().iter().enumerate() {
            if let ParamKind::Input(buffer) | ParamKind::Output(buffer) = &param.kind {
                let numel = buffer.ty.element_count();
                if numel == 0 {
                    continue;
                }
                if args[index].is_null() {
                    return Err(CCompileError::NullArgument { index, name: param.name.to_string(), numel });
                }
                non_empty.push((index, args[index]));
            }
        }
        for i in 0..non_empty.len() {
            for j in (i + 1)..non_empty.len() {
                if non_empty[i].1 == non_empty[j].1 {
                    return Err(CCompileError::AliasedArguments { first: non_empty[i].0, second: non_empty[j].0 });
                }
            }
        }

        unsafe { self.invoke(args) }
    }

    pub fn function_name(&self) -> &str {
        &self.function_name
    }

    pub fn params(&self) -> &[tir::Param] {
        &self.params
    }

    #[allow(unused)]
    pub(crate) fn input_count(&self) -> usize {
        self.params.iter().filter(|param| param.is_input()).count()
    }

    #[allow(unused)]
    pub(crate) fn output_count(&self) -> usize {
        self.params.iter().filter(|param| param.is_output()).count()
    }

    #[allow(unused)]
    pub(crate) fn inputs(&self) -> impl Iterator<Item = &tir::Param> {
        self.params.iter().filter(|param| param.is_input())
    }

    #[allow(unused)]
    pub(crate) fn outputs(&self) -> impl Iterator<Item = &tir::Param> {
        self.params.iter().filter(|param| param.is_output())
    }
}

// ===================================================================================================== //
//                      utils
// ===================================================================================================== //

fn data_to_dtype(dtype: DType) -> CCompileResult<luma_tensor::DType> {
    match dtype {
        DType::F32 => Ok(luma_tensor::DType::F32),
        DType::I32 => Ok(luma_tensor::DType::I32),
        DType::Bool => Ok(luma_tensor::DType::Bool),
        other => Err(CCompileError::UnsupportedDtype(other)),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::tir::stmt::seq;
    use crate::ir::tir::{DType, FunctionBuilder, grid};

    #[test]
    fn function_builder_alloc_buffer_is_flagged_when_undeclared() {
        use super::codegen::generate_c;
        use crate::ir::tir::Buffer;

        let mut builder = FunctionBuilder::new("main");
        let a = builder.param_output("A", [4], DType::F32);
        let ghost = Buffer::new_param("ghost", [4], DType::F32);
        let body = grid([("i", 4)], |[i]| {
            let first = a.store([i], 1.0f32);
            let second = ghost.store([i], 2.0f32);
            seq([first, second])
        });
        let func = builder.build(body);
        assert!(matches!(generate_c(&func), Err(CCompileError::UndeclaredBuffer(_))));
    }
}
