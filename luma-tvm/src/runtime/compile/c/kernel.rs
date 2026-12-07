use super::CCompileOptions;
use super::OpenMpPolicy;
use super::codegen::generate_c;
use super::error::{CCompileError, CCompileResult};
use crate::ir::tir::{Function, Param, ParamKind};
use std::ffi::c_void;
use std::path::PathBuf;
#[cfg(unix)]
use std::process::Command;

pub type KernelFn = unsafe extern "C" fn(*mut *mut c_void);

/// A compiled C kernel plus its parameter metadata.
pub struct CompiledKernel {
    function_name: String,
    function: KernelFn,
    params: Vec<Param>,
    _library: &'static libloading::Library,
}

impl CompiledKernel {
    #[cfg(not(unix))]
    pub fn compile(func: &Function, options: &CCompileOptions) -> CCompileResult<Self> {
        Err(CCompileError::UnsupportedPlatform)
    }

    #[cfg(unix)]
    pub fn compile(func: &Function, options: &CCompileOptions) -> CCompileResult<Self> {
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
}

impl CompiledKernel {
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
                let numel = buffer.ty.num_elements();
                if numel == 0 {
                    continue;
                }
                if args[index].is_null() {
                    return Err(CCompileError::NullArgument { index, name: param.name.clone(), numel });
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

    pub fn params(&self) -> &[Param] {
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
    pub(crate) fn inputs(&self) -> impl Iterator<Item = &Param> {
        self.params.iter().filter(|param| param.is_input())
    }

    #[allow(unused)]
    pub(crate) fn outputs(&self) -> impl Iterator<Item = &Param> {
        self.params.iter().filter(|param| param.is_output())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::tir::stmt::seq;
    use crate::ir::tir::{DataType, FunctionBuilder, grid};

    #[test]
    fn function_builder_alloc_buffer_is_flagged_when_undeclared() {
        use super::super::codegen::generate_c;
        use crate::ir::tir::Buffer;

        let mut builder = FunctionBuilder::new("main");
        let a = builder.output_param("A", [4], DataType::Float32);
        let ghost = Buffer::new("ghost", [4], DataType::Float32);
        let body = grid([("i", 4)], |[i]| {
            let first = a.store([i], 1.0f32);
            let second = ghost.store([i], 2.0f32);
            seq([first, second])
        });
        let func = builder.finish(body);
        assert!(matches!(generate_c(&func), Err(CCompileError::UndeclaredBuffer(_))));
    }
}
