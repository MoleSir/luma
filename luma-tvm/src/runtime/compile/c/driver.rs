use super::error::{CCompileError, CCompileResult};
use super::lower::{GenerateC, generate_c};
use crate::ir::tir::Function;
use std::ffi::c_void;
use std::path::PathBuf;
#[cfg(unix)]
use std::process::Command;

/// The signature of a generated kernel: `void kernel(void** args)`.
pub type KernelFn = unsafe extern "C" fn(*mut *mut c_void);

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
pub struct CompileOptions {
    /// C compiler executable. `None` reads `$LUMA_TVM_CC`, then falls back to `cc`.
    pub cc: Option<PathBuf>,
    /// Extra compiler flags appended after the defaults.
    pub extra_flags: Vec<String>,
    pub openmp: OpenMpPolicy,
    /// Keep the generated source (and the temporary directory) for debugging.
    pub keep_source: bool,
}

/// A loaded shared object containing one generated kernel.
pub struct CModule {
    function_name: String,
    function: KernelFn,
    /// Intentionally leaked: unloading a libgomp-backed DSO can crash the
    /// process. Each compiled kernel keeps its mapping for the process lifetime.
    _library: &'static libloading::Library,
}

impl CModule {
    pub fn compile(func: &Function, options: &CompileOptions) -> CCompileResult<Self> {
        let generated = generate_c(func)?;
        Self::from_generated(&generated, options)
    }

    #[cfg(not(unix))]
    fn from_generated(_generated: &GenerateC, _options: &CompileOptions) -> CCompileResult<Self> {
        Err(CCompileError::UnsupportedPlatform)
    }

    #[cfg(unix)]
    fn from_generated(generated: &GenerateC, options: &CompileOptions) -> CCompileResult<Self> {
        use libloading::os::unix::{Library as UnixLibrary, RTLD_LOCAL, RTLD_NOW};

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

        Ok(Self { function_name: generated.function.clone(), function, _library: library })
    }

    pub fn function_name(&self) -> &str {
        &self.function_name
    }

    /// # Safety
    /// `args` must match the kernel parameter list in number, dtype and shape,
    /// and every pointer must stay valid for the duration of the call.
    pub(crate) unsafe fn invoke(&self, args: &mut [*mut c_void]) -> CCompileResult<()> {
        unsafe { (self.function)(args.as_mut_ptr()) };
        Ok(())
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::ir::tir::{DataType, Function, FunctionBuilder};

    fn simple_func() -> Function {
        let mut builder = FunctionBuilder::new("main");
        let a = builder.param("A", [4], DataType::Float32);
        builder.finish(crate::ir::tir::Stmt::Evaluate(a.load([0usize])))
    }

    #[test]
    fn reports_missing_compiler() {
        let options = CompileOptions { cc: Some(PathBuf::from("/definitely/not/a/cc")), ..Default::default() };
        assert!(matches!(CModule::compile(&simple_func(), &options), Err(CCompileError::CompilerNotFound(_))));
    }

    #[test]
    fn reports_compile_failure() {
        let options = CompileOptions { cc: Some(PathBuf::from("/bin/false")), ..Default::default() };
        assert!(matches!(CModule::compile(&simple_func(), &options), Err(CCompileError::CompileFailed { .. })));
    }
}
