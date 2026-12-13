//! Toolchain driver for the MLIR backend.
//!
//! M1 deliberately shells out instead of linking MLIR into Rust:
//!
//! ```text
//! kernel.mlir --mlir-opt--> kernel.llvm.mlir
//!             --mlir-translate--> kernel.ll
//!             --llc--> kernel.o
//! wrapper.c + kernel.o --cc--> libluma_mlir.so
//! ```
//!
//! `mlir-runner` is intentionally not used: its JIT entry point only invokes
//! functions with no arguments.

use super::lower::KernelSource;
use super::{MlirError, MlirResult};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) struct CompiledLibrary {
    pub library: libloading::Library,
    pub run: unsafe extern "C" fn(*mut *mut c_void),
    pub workdir: PathBuf,
}

#[derive(Debug, Clone)]
pub struct MlirConfig {
    pub mlir_opt: PathBuf,
    pub mlir_translate: PathBuf,
    pub llc: PathBuf,
    pub cc: PathBuf,
    pub dump_dir: Option<PathBuf>,
}

impl CompiledLibrary {
    pub(crate) fn build(source: &KernelSource, config: &MlirConfig) -> MlirResult<CompiledLibrary> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let base = config.dump_dir.clone().unwrap_or_else(|| std::env::temp_dir().join("luma-mlir"));
        let workdir = base.join(format!("run-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&workdir)?;

        let kernel_mlir = workdir.join("kernel.mlir");
        let llvm_mlir = workdir.join("kernel.llvm.mlir");
        let llvm_ir = workdir.join("kernel.ll");
        let object = workdir.join("kernel.o");
        let wrapper = workdir.join("wrapper.c");
        let library = workdir.join(format!("{}luma_mlir{}", std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX));

        std::fs::write(&kernel_mlir, &source.mlir)?;
        std::fs::write(&wrapper, &source.wrapper_c)?;

        run(
            "mlir-opt",
            config.mlir_opt.as_path(),
            [
                "--convert-linalg-to-loops",
                "--lower-affine",
                "--convert-scf-to-cf",
                "--expand-strided-metadata",
                "--convert-math-to-funcs",
                "--convert-arith-to-llvm",
                "--convert-math-to-llvm",
                "--convert-math-to-libm",
                "--convert-cf-to-llvm",
                "--convert-func-to-llvm=use-bare-ptr-memref-call-conv=1",
                "--finalize-memref-to-llvm",
                "--reconcile-unrealized-casts",
            ],
            Some(&kernel_mlir),
            &["-o", path_str(&llvm_mlir)],
        )?;

        run("mlir-translate", config.mlir_translate.as_path(), ["--mlir-to-llvmir"], Some(&llvm_mlir), &["-o", path_str(&llvm_ir)])?;

        run(
            "llc",
            config.llc.as_path(),
            ["-filetype=obj", "-relocation-model=pic", "-O3"],
            Some(&llvm_ir),
            &["-o", path_str(&object)],
        )?;

        let mut cc = Command::new(&config.cc);
        cc.arg("-shared").arg("-fPIC").arg("-O3").arg(&wrapper).arg(&object).arg("-lm").arg("-o").arg(&library);
        check_output(&mut cc, "cc")?;

        // The library must outlive the function pointer; both are kept in
        // `MlirGraphBackend`.
        let lib = unsafe { libloading::Library::new(&library) }.map_err(|source| MlirError::LoadLibrary { path: library.clone(), source })?;
        let run = unsafe {
            let symbol =
                lib.get::<unsafe extern "C" fn(*mut *mut c_void)>(b"luma_run\0").map_err(|source| MlirError::MissingSymbol { source })?;
            *symbol
        };

        Ok(CompiledLibrary { library: lib, run, workdir })
    }
}

impl Default for MlirConfig {
    fn default() -> Self {
        Self::from_env()
    }
}

impl MlirConfig {
    /// Resolve tools from the environment:
    ///
    /// - `MLIR_OPT`, `MLIR_TRANSLATE`, `LLC`, `CC` override individual tools;
    /// - `MLIR_BIN_DIR` (or `LLVM_BIN_DIR`) supplies a bin directory;
    /// - `LUMA_MLIR_DUMP` keeps generated files in a stable directory.
    pub fn from_env() -> Self {
        let bin_dir = std::env::var_os("MLIR_BIN_DIR").or_else(|| std::env::var_os("LLVM_BIN_DIR")).map(PathBuf::from);
        let tool = |name: &str| match &bin_dir {
            Some(dir) => dir.join(name),
            None => PathBuf::from(name),
        };
        Self {
            mlir_opt: std::env::var_os("MLIR_OPT").map(PathBuf::from).unwrap_or_else(|| tool("mlir-opt")),
            mlir_translate: std::env::var_os("MLIR_TRANSLATE").map(PathBuf::from).unwrap_or_else(|| tool("mlir-translate")),
            llc: std::env::var_os("LLC").map(PathBuf::from).unwrap_or_else(|| tool("llc")),
            cc: std::env::var_os("CC").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("cc")),
            dump_dir: std::env::var_os("LUMA_MLIR_DUMP").map(PathBuf::from),
        }
    }
}

fn run<const N: usize>(tool_name: &'static str, program: &Path, flags: [&str; N], input: Option<&Path>, output: &[&str]) -> MlirResult<()> {
    let mut cmd = Command::new(program);
    cmd.args(flags);
    if let Some(input) = input {
        cmd.arg(input);
    }
    cmd.args(output);
    check_output(&mut cmd, tool_name)
}

fn check_output(cmd: &mut Command, stage: &'static str) -> MlirResult<()> {
    let tool = cmd.get_program().to_string_lossy().into_owned();
    let output = cmd.output().map_err(|source| MlirError::ToolSpawn { stage, tool: tool.clone(), source })?;
    if output.status.success() {
        return Ok(());
    }
    Err(MlirError::ToolFailed {
        stage,
        tool,
        status: output.status.to_string(),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    })
}

fn path_str(path: &Path) -> &str {
    path.to_str().expect("MLIR workdir path is not valid UTF-8")
}
