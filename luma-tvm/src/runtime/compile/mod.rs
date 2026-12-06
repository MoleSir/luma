pub mod c;
pub mod rust;
use crate::{
    ir::{FuncId, tir},
    module::{FuncBody, Module},
    runtime::{RuntimeError, RuntimeResult},
};
use luma_tensor::{Device, DynTensor};
use std::collections::HashMap;

/// A compiled execution backend for a single [`Function`].
///
/// Implementations are device-specific: the C backend uses `Cpu`, while a
/// future GPU backend would use its own device type. The trait is deliberately
/// small — compilation produces `Self`, and `execute` runs one call.
pub trait CompileBackend: Sized {
    type Dev: Device;
    type Options: Sized + Default;
    type Error: std::error::Error;

    /// Compile `func` for `device`. The backend instance is the compiled artifact.
    fn compile(func: &tir::Function, device: &Self::Dev, options: &Self::Options) -> Result<Self, Self::Error>;

    /// Run one call.
    ///
    /// Inputs follow the order of `ParamKind::Input` entries in `Function::params`;
    /// the returned outputs follow the order of `ParamKind::Output` entries.
    fn execute(&self, inputs: &[DynTensor<Self::Dev>]) -> Result<Vec<DynTensor<Self::Dev>>, Self::Error>;
}

pub struct Executable<B: CompileBackend> {
    pub module: Module,
    pub kernels: HashMap<FuncId, B>,
}

impl<B: CompileBackend> Executable<B> {
    pub fn compile(module: Module, device: &B::Dev, options: &B::Options) -> RuntimeResult<Self> {
        module.validate()?;

        // 编译所有 tir::Function
        let mut kernels = HashMap::new();
        for module_func in module.functions() {
            if let FuncBody::Tir(func) = &module_func.body {
                let kernel = B::compile(func, device, options).map_err(|err| RuntimeError::Backend(err.to_string()))?;
                kernels.insert(module_func.id, kernel);
            }
        }

        // TODO opt

        Ok(Self { module, kernels })
    }
}
