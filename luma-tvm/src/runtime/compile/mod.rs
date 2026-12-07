pub mod c;
pub mod rust;
use crate::{
    ir::tir,
    module::{FuncBody, Module},
    runtime::{RuntimeError, RuntimeResult},
};
use luma_tensor::{Device, DynTensor};
use std::collections::HashMap;

/// A compiled execution backend for a single [`Function`].
pub trait CompiledKernel: Sized {
    type Dev: Device;
    type Options: Sized + Default;
    type Error: std::error::Error;

    /// Compile `func` for `device`. The backend instance is the compiled artifact.
    fn compile(func: &tir::Function, options: &Self::Options) -> Result<Self, Self::Error>;

    /// Execute one call with the complete TIR parameter list.
    ///
    /// `args` has exactly one tensor per `Function::params` entry, in order:
    /// inputs and outputs are both supplied by the caller, and the kernel
    /// writes into output buffers. The backend allocates no result tensors.
    fn run(&self, args: &[DynTensor<Self::Dev>]) -> Result<(), Self::Error>;
}

pub struct VMExecutable<B: CompiledKernel> {
    pub module: Module,
    pub kernels: HashMap<String, B>,
}

impl<B: CompiledKernel> VMExecutable<B> {
    pub fn compile(module: Module, options: &B::Options) -> RuntimeResult<Self> {
        module.validate()?;

        // 编译所有 tir::Function
        let mut kernels = HashMap::new();
        for module_func in module.functions() {
            if let FuncBody::Tir(func) = &module_func.body {
                let kernel = B::compile(func, options).map_err(|err| RuntimeError::Backend(err.to_string()))?;
                kernels.insert(module_func.name.clone(), kernel);
            }
        }

        // TODO opt

        Ok(Self { module, kernels })
    }
}
