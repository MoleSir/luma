mod compile;
mod error;
mod vm;
pub mod target;
pub use compile::*;
pub use error::*;
pub use vm::*;
pub use luma_tensor::{DynTensor, Tensor, Float, Int, Bool};
use crate::Module;

pub struct ModuleRuntime<C: CompiledKernel> {
    execute: VMExecutable<C>,
}

impl<C: CompiledKernel> ModuleRuntime<C> {
    pub fn compile(module: &Module, options: &C::Options) -> RuntimeResult<Self> {
        let execute = VMExecutable::compile(module, options)?;
        Ok(Self { execute })
    }

    pub fn run(&self, inputs: &[DynTensor<C::Dev>], device: &C::Dev) -> RuntimeResult<Vec<DynTensor<C::Dev>>> {
        VirtualMachine::new(&self.execute, device).run(inputs)
    }

    pub fn run_entry(&self, entry: &str, inputs: &[DynTensor<C::Dev>], device: &C::Dev) -> RuntimeResult<Vec<DynTensor<C::Dev>>> {
        VirtualMachine::new(&self.execute, device).run_entry(entry, inputs)
    }
}
