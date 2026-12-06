mod compile;
mod error;
mod vm;
pub use compile::*;
pub use error::*;
use luma_tensor::DynTensor;
pub use vm::*;

use crate::{FuncId, Module};

pub struct ModuleRuntime<B: CompileBackend> {
    execute: Executable<B>,
}

impl<B: CompileBackend> ModuleRuntime<B> {
    pub fn compile(module: Module, device: &B::Dev, options: &B::Options) -> RuntimeResult<Self> {
        let execute = Executable::compile(module, device, options)?;
        Ok(Self { execute })
    }

    pub fn run(&self, inputs: &[DynTensor<B::Dev>]) -> RuntimeResult<Vec<DynTensor<B::Dev>>> {
        VirtualMachine::new(&self.execute).run(inputs)
    }

    pub fn run_entry(&self, entry: FuncId, inputs: &[DynTensor<B::Dev>]) -> RuntimeResult<Vec<DynTensor<B::Dev>>> {
        VirtualMachine::new(&self.execute).run_entry(entry, inputs)
    }
}
