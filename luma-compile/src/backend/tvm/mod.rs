mod error;
mod lower;
#[cfg(test)]
mod tests;
pub use error::*;

use crate::{Graph, backend::GraphBackend};
use luma_tensor::DynTensor;
use luma_tvm::runtime::{CompiledKernel, ModuleRuntime};

pub struct TvmGraphBackend<B: CompiledKernel> {
    module_runtime: ModuleRuntime<B>,
    constants: Vec<DynTensor<B::Dev>>,
    input_count: usize,
}

impl<B: CompiledKernel> GraphBackend for TvmGraphBackend<B> {
    type Dev = B::Dev;
    type Err = TvmCompileError;

    fn compile(graph: &Graph, device: &Self::Dev) -> Result<Self, Self::Err> {
        // 将计算图 lower 到 tvm::Module，得到 module 表示计算过程，constant_specs 表示其中的常量
        let (module, constant_specs) = lower::graph_to_module(graph)?;

        // 将常量 data 生成 Tensor 数据保存
        let mut constants = Vec::with_capacity(constant_specs.len());
        for spec in constant_specs {
            let tensor = DynTensor::<B::Dev>::from_bytes(&spec.data.0, spec.dtype, spec.shape, device)?;
            constants.push(tensor);
        }

        // 将 module 编译为可执行代码
        let module_runtime = ModuleRuntime::compile(&module, &Default::default())?;
        Ok(Self { module_runtime, constants, input_count: graph.inputs.len() })
    }

    fn run(&mut self, inputs: &[DynTensor<Self::Dev>], device: &Self::Dev) -> Result<Vec<DynTensor<Self::Dev>>, Self::Err> {
        if inputs.len() != self.input_count {
            return Err(TvmCompileError::InputCount { expected: self.input_count, got: inputs.len() });
        }

        // module 的输入：图的输入参数 + 常量
        let mut full_args = Vec::with_capacity(inputs.len() + self.constants.len());
        full_args.extend(inputs.iter().cloned());
        full_args.extend(self.constants.iter().cloned());
        Ok(self.module_runtime.run(&full_args, device)?)
    }
}
