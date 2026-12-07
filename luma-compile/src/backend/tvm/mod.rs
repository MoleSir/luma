mod error;
mod node;
#[cfg(test)]
mod tests;
pub(crate) mod utils;
pub use error::*;

use crate::{ConstData, Graph, ValueId, backend::GraphBackend};
use luma_tensor::{DType, DynTensor, Shape};
use luma_tvm::ir::relax;
use luma_tvm::runtime::{CompiledKernel, ModuleRuntime};
use std::collections::HashMap;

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
        let (module, constant_specs) = graph_to_module(graph)?;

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

struct ConstSpec {
    dtype: DType,
    shape: Shape,
    data: ConstData,
}

fn graph_to_module(graph: &Graph) -> TvmCompileResult<(luma_tvm::Module, Vec<ConstSpec>)> {
    // 收集计算图中的常量
    // 过滤计算图中的 Value，取出其中有数据（模型参数）的 value id
    let mut constant_ids: Vec<ValueId> = graph.values.iter().filter(|value| value.data.is_some()).map(|value| value.id).collect();
    // 按照 id 顺序排列
    constant_ids.sort_unstable();

    // 收集常量
    let mut constant_specs = Vec::with_capacity(constant_ids.len());
    for &id in &constant_ids {
        let value = graph.value(id);
        constant_specs.push(ConstSpec {
            dtype: value.dtype,
            shape: value.shape.clone(),
            data: value.data.as_ref().expect("filtered constant").clone(),
        });
    }

    // 新建 Module 对象、顶层 relax Function
    let mut module = luma_tvm::Module::new();
    let mut main = relax::FunctionBuilder::new("main", utils::output_type(graph)?);
    // 图使用 ValueId 记录计算的传播，上一个 Node 会计算出下一个 Node 要使用的 Value
    // 记录 ValueId 到 relax::Value 的映射。
    let mut env: HashMap<ValueId, relax::Value> = HashMap::new();

    // 收集计算图的输入参数
    for (i, &id) in graph.inputs.iter().enumerate() {
        // 计算图的输入，作为顶层函数的输入，插入到 relax 函数
        let value = graph.value(id);
        let ty = utils::tensor_type(value)?;
        let v = main.param_tensor(format!("input{i}"), ty.shape, ty.dtype);
        // 记录输入参数的 id 是什么 relax::Value
        env.insert(id, v);
    }
    // 收集计算图的常量
    for &id in &constant_ids {
        let value = graph.value(id);
        let ty = utils::tensor_type(value)?;
        let v = main.param_tensor(format!("const{id}"), ty.shape, ty.dtype);
        env.insert(id, v);
    }

    // 遍历计算图的结点，每个结点是一个 tir::Function
    for (i, node) in graph.nodes.iter().enumerate() {
        // Node -> tir::Function 插入到 module
        let name = format!("node{i}");
        let func = node::lower_node(graph, i, &name, node)?;
        module.add_tir(func)?;

        // func 只是函数，需要收集 node 输入 value -> 到 relax::Value
        let args = node
            .inputs
            .iter()
            // 根据拓扑排序，一定是可以 get 的
            .map(|id| env.get(id).cloned().ok_or(TvmCompileError::MissingValue(*id)))
            .collect::<TvmCompileResult<Vec<_>>>()?;
        // 当前只能支持一个输出
        let out_id = *node.outputs.first().ok_or(TvmCompileError::NoOutputs)?;
        // 推理输出 shape
        let out_ty = utils::tensor_type(graph.value(out_id))?;
        // 插入 call_tir 表达式，指定被调函数名 + 输入参数 values + 输出目标的 value
        let result = main.call_tir(format!("v{out_id}"), name, args, vec![out_ty])?;
        env.insert(out_id, result);
    }

    main.ret(utils::build_ret(&graph.outputs, &env)?);
    module.add_relax(main.build()?)?;
    module.set_entry("main")?;
    module.validate()?;

    Ok((module, constant_specs))
}
