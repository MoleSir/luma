
use crate::{ir::{DataType, FuncId, relax}, module::{FuncBody}, runtime::{Executable, CompileBackend, RuntimeError, RuntimeResult},};
use luma_tensor::{DType, Device, DynTensor};
use std::collections::HashMap;
pub struct VirtualMachine<'a, B: CompileBackend> {
    pub execute: &'a Executable<B>,
}
enum RuntimeValue<D: Device> {
    Tensor(DynTensor<D>),
    Tuple(Vec<RuntimeValue<D>>),
}

impl<'a, B: CompileBackend> VirtualMachine<'a, B> {
    pub fn new(execute: &'a Executable<B>) -> Self {
        Self { execute }
    }

    pub fn run(&self, inputs: &[DynTensor<B::Dev>]) -> RuntimeResult<Vec<DynTensor<B::Dev>>> {
        let entry = self.execute.module.entry().ok_or(RuntimeError::NoEntry)?;
        self.run_entry(entry, inputs)
    }

    pub fn run_entry(&self, entry: FuncId, inputs: &[DynTensor<B::Dev>]) -> RuntimeResult<Vec<DynTensor<B::Dev>>> {
        let module_func = self.execute.module.get(entry).ok_or(RuntimeError::UnknownFunction(entry))?;

        match &module_func.body {
            FuncBody::Tir(_) => {
                // 执行 tir，直接用编译产物执行
                let kernel = self.execute.kernels.get(&entry).ok_or(RuntimeError::MissingKernel(entry))?;
                kernel.execute(inputs).map_err(|err| RuntimeError::Backend(err.to_string()))
            }
            FuncBody::Relax(func) => {
                // 执行 relax，进入虚拟机
                let value = self.eval_function(func, inputs)?;
                Ok(flatten(value))
            }
        }
    }

    fn eval_function(&self, func: &relax::Function, inputs: &[DynTensor<B::Dev>]) -> RuntimeResult<RuntimeValue<B::Dev>> {
        if inputs.len() != func.params.len() {
            return Err(RuntimeError::InputCount { expected: func.params.len(), got: inputs.len() });
        }

        let mut env = HashMap::with_capacity(func.params.len() + func.bindings.len());
        // 遍历 func 的输入 parm 信息 + 真实的输入 arg
        for (index, (param, input)) in func.params.iter().zip(inputs).enumerate() {
            match &param.ty {
                // 当前仅支持 Tensor 输入参数，检查输入 arg 的 shape 和 dtype
                relax::ValueType::Tensor(expected) => {
                    if !dtype_matches(expected.dtype, input.dtype()) || input.dims() != expected.shape.as_slice() {
                        return Err(RuntimeError::InputType {
                            index,
                            expected: param.ty.clone(),
                            got: format!("{:?} {:?}", input.dtype(), input.dims()),
                        });
                    }
                }
                other => {
                    return Err(RuntimeError::Unsupported(format!("non-tensor Relax parameter `{}`: {other:?}", param.name)));
                }
            }
            // 通过检查的 arg，记录到 env 映射中
            // relax 的只是描述计算，所有其中的每个 value 没有真实数据，利用 env 记录这些 value id 的真实数据
            env.insert(param.id, RuntimeValue::Tensor(input.clone()));
        }

        // 处理完参数，env 当时保存每个 arg 的 id 对应的值
        for binding in &func.bindings {
            // 遍历 func 中的每个指令：对其中的 expr 求值
            // 语义上，每个 binding 是一个 xx = xx; 为一个 value 赋值，可能用到其他 value 作为计算参数
            let value = self.eval_expr(&binding.expr, &env)?;
            // eval_expr 返回的就是这个 xx = xx; 的 expr 部分求值，保存其中 val 对应的 runtime 值
            env.insert(binding.dst.id, value);
        }

        // 对返回值求值
        self.eval_expr(&func.ret, &env)
    }

    fn eval_expr(&self, expr: &relax::Expr, env: &HashMap<relax::ValueId, RuntimeValue<B::Dev>>) -> RuntimeResult<RuntimeValue<B::Dev>> {
        match expr {
            // 对 value，直接到 env 去查询，如果图是合理的，是可以查询得到的！
            relax::Expr::Value(id) => env.get(id).cloned().ok_or(RuntimeError::UnknownValue(*id)),
            // 如果是调用 tir 函数，查询得到编译好的 kernel 调用
            relax::Expr::CallTir { callee, args, out } => {
                let kernel = self.execute.kernels.get(callee).ok_or(RuntimeError::MissingKernel(*callee))?;

                // 遍历 tir 函数的执行输入 args，对 arg 求值（只能支持得到 tensor），收集到 inputs 中
                let mut inputs = Vec::with_capacity(args.len());
                for (index, arg) in args.iter().enumerate() {
                    match self.eval_expr(arg, env)? {
                        RuntimeValue::Tensor(tensor) => inputs.push(tensor),
                        RuntimeValue::Tuple(_) => return Err(RuntimeError::ArgumentNotTensor(index)),
                    }
                }

                // 执行 kernel。并检查返回的值数量和函数要求是否一致
                let mut outputs = kernel.execute(&inputs).map_err(|err| RuntimeError::Backend(err.to_string()))?;
                if outputs.len() != out.len() {
                    return Err(RuntimeError::OutputCount { expected: out.len(), got: outputs.len() });
                }

                // 根据返回 Tensor 数量，封装到 RuntimeValue 中
                if outputs.len() == 1 {
                    Ok(RuntimeValue::Tensor(outputs.pop().expect("one output")))
                } else {
                    Ok(RuntimeValue::Tuple(outputs.into_iter().map(RuntimeValue::Tensor).collect()))
                }
            }
            // 目前不支持 relax 调用 relax
            relax::Expr::Call { .. } => Err(RuntimeError::Unsupported("Relax Call is not supported yet".to_string())),
            relax::Expr::Tuple(values) => {
                let mut tuple = Vec::with_capacity(values.len());
                for value in values {
                    tuple.push(self.eval_expr(value, env)?);
                }
                Ok(RuntimeValue::Tuple(tuple))
            }
            relax::Expr::TupleGetItem { tuple, index } => match self.eval_expr(tuple, env)? {
                RuntimeValue::Tuple(values) => {
                    let len = values.len();
                    values.into_iter().nth(*index).ok_or(RuntimeError::TupleIndexOutOfRange { index: *index, len })
                }
                RuntimeValue::Tensor(_) => Err(RuntimeError::NotATuple),
            },
        }
    }
}

impl<D: Device> Clone for RuntimeValue<D> {
    fn clone(&self) -> Self {
        match self {
            RuntimeValue::Tensor(tensor) => RuntimeValue::Tensor(tensor.clone()),
            RuntimeValue::Tuple(values) => RuntimeValue::Tuple(values.clone()),
        }
    }
}

fn flatten<D: Device>(value: RuntimeValue<D>) -> Vec<DynTensor<D>> {
    match value {
        RuntimeValue::Tensor(tensor) => vec![tensor],
        RuntimeValue::Tuple(values) => values.into_iter().flat_map(flatten).collect(),
    }
}

fn dtype_matches(expected: DataType, got: DType) -> bool {
    matches!((expected, got), (DataType::Float32, DType::F32) | (DataType::Int32, DType::I32) | (DataType::Bool, DType::Bool))
}
