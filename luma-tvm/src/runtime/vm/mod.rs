use crate::{
    ir::{DataType, FuncId, relax, tir},
    module::FuncBody,
    runtime::{CompileBackend, Executable, RuntimeError, RuntimeResult},
};
use luma_tensor::dtype::{BoolDType, FloatDType, IntDType};
use luma_tensor::{Bool, DType, Device, DynTensor, Float, Int, Shape, Tensor};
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
            FuncBody::Tir(func) => {
                // TIR parameters are the complete call ABI: the VM allocates
                // output buffers and passes inputs followed by outputs.
                self.execute_tir_entry(entry, func, inputs)
            }
            FuncBody::Relax(func) => {
                // 执行 relax，进入虚拟机
                let value = self.call_function(func, inputs)?;
                Ok(flatten(value))
            }
        }
    }

    fn execute_tir_entry(
        &self,
        entry: FuncId,
        func: &tir::Function,
        inputs: &[DynTensor<B::Dev>],
    ) -> RuntimeResult<Vec<DynTensor<B::Dev>>> {
        let expected_inputs = func.params.iter().filter(|param| param.is_input()).count();
        if inputs.len() != expected_inputs {
            return Err(RuntimeError::InputCount { expected: expected_inputs, got: inputs.len() });
        }

        let kernel = self.execute.kernels.get(&entry).ok_or(RuntimeError::MissingKernel(entry))?;
        let mut input_iter = inputs.iter();
        let mut outputs = Vec::new();
        let mut args = Vec::with_capacity(func.params.len());

        for param in &func.params {
            match &param.kind {
                tir::ParamKind::Input(_) => {
                    let input = input_iter.next().expect("input count checked");
                    args.push(input.clone());
                }
                tir::ParamKind::Output(buffer) => {
                    let output = allocate_tensor(buffer.ty.dtype, &buffer.ty.shape, &self.execute.device)?;
                    outputs.push(output.clone());
                    args.push(output);
                }
                tir::ParamKind::Scalar(var) => {
                    return Err(RuntimeError::Unsupported(format!(
                        "scalar TIR parameter `{}` is not supported by the tensor ABI",
                        var.name
                    )));
                }
            }
        }

        kernel.execute(&args).map_err(|err| RuntimeError::Backend(err.to_string()))?;
        Ok(outputs)
    }

    fn call_function(&self, func: &relax::Function, inputs: &[DynTensor<B::Dev>]) -> RuntimeResult<RuntimeValue<B::Dev>> {
        if inputs.len() != func.params.len() {
            return Err(RuntimeError::InputCount { expected: func.params.len(), got: inputs.len() });
        }

        let mut args = Vec::with_capacity(inputs.len());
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
            args.push(RuntimeValue::Tensor(input.clone()));
        }

        self.eval_function(func, &args)
    }

    /// Execute a Relax function with already-evaluated arguments.
    ///
    /// Each call gets its own environment: parameter values are bound to the
    /// argument values, then bindings execute in order. `Call` recursion goes
    /// through this method rather than sharing the caller's environment, so a
    /// callee cannot observe or overwrite caller-local SSA values.
    fn eval_function(&self, func: &relax::Function, args: &[RuntimeValue<B::Dev>]) -> RuntimeResult<RuntimeValue<B::Dev>> {
        if args.len() != func.params.len() {
            return Err(RuntimeError::InputCount { expected: func.params.len(), got: args.len() });
        }

        let mut env = HashMap::with_capacity(func.params.len() + func.bindings.len());
        for (param, value) in func.params.iter().zip(args) {
            env.insert(param.id, value.clone());
        }

        for binding in &func.bindings {
            // 每个 binding 形如 `xx = expr`；求值 expr 后把它绑定到 dst。
            let value = self.eval_expr(&binding.expr, &mut env)?;
            env.insert(binding.dst.id, value);
        }

        self.eval_expr(&func.ret, &mut env)
    }

    fn eval_expr(
        &self,
        expr: &relax::Expr,
        env: &mut HashMap<relax::ValueId, RuntimeValue<B::Dev>>,
    ) -> RuntimeResult<RuntimeValue<B::Dev>> {
        match expr {
            // 对 value，直接到 env 去查询，如果图是合理的，是可以查询得到的！
            relax::Expr::Value(id) => env.get(id).cloned().ok_or(RuntimeError::UnknownValue(*id)),
            // 如果是调用 tir 函数，查询得到编译好的 kernel 调用
            relax::Expr::CallTir { callee, args, out } => {
                let kernel = self.execute.kernels.get(callee).ok_or(RuntimeError::MissingKernel(*callee))?;

                // 遍历 tir 函数的执行输入 args，对 arg 求值（只能支持得到 tensor），收集到 inputs 中
                let mut call_args = Vec::with_capacity(args.len() + out.len());
                for (index, arg) in args.iter().enumerate() {
                    match self.eval_expr(arg, env)? {
                        RuntimeValue::Tensor(tensor) => call_args.push(tensor),
                        RuntimeValue::Tuple(_) => return Err(RuntimeError::ArgumentNotTensor(index)),
                    }
                }

                // Allocate the call_tir outputs on the VM side; the low-level
                // kernel receives the complete argument list and writes into
                // these buffers.
                let mut outputs = Vec::with_capacity(out.len());
                for output_ty in out {
                    let output = allocate_tensor(output_ty.dtype, &output_ty.shape, &self.execute.device)?;
                    outputs.push(output.clone());
                    call_args.push(output);
                }

                kernel.execute(&call_args).map_err(|err| RuntimeError::Backend(err.to_string()))?;

                // 根据输出 Tensor 数量，封装到 RuntimeValue 中
                if outputs.len() == 1 {
                    Ok(RuntimeValue::Tensor(outputs.pop().expect("one output")))
                } else {
                    Ok(RuntimeValue::Tuple(outputs.into_iter().map(RuntimeValue::Tensor).collect()))
                }
            }
            relax::Expr::Call { callee, args } => {
                let func = self.execute.module.get(*callee).ok_or(RuntimeError::UnknownFunction(*callee))?;
                let func_body = match &func.body {
                    FuncBody::Relax(func) => func,
                    FuncBody::Tir(_) => {
                        return Err(RuntimeError::Unsupported(format!("relax call to TIR function `{}`", func.name)));
                    }
                };

                let mut arg_vals = Vec::with_capacity(args.len());
                for arg in args {
                    arg_vals.push(self.eval_expr(arg, env)?);
                }
                self.eval_function(func_body, &arg_vals)
            }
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

fn allocate_tensor<D: Device>(dtype: DataType, shape: &[usize], device: &D) -> RuntimeResult<DynTensor<D>> {
    let shape = Shape::new(shape.to_vec());
    Ok(match dtype {
        DataType::Float32 => DynTensor::Float(Tensor::<D, Float>::zeros(shape, (device, FloatDType::F32))?),
        DataType::Int32 => DynTensor::Int(Tensor::<D, Int>::zeros(shape, (device, IntDType::I32))?),
        DataType::Bool => DynTensor::Bool(Tensor::<D, Bool>::falses(shape, (device, BoolDType::Bool))?),
        other => return Err(RuntimeError::Unsupported(format!("cannot allocate output tensor of dtype {other}"))),
    })
}

fn dtype_matches(expected: DataType, got: DType) -> bool {
    matches!((expected, got), (DataType::Float32, DType::F32) | (DataType::Int32, DType::I32) | (DataType::Bool, DType::Bool))
}
