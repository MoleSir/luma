pub mod c;
pub mod rust;
use crate::{
    ir::{
        DataType, FuncId,
        relax::{self, ValueId, ValueType},
        tir::Function,
    },
    module::{FuncBody, Module, ModuleError},
};
use luma_tensor::{DType, Device, DynTensor};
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
    fn compile(func: &Function, device: &Self::Dev, options: &Self::Options) -> Result<Self, Self::Error>;

    /// Run one call.
    ///
    /// Inputs follow the order of `ParamKind::Input` entries in `Function::params`;
    /// the returned outputs follow the order of `ParamKind::Output` entries.
    fn execute(&self, inputs: &[DynTensor<Self::Dev>]) -> Result<Vec<DynTensor<Self::Dev>>, Self::Error>;
}

pub struct ModuleExecutor<B: CompileBackend> {
    module: Module,
    kernels: HashMap<FuncId, B>,
}

enum RuntimeValue<D: Device> {
    Tensor(DynTensor<D>),
    Tuple(Vec<RuntimeValue<D>>),
}

impl<B: CompileBackend> ModuleExecutor<B> {
    pub fn compile(module: Module, device: &B::Dev, options: &B::Options) -> ModuleExecuteResult<Self> {
        module.validate()?;

        let mut kernels = HashMap::new();
        for module_func in module.functions() {
            if let FuncBody::Tir(func) = &module_func.body {
                let kernel = B::compile(func, device, options).map_err(|err| ModuleExecuteError::Backend(err.to_string()))?;
                kernels.insert(module_func.id, kernel);
            }
        }

        Ok(Self { module, kernels })
    }

    pub fn run(&self, inputs: &[DynTensor<B::Dev>]) -> ModuleExecuteResult<Vec<DynTensor<B::Dev>>> {
        let entry = self.module.entry().ok_or(ModuleExecuteError::NoEntry)?;
        self.run_entry(entry, inputs)
    }

    pub fn run_entry(&self, entry: FuncId, inputs: &[DynTensor<B::Dev>]) -> ModuleExecuteResult<Vec<DynTensor<B::Dev>>> {
        let module_func = self.module.get(entry).ok_or(ModuleExecuteError::UnknownFunction(entry))?;

        match &module_func.body {
            FuncBody::Tir(_) => {
                let kernel = self.kernels.get(&entry).ok_or(ModuleExecuteError::MissingKernel(entry))?;
                kernel.execute(inputs).map_err(|err| ModuleExecuteError::Backend(err.to_string()))
            }
            FuncBody::Relax(func) => {
                let value = self.eval_function(func, inputs)?;
                Ok(flatten(value))
            }
        }
    }

    fn eval_function(&self, func: &relax::Function, inputs: &[DynTensor<B::Dev>]) -> ModuleExecuteResult<RuntimeValue<B::Dev>> {
        if inputs.len() != func.params.len() {
            return Err(ModuleExecuteError::InputCount { expected: func.params.len(), got: inputs.len() });
        }

        let mut env = HashMap::with_capacity(func.params.len() + func.bindings.len());
        // 遍历 func 的输入 parm 信息 + 真实的输入 arg
        for (index, (param, input)) in func.params.iter().zip(inputs).enumerate() {
            match &param.ty {
                // 当前仅支持 Tensor 输入参数，检查输入 arg 的 shape 和 dtype
                ValueType::Tensor(expected) => {
                    if !dtype_matches(expected.dtype, input.dtype()) || input.dims() != expected.shape.as_slice() {
                        return Err(ModuleExecuteError::InputType {
                            index,
                            expected: param.ty.clone(),
                            got: format!("{:?} {:?}", input.dtype(), input.dims()),
                        });
                    }
                }
                other => {
                    return Err(ModuleExecuteError::Unsupported(format!("non-tensor Relax parameter `{}`: {other:?}", param.name)));
                }
            }
            // 通过检查的 arg，记录到 env 映射中
            env.insert(param.id, RuntimeValue::Tensor(input.clone()));
        }

        // 处理完参数，env 当时保存每个 arg 的 id 对应的值
        for binding in &func.bindings {
            // 遍历 func 中的每个指令：对其中的 expr 求值（需要用到 env，每次得到新 value 的值就记录），插入 env
            let value = self.eval_expr(&binding.expr, &env)?;
            env.insert(binding.dst.id, value);
        }

        // 对返回值求值
        self.eval_expr(&func.ret, &env)
    }

    fn eval_expr(&self, expr: &relax::Expr, env: &HashMap<ValueId, RuntimeValue<B::Dev>>) -> ModuleExecuteResult<RuntimeValue<B::Dev>> {
        match expr {
            // 对 value，直接到 env 去查询，如果图是合理的，是可以查询得到的！
            relax::Expr::Value(id) => env.get(id).cloned().ok_or(ModuleExecuteError::UnknownValue(*id)),
            // 如果是调用 tir 函数，查询得到编译好的 kernel 调用
            relax::Expr::CallTir { callee, args, out } => {
                let kernel = self.kernels.get(callee).ok_or(ModuleExecuteError::MissingKernel(*callee))?;

                // 遍历 tir 函数的执行输入 args，对 arg 求值（只能支持得到 tensor），收集到 inputs 中
                let mut inputs = Vec::with_capacity(args.len());
                for (index, arg) in args.iter().enumerate() {
                    match self.eval_expr(arg, env)? {
                        RuntimeValue::Tensor(tensor) => inputs.push(tensor),
                        RuntimeValue::Tuple(_) => return Err(ModuleExecuteError::ArgumentNotTensor(index)),
                    }
                }

                // 执行 kernel。并检查返回的值数量和函数要求是否一致
                let mut outputs = kernel.execute(&inputs).map_err(|err| ModuleExecuteError::Backend(err.to_string()))?;
                if outputs.len() != out.len() {
                    return Err(ModuleExecuteError::OutputCount { expected: out.len(), got: outputs.len() });
                }

                // 根据返回 Tensor 数量，封装到 RuntimeValue 中
                if outputs.len() == 1 {
                    Ok(RuntimeValue::Tensor(outputs.pop().expect("one output")))
                } else {
                    Ok(RuntimeValue::Tuple(outputs.into_iter().map(RuntimeValue::Tensor).collect()))
                }
            }
            // 目前不支持 relax 调用 relax
            relax::Expr::Call { .. } => Err(ModuleExecuteError::Unsupported("Relax Call is not supported yet".to_string())),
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
                    values.into_iter().nth(*index).ok_or(ModuleExecuteError::TupleIndexOutOfRange { index: *index, len })
                }
                RuntimeValue::Tensor(_) => Err(ModuleExecuteError::NotATuple),
            },
        }
    }
}

pub type ModuleExecuteResult<T> = std::result::Result<T, ModuleExecuteError>;

#[derive(Debug, thiserror::Error)]
pub enum ModuleExecuteError {
    #[error(transparent)]
    Module(#[from] ModuleError),

    #[error("backend error: {0}")]
    Backend(String),

    #[error("module has no entry function")]
    NoEntry,

    #[error("function {0} is not in the module")]
    UnknownFunction(FuncId),

    #[error("no compiled kernel for function {0}")]
    MissingKernel(FuncId),

    #[error("input count mismatch: expected {expected}, got {got}")]
    InputCount { expected: usize, got: usize },

    #[error("input {index} type mismatch: expected {expected:?}, got {got}")]
    InputType { index: usize, expected: crate::ir::relax::ValueType, got: String },

    #[error("value {0} is not defined")]
    UnknownValue(ValueId),

    #[error("call_tir argument {0} is not a tensor")]
    ArgumentNotTensor(usize),

    #[error("call_tir output count mismatch: expected {expected}, got {got}")]
    OutputCount { expected: usize, got: usize },

    #[error("value is not a tuple")]
    NotATuple,

    #[error("tuple index {index} out of range for tuple of length {len}")]
    TupleIndexOutOfRange { index: usize, len: usize },

    #[error("unsupported: {0}")]
    Unsupported(String),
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
