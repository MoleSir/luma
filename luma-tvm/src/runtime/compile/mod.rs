pub mod c;
pub mod rust;
use crate::{
    ir::{
        TensorType, VarType,
        relax::{self, ValueId},
        tir,
    },
    module::{FuncBody, Module},
    runtime::{BytecodeFunction, FunctionIndex, Instruction, KernelIndex, Register, RuntimeError, RuntimeResult},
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

/// A compiled module: Relax bytecode plus compiled TIR kernels.
///
/// The executable is self-contained; it does not borrow the source [`Module`].
pub struct VMExecutable<B: CompiledKernel> {
    pub(crate) functions: Vec<BytecodeFunction>,
    pub(crate) kernels: Vec<B>,
    pub(crate) kernel_names: Vec<String>,
    pub(crate) entries: HashMap<String, Entry>,
    pub(crate) entry: String,
}

pub(crate) enum Entry {
    Tir(TirEntry),
    Relax(FunctionIndex),
}

pub(crate) struct TirEntry {
    pub(crate) kernel: KernelIndex,
    pub(crate) params: Vec<TirParam>,
}

pub(crate) enum TirParam {
    Input(TensorType),
    Output(TensorType),
    Scalar { name: String, vtype: VarType },
}

impl<B: CompiledKernel> VMExecutable<B> {
    /// Validate `module`, compile its TIR functions, and lower its Relax
    /// functions to bytecode.
    pub fn compile(module: &Module, options: &B::Options) -> RuntimeResult<Self> {
        module.validate()?;

        // 编译所有 TIR 函数，并记录每个 kernel 名字到索引的映射。
        let mut kernels = Vec::new();
        let mut kernel_names = Vec::new();
        let mut kernel_indices = HashMap::new();
        let mut tir_entries = HashMap::new();
        for module_func in module.functions() {
            if let FuncBody::Tir(func) = &module_func.body {
                let kernel = B::compile(func, options).map_err(|err| RuntimeError::Backend(err.to_string()))?;
                let index = kernels.len();
                kernel_indices.insert(module_func.name.clone(), index);
                kernel_names.push(module_func.name.clone());
                kernels.push(kernel);
                tir_entries.insert(
                    module_func.name.clone(), 
                    TirEntry { kernel: index, params: func.params.iter().map(tir_param).collect() }
                );
            }
        }

        // 先分配 Relax 函数的索引，再编译函数体；这样 Call 可以引用任意函数。
        let mut function_indices = HashMap::new();
        for module_func in module.functions() {
            if matches!(module_func.body, FuncBody::Relax(_)) {
                let index = function_indices.len();
                function_indices.insert(module_func.name.clone(), index);
            }
        }

        // 再遍历 relax 函数，依次进行编译
        let mut functions = Vec::with_capacity(function_indices.len());
        for module_func in module.functions() {
            if let FuncBody::Relax(func) = &module_func.body {
                // 需要：待编译的函数，所有 tir kernel 的 name -> index / relax 的 name -> index
                // 插入顺序和 function_indices 一致
                functions.push(FunctionCompiler::new(func, &kernel_indices, &function_indices).compile()?);
            }
        }

        // 每个模块函数都保留一个入口，run_entry 仍然可以按名字调用 TIR 或 Relax。
        let mut entries = HashMap::new();
        for module_func in module.functions() {
            let entry = match &module_func.body {
                FuncBody::Tir(_) => Entry::Tir(tir_entries.remove(&module_func.name).expect("TIR entry was built above")),
                FuncBody::Relax(_) => Entry::Relax(function_indices[&module_func.name]),
            };
            entries.insert(module_func.name.clone(), entry);
        }

        let entry = module.entry().ok_or(RuntimeError::NoEntry)?.to_string();
        Ok(Self { functions, kernels, kernel_names, entries, entry })
    }

    pub fn entry(&self) -> &str {
        &self.entry
    }

    pub fn function_names(&self) -> impl Iterator<Item = &str> {
        self.functions.iter().map(|func| func.name.as_str())
    }

    pub fn kernel_names(&self) -> impl Iterator<Item = &str> {
        self.kernel_names.iter().map(String::as_str)
    }
}

fn tir_param(param: &tir::Param) -> TirParam {
    match &param.kind {
        tir::ParamKind::Input(buffer) => TirParam::Input(buffer.ty.clone()),
        tir::ParamKind::Output(buffer) => TirParam::Output(buffer.ty.clone()),
        tir::ParamKind::Scalar(var) => TirParam::Scalar { name: var.name.clone(), vtype: var.vtype },
    }
}

struct FunctionCompiler<'a> {
    func: &'a relax::Function,
    kernel_indices: &'a HashMap<String, KernelIndex>,
    function_indices: &'a HashMap<String, FunctionIndex>,
    registers: HashMap<ValueId, Register>,
    next_register: usize,
    instructions: Vec<Instruction>,
}

impl<'a> FunctionCompiler<'a> {
    fn new(
        func: &'a relax::Function,
        kernel_indices: &'a HashMap<String, KernelIndex>,
        function_indices: &'a HashMap<String, FunctionIndex>,
    ) -> Self {
        Self { func, kernel_indices, function_indices, registers: HashMap::new(), next_register: 0, instructions: Vec::new() }
    }

    fn compile(mut self) -> RuntimeResult<BytecodeFunction> {
        for param in &self.func.params {
            let register = self.alloc_register();
            self.registers.insert(param.id, register);
        }

        for binding in &self.func.bindings {
            let src = self.lower_expr(&binding.expr)?;
            self.registers.insert(binding.dst.id, src);
        }

        let ret = self.lower_expr(&self.func.ret)?;
        self.instructions.push(Instruction::Ret(ret));

        Ok(BytecodeFunction {
            name: self.func.name.clone(),
            params: self.func.params.iter().map(|param| param.ty.clone()).collect(),
            register_count: self.next_register,
            instructions: self.instructions,
        })
    }

    fn alloc_register(&mut self) -> Register {
        let register = self.next_register;
        self.next_register += 1;
        register
    }

    fn lower_expr(&mut self, expr: &relax::Expr) -> RuntimeResult<Register> {
        match expr {
            relax::Expr::Value(id) => self.registers.get(id).copied().ok_or(RuntimeError::UnknownValue(*id)),
            relax::Expr::CallTir { callee, args, out } => {
                let kernel = *self.kernel_indices.get(callee).ok_or_else(|| RuntimeError::UnknownFunction(callee.clone()))?;
                let args = args.iter().map(|arg| self.lower_expr(arg)).collect::<RuntimeResult<Vec<_>>>()?;
                let dst = self.alloc_register();
                self.instructions.push(Instruction::CallTir { kernel, args, dst, out: out.clone() });
                Ok(dst)
            }
            relax::Expr::Call { callee, args } => {
                let function = *self.function_indices.get(callee).ok_or_else(|| RuntimeError::UnknownFunction(callee.clone()))?;
                let args = args.iter().map(|arg| self.lower_expr(arg)).collect::<RuntimeResult<Vec<_>>>()?;
                let dst = self.alloc_register();
                self.instructions.push(Instruction::Call { function, args, dst });
                Ok(dst)
            }
            relax::Expr::Tuple(values) => {
                let fields = values.iter().map(|value| self.lower_expr(value)).collect::<RuntimeResult<Vec<_>>>()?;
                let dst = self.alloc_register();
                self.instructions.push(Instruction::Tuple { dst, fields });
                Ok(dst)
            }
            relax::Expr::TupleGetItem { tuple, index } => {
                let tuple = self.lower_expr(tuple)?;
                let dst = self.alloc_register();
                self.instructions.push(Instruction::TupleGetItem { dst, tuple, index: *index });
                Ok(dst)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::DType;

    fn tensor_ty() -> TensorType {
        TensorType::new([4], DType::F32)
    }

    fn compile(
        func: &relax::Function,
        kernel_indices: &HashMap<String, KernelIndex>,
        function_indices: &HashMap<String, FunctionIndex>,
    ) -> BytecodeFunction {
        FunctionCompiler::new(func, kernel_indices, function_indices).compile().unwrap()
    }

    #[test]
    fn compiles_call_tir_with_indexed_kernel() {
        let ty = tensor_ty();
        let mut builder = relax::FunctionBuilder::new("main", relax::ValueType::Tensor(ty.clone()));
        let x = builder.param_tensor("x", [4], DType::F32);
        let y = builder.param_tensor("y", [4], DType::F32);
        let z = builder.call_tir("z", "add", [x, y], vec![ty.clone()]).unwrap();
        builder.ret(z);
        let func = builder.build().unwrap();

        let kernels = HashMap::from([("add".to_string(), 0)]);
        let bytecode = compile(&func, &kernels, &HashMap::new());

        assert_eq!(bytecode.register_count, 3);
        assert!(matches!(
            &bytecode.instructions[..],
            [
                Instruction::CallTir { kernel: 0, args, dst: 2, out },
                Instruction::Ret(2),
            ] if args == &[0, 1] && out == &[ty]
        ));
    }

    #[test]
    fn aliases_ssa_values_without_extra_instructions() {
        let ty = tensor_ty();
        let mut builder = relax::FunctionBuilder::new("main", relax::ValueType::Tensor(ty.clone()));
        let x = builder.param_tensor("x", [4], DType::F32);
        let alias = builder.bind("alias", relax::ValueType::Tensor(ty.clone()), relax::Expr::Value(x.id));
        builder.ret(alias);
        let func = builder.build().unwrap();

        let bytecode = compile(&func, &HashMap::new(), &HashMap::new());

        assert_eq!(bytecode.register_count, 1);
        assert!(matches!(&bytecode.instructions[..], [Instruction::Ret(0)]));
    }

    #[test]
    fn compiles_relax_call_with_function_index() {
        let ty = tensor_ty();
        let mut builder = relax::FunctionBuilder::new("main", relax::ValueType::Tensor(ty.clone()));
        let x = builder.param_tensor("x", [4], DType::F32);
        let y = builder.call("y", "helper", [x], relax::ValueType::Tensor(ty.clone()));
        builder.ret(y);
        let func = builder.build().unwrap();

        let functions = HashMap::from([("helper".to_string(), 3)]);
        let bytecode = compile(&func, &HashMap::new(), &functions);

        assert_eq!(bytecode.register_count, 2);
        assert!(matches!(
            &bytecode.instructions[..],
            [Instruction::Call { function: 3, args, dst: 1 }, Instruction::Ret(1)] if args == &[0]
        ));
    }

    #[test]
    fn compiles_tuple_and_tuple_get_item() {
        let ty = tensor_ty();
        let mut builder = relax::FunctionBuilder::new("main", relax::ValueType::Tensor(ty.clone()));
        let x = builder.param_tensor("x", [4], DType::F32);
        let y = builder.param_tensor("y", [4], DType::F32);
        let tuple = builder.tuple("tuple", [x, y]);
        let item = builder.tuple_get_item("item", &tuple, 1).unwrap();
        builder.ret(item);
        let func = builder.build().unwrap();

        let bytecode = compile(&func, &HashMap::new(), &HashMap::new());

        assert_eq!(bytecode.register_count, 4);
        assert!(matches!(
            &bytecode.instructions[..],
            [
                Instruction::Tuple { dst: 2, fields },
                Instruction::TupleGetItem { dst: 3, tuple: 2, index: 1 },
                Instruction::Ret(3),
            ] if fields == &[0, 1]
        ));
    }

    #[test]
    fn compiles_multi_output_call_tir() {
        let ty = tensor_ty();
        let mut builder = relax::FunctionBuilder::new(
            "main",
            relax::ValueType::Tuple(vec![relax::ValueType::Tensor(ty.clone()), relax::ValueType::Tensor(ty.clone())]),
        );
        let x = builder.param_tensor("x", [4], DType::F32);
        let pair = builder.call_tir("pair", "two", [x], vec![ty.clone(), ty.clone()]).unwrap();
        builder.ret(pair);
        let func = builder.build().unwrap();

        let kernels = HashMap::from([("two".to_string(), 0)]);
        let bytecode = compile(&func, &kernels, &HashMap::new());

        assert_eq!(bytecode.register_count, 2);
        assert!(matches!(
            &bytecode.instructions[..],
            [
                Instruction::CallTir { kernel: 0, args, dst: 1, out },
                Instruction::Ret(1),
            ] if args == &[0] && out == &[ty.clone(), ty]
        ));
    }

    #[test]
    fn rejects_unknown_callee() {
        let ty = tensor_ty();
        let mut builder = relax::FunctionBuilder::new("main", relax::ValueType::Tensor(ty.clone()));
        let x = builder.param_tensor("x", [4], DType::F32);
        let z = builder.call_tir("z", "missing", [x], vec![ty]).unwrap();
        builder.ret(z);
        let func = builder.build().unwrap();

        let error = FunctionCompiler::new(&func, &HashMap::new(), &HashMap::new()).compile().unwrap_err();
        assert!(matches!(error, RuntimeError::UnknownFunction(name) if name == "missing"));
    }
}
