use std::collections::HashSet;
use std::ffi::c_void;

use super::driver::{CModule, CompileOptions};
use super::error::{CCompileError, CCompileResult};
use crate::ir::tir::{Buffer, Function, Param, ParamKind};

/// The validated parameter list of a `Function`.
#[derive(Clone, Debug)]
pub(crate) struct KernelPlan {
    params: Vec<Param>,
}

impl KernelPlan {
    pub(crate) fn new(func: &Function) -> CCompileResult<Self> {
        let mut seen = HashSet::new();
        for param in &func.params {
            if let ParamKind::Input(buffer) | ParamKind::Output(buffer) = &param.kind
                && !seen.insert(buffer.id)
            {
                return Err(CCompileError::DuplicateParam(buffer.id));
            }
        }

        Ok(Self { params: func.params.clone() })
    }

    pub(crate) fn params(&self) -> &[Param] {
        &self.params
    }

    #[allow(dead_code)]
    pub(crate) fn input_count(&self) -> usize {
        self.params.iter().filter(|param| param.is_input()).count()
    }

    #[allow(dead_code)]
    pub(crate) fn output_count(&self) -> usize {
        self.params.iter().filter(|param| param.is_output()).count()
    }

    #[allow(dead_code)]
    pub(crate) fn inputs(&self) -> impl Iterator<Item = &Param> {
        self.params.iter().filter(|param| param.is_input())
    }

    #[allow(dead_code)]
    pub(crate) fn outputs(&self) -> impl Iterator<Item = &Param> {
        self.params.iter().filter(|param| param.is_output())
    }
}

pub(crate) fn buffer_numel(buffer: &Buffer) -> CCompileResult<usize> {
    buffer.ty.numel().ok_or_else(|| CCompileError::MalformedIr(format!("buffer `{}` shape overflows usize", buffer.name)))
}

/// A compiled C kernel plus its parameter metadata.
pub struct CompiledKernel {
    module: CModule,
    plan: KernelPlan,
}

impl CompiledKernel {
    pub fn compile(func: &Function) -> CCompileResult<Self> {
        Self::compile_with(func, &CompileOptions::default())
    }

    pub fn compile_with(func: &Function, options: &CompileOptions) -> CCompileResult<Self> {
        let plan = KernelPlan::new(func)?;
        let module = CModule::compile(func, options)?;
        Ok(Self { module, plan })
    }

    pub fn params(&self) -> &[Param] {
        self.plan.params()
    }

    pub fn function_name(&self) -> &str {
        self.module.function_name()
    }

    /// Invoke the raw kernel. `args[i]` corresponds to `Function::params[i]`.
    ///
    /// Buffer parameters must point to contiguous elements of the matching
    /// dtype/shape; output buffer pointers must be writable. Scalar parameters
    /// point to a value of the parameter dtype; for a `Handle` scalar the
    /// pointer itself is the value (matching the generated C).
    ///
    /// # Safety
    /// The caller is responsible for pointer validity, dtype/shape correctness,
    /// and keeping the pointed-to storage alive for the duration of the call.
    /// Non-empty buffer pointers must not alias each other.
    pub unsafe fn invoke_raw(&self, args: &mut [*mut c_void]) -> CCompileResult<()> {
        let expected = self.plan.params().len();
        if args.len() != expected {
            return Err(CCompileError::ArgCount { expected, got: args.len() });
        }

        let mut non_empty = Vec::new();
        for (index, param) in self.plan.params().iter().enumerate() {
            if let ParamKind::Input(buffer) | ParamKind::Output(buffer) = &param.kind {
                let numel = buffer_numel(buffer)?;
                if numel == 0 {
                    continue;
                }
                if args[index].is_null() {
                    return Err(CCompileError::NullArgument { index, name: param.name.clone(), numel });
                }
                non_empty.push((index, args[index]));
            }
        }
        for i in 0..non_empty.len() {
            for j in (i + 1)..non_empty.len() {
                if non_empty[i].1 == non_empty[j].1 {
                    return Err(CCompileError::AliasedArguments { first: non_empty[i].0, second: non_empty[j].0 });
                }
            }
        }

        unsafe { self.module.invoke(args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::tir::stmt::seq;
    use crate::ir::tir::{DataType, FunctionBuilder, grid};

    fn elementwise() -> Function {
        let mut builder = FunctionBuilder::new("main");
        let a = builder.param("A", [4], DataType::Float32);
        let b = builder.param("B", [4], DataType::Float32);
        let c = builder.output_param("C", [4], DataType::Float32);
        let body = grid([("i", 4)], |[i]| c.store([i], a.load([i]) + b.load([i])));
        builder.finish(body)
    }

    #[test]
    fn classifies_inputs_and_output() {
        let plan = KernelPlan::new(&elementwise()).unwrap();
        assert_eq!(plan.input_count(), 2);
        assert_eq!(plan.output_count(), 1);
        assert!(matches!(plan.params()[0].kind, ParamKind::Input(_)));
        assert!(matches!(plan.params()[1].kind, ParamKind::Input(_)));
        assert!(matches!(plan.params()[2].kind, ParamKind::Output(_)));
    }

    #[test]
    fn classifies_multiple_outputs_in_param_order() {
        let mut builder = FunctionBuilder::new("main");
        let a = builder.param("A", [4], DataType::Float32);
        let c = builder.output_param("C", [4], DataType::Float32);
        let d = builder.output_param("D", [4], DataType::Float32);
        let body = grid([("i", 4)], |[i]| seq([c.store([i], a.load([i]) + 1.0f32), d.store([i], a.load([i]) - 1.0f32)]));
        let plan = KernelPlan::new(&builder.finish(body)).unwrap();
        assert_eq!(plan.output_count(), 2);
        let outputs: Vec<_> = plan.outputs().map(|param| param.index).collect();
        assert_eq!(outputs, vec![1, 2]);
    }

    #[test]
    fn classifies_scalar() {
        let mut builder = FunctionBuilder::new("main");
        let a = builder.output_param("A", [4], DataType::Float32);
        let n = builder.scalar_param("n", DataType::Int32);
        let body = grid([("i", 4)], |[i]| a.store([i], n.expr()));
        let plan = KernelPlan::new(&builder.finish(body)).unwrap();
        assert!(matches!(plan.params()[0].kind, ParamKind::Output(_)));
        assert!(matches!(&plan.params()[1].kind, ParamKind::Scalar(var) if var.dtype == DataType::Int32));
        assert_eq!(plan.output_count(), 1);
    }

    #[test]
    fn rejects_duplicate_buffer_params() {
        let mut builder = FunctionBuilder::new("main");
        let a = builder.output_param("A", [4], DataType::Float32);
        let mut func = builder.finish(grid([("i", 4)], |[i]| a.store([i], a.load([i]) + 1.0f32)));
        func.params.push(func.params[0].clone());
        assert!(matches!(KernelPlan::new(&func), Err(CCompileError::DuplicateParam(_))));
    }

    #[test]
    fn no_output_kernel_has_no_outputs() {
        let mut builder = FunctionBuilder::new("main");
        let a = builder.param("A", [4], DataType::Float32);
        let func = builder.finish(crate::ir::tir::Stmt::Evaluate(a.load([0usize])));
        let plan = KernelPlan::new(&func).unwrap();
        assert_eq!(plan.output_count(), 0);
    }

    #[test]
    fn compiled_kernel_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<CompiledKernel>();
    }

    #[test]
    fn function_builder_alloc_buffer_is_flagged_when_undeclared() {
        use super::super::lower::generate_c;
        use crate::ir::tir::Buffer;

        let mut builder = FunctionBuilder::new("main");
        let a = builder.output_param("A", [4], DataType::Float32);
        let ghost = Buffer::new("ghost", [4], DataType::Float32);
        let body = grid([("i", 4)], |[i]| {
            let first = a.store([i], 1.0f32);
            let second = ghost.store([i], 2.0f32);
            seq([first, second])
        });
        let func = builder.finish(body);
        assert!(matches!(generate_c(&func), Err(CCompileError::UndeclaredBuffer(_))));
    }
}
