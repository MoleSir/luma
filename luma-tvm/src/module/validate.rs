use std::collections::{HashMap, HashSet};

use super::{FuncBody, Module, ModuleError, ModuleResult};
use crate::ir::TensorType;
use crate::ir::relax::{Expr, Function, Value, ValueType};
use crate::ir::tir::ParamKind;

impl Module {
    /// Validate function references, call signatures, entry, and the Relax call graph.
    pub fn validate(&self) -> ModuleResult<()> {
        let entry = self.entry().ok_or(ModuleError::NoEntry)?;
        if self.get(entry).is_none() {
            return Err(ModuleError::MissingEntry(entry.to_string()));
        }

        let mut names = HashSet::new();
        for module_func in self.functions() {
            if !names.insert(module_func.name.as_str()) {
                return Err(ModuleError::DuplicateName(module_func.name.clone()));
            }
        }

        let mut edges = HashMap::new();
        for module_func in self.functions() {
            match &module_func.body {
                FuncBody::Tir(_) => {}
                FuncBody::Relax(func) => {
                    func.validate()?;
                    let mut callees = Vec::new();
                    validate_relax_function(self, func, &mut callees)?;
                    edges.insert(module_func.name.clone(), callees);
                }
            }
        }

        check_cycles(&edges)
    }
}

fn validate_relax_function(module: &Module, func: &Function, callees: &mut Vec<String>) -> ModuleResult<()> {
    let mut env = HashMap::with_capacity(func.params.len() + func.bindings.len());
    for param in &func.params {
        env.insert(param.clone(), param.ty.clone());
    }

    for binding in &func.bindings {
        let inferred = infer_expr_type(module, &binding.expr, &env, callees)?;
        if inferred != binding.dst.ty {
            return Err(ModuleError::TypeMismatch {
                context: format!("binding `{}`", binding.dst.name),
                expected: binding.dst.ty.clone(),
                got: inferred,
            });
        }
        env.insert(binding.dst.clone(), binding.dst.ty.clone());
    }

    let inferred = infer_expr_type(module, &func.ret, &env, callees)?;
    if inferred != func.ret_ty {
        return Err(ModuleError::TypeMismatch {
            context: format!("return of `{}`", func.name),
            expected: func.ret_ty.clone(),
            got: inferred,
        });
    }

    Ok(())
}

fn infer_expr_type(module: &Module, expr: &Expr, env: &HashMap<Value, ValueType>, callees: &mut Vec<String>) -> ModuleResult<ValueType> {
    match expr {
        Expr::Value(val) => env.get(val).cloned().ok_or(ModuleError::UnknownValue(val.clone())),
        Expr::CallTir { callee, args, out } => {
            let target = module.get(callee).ok_or_else(|| ModuleError::UnknownFunction(callee.clone()))?;
            let func = match &target.body {
                FuncBody::Tir(func) => func,
                FuncBody::Relax(_) => {
                    return Err(ModuleError::WrongFunctionKind { func: callee.clone(), expected: "tir" });
                }
            };

            if args.len() + out.len() != func.params.len() {
                return Err(ModuleError::ParamCountMismatch {
                    func: callee.clone(),
                    expected: func.params.len(),
                    got: args.len() + out.len(),
                });
            }

            for (index, (arg, param)) in args.iter().zip(&func.params[..args.len()]).enumerate() {
                let expected = match &param.kind {
                    ParamKind::Input(buffer) => ValueType::Tensor(buffer.ty.clone()),
                    ParamKind::Output(_) => {
                        return Err(ModuleError::WrongParamRole { func: callee.clone(), index, expected: "input" });
                    }
                    ParamKind::Scalar(_) => {
                        return Err(ModuleError::Unsupported("scalar TIR parameters in call_tir".to_string()));
                    }
                };
                let got = infer_expr_type(module, arg, env, callees)?;
                if got != expected {
                    return Err(ModuleError::TypeMismatch {
                        context: format!("argument {index} of call_tir `{}`", target.name),
                        expected,
                        got,
                    });
                }
            }

            for (offset, (out_ty, param)) in out.iter().zip(&func.params[args.len()..]).enumerate() {
                let index = args.len() + offset;
                let buffer = match &param.kind {
                    ParamKind::Output(buffer) => buffer,
                    ParamKind::Input(_) => {
                        return Err(ModuleError::WrongParamRole { func: callee.clone(), index, expected: "output" });
                    }
                    ParamKind::Scalar(_) => {
                        return Err(ModuleError::Unsupported("scalar TIR outputs in call_tir".to_string()));
                    }
                };
                if out_ty != &buffer.ty {
                    return Err(ModuleError::TypeMismatch {
                        context: format!("output {offset} of call_tir `{}`", target.name),
                        expected: ValueType::Tensor(buffer.ty.clone()),
                        got: ValueType::Tensor(out_ty.clone()),
                    });
                }
            }

            Ok(call_tir_value_type(out))
        }
        Expr::Call { callee, args } => {
            let target = module.get(callee).ok_or_else(|| ModuleError::UnknownFunction(callee.clone()))?;
            let func = match &target.body {
                FuncBody::Relax(func) => func,
                FuncBody::Tir(_) => {
                    return Err(ModuleError::WrongFunctionKind { func: callee.clone(), expected: "relax" });
                }
            };

            if args.len() != func.params.len() {
                return Err(ModuleError::ArityMismatch { func: callee.clone(), expected: func.params.len(), got: args.len() });
            }
            for (index, (arg, param)) in args.iter().zip(&func.params).enumerate() {
                let got = infer_expr_type(module, arg, env, callees)?;
                if got != param.ty {
                    return Err(ModuleError::TypeMismatch {
                        context: format!("argument {index} of call `{}`", target.name),
                        expected: param.ty.clone(),
                        got,
                    });
                }
            }

            callees.push(callee.clone());
            Ok(func.ret_ty.clone())
        }
        Expr::Tuple(values) => {
            let mut types = Vec::with_capacity(values.len());
            for value in values {
                types.push(infer_expr_type(module, value, env, callees)?);
            }
            Ok(ValueType::Tuple(types))
        }
        Expr::TupleGetItem { tuple, index } => {
            let tuple_ty = infer_expr_type(module, tuple, env, callees)?;
            match tuple_ty {
                ValueType::Tuple(elements) => {
                    elements.get(*index).cloned().ok_or(ModuleError::TupleIndexOutOfRange { index: *index, len: elements.len() })
                }
                other => Err(ModuleError::NotATuple(other)),
            }
        }
    }
}

fn call_tir_value_type(out: &[TensorType]) -> ValueType {
    if out.len() == 1 {
        ValueType::Tensor(out[0].clone())
    } else {
        ValueType::Tuple(out.iter().cloned().map(ValueType::Tensor).collect())
    }
}

fn check_cycles(edges: &HashMap<String, Vec<String>>) -> ModuleResult<()> {
    fn visit(id: &str, edges: &HashMap<String, Vec<String>>, state: &mut HashMap<String, u8>) -> ModuleResult<()> {
        match state.get(id).copied() {
            Some(1) => return Err(ModuleError::RecursiveCall(id.to_string())),
            Some(2) => return Ok(()),
            _ => {}
        }

        state.insert(id.to_string(), 1);
        if let Some(callees) = edges.get(id) {
            for callee in callees {
                if edges.contains_key(callee) {
                    visit(callee, edges, state)?;
                }
            }
        }
        state.insert(id.to_string(), 2);
        Ok(())
    }

    let mut state = HashMap::new();
    for id in edges.keys() {
        visit(id, edges, &mut state)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::TensorType;
    use crate::ir::relax::{Binding, Function as RelaxFunction, FunctionBuilder as RelaxFunctionBuilder, Value};
    use crate::ir::tir::{self, DType, FunctionBuilder, grid};
    use crate::module::ModuleFunc;

    fn tensor_ty() -> ValueType {
        ValueType::tensor([4], DType::F32)
    }

    fn add_tir() -> tir::Function {
        let mut builder = FunctionBuilder::new("add");
        let a = builder.param_tensor("A", [4], DType::F32);
        let b = builder.param_tensor("B", [4], DType::F32);
        let c = builder.param_output("C", [4], DType::F32);
        let body = grid([("i", 4)], |[i]| c.store([i], a.load([i]) + b.load([i])));
        builder.build(body)
    }

    fn add_relax_main(add: &str) -> RelaxFunction {
        let mut builder = RelaxFunctionBuilder::new("main", tensor_ty());
        let x = builder.param_tensor("x", [4], DType::F32);
        let y = builder.param_tensor("y", [4], DType::F32);
        let out = TensorType::new([4], DType::F32);
        let z = builder.call_tir("z", add, [x, y], vec![out]).unwrap();
        builder.ret(z);
        builder.build().unwrap()
    }

    fn valid_module() -> Module {
        let mut module = Module::new();
        module.add_tir(add_tir()).unwrap();
        module.add_relax(add_relax_main("add")).unwrap();
        module.set_entry("main").unwrap();
        module
    }

    #[test]
    fn accepts_valid_module() {
        valid_module().validate().unwrap();
    }

    #[test]
    fn accepts_relax_added_before_callees() {
        let mut module = Module::new();
        module.add_relax(add_relax_main("add")).unwrap();
        module.add_tir(add_tir()).unwrap();
        module.set_entry("main").unwrap();
        module.validate().unwrap();
    }

    #[test]
    fn rejects_missing_entry() {
        let mut module = Module::new();
        module.add_tir(add_tir()).unwrap();
        assert!(matches!(module.validate(), Err(ModuleError::NoEntry)));
    }

    #[test]
    fn rejects_unknown_call_target() {
        let mut module = Module::new();
        module.add_relax(add_relax_main("missing")).unwrap();
        module.set_entry("main").unwrap();
        assert!(matches!(module.validate(), Err(ModuleError::UnknownFunction(_))));
    }

    #[test]
    fn rejects_wrong_function_kind() {
        let mut module = Module::new();
        let helper = RelaxFunction::new("helper", Vec::new(), ValueType::Tuple(Vec::new()));
        module.add_relax(helper).unwrap();
        module.add_relax(add_relax_main("helper")).unwrap();
        module.set_entry("main").unwrap();
        assert!(matches!(module.validate(), Err(ModuleError::WrongFunctionKind { .. })));
    }

    #[test]
    fn rejects_argument_count_mismatch() {
        let mut module = Module::new();
        module.add_tir(add_tir()).unwrap();
        let mut builder = RelaxFunctionBuilder::new("main", tensor_ty());
        let x = builder.param_tensor("x", [4], DType::F32);
        let z = builder.call_tir("z", "add", [x], vec![TensorType::new([4], DType::F32)]).unwrap();
        builder.ret(z);
        module.add_relax(builder.build().unwrap()).unwrap();
        module.set_entry("main").unwrap();
        assert!(matches!(module.validate(), Err(ModuleError::ParamCountMismatch { .. })));
    }

    #[test]
    fn rejects_argument_type_mismatch() {
        let mut module = Module::new();
        module.add_tir(add_tir()).unwrap();
        let mut builder = RelaxFunctionBuilder::new("main", tensor_ty());
        let x = builder.param_tensor("x", [2], DType::F32);
        let y = builder.param_tensor("y", [4], DType::F32);
        let z = builder.call_tir("z", "add", [x, y], vec![TensorType::new([4], DType::F32)]).unwrap();
        builder.ret(z);
        module.add_relax(builder.build().unwrap()).unwrap();
        module.set_entry("main").unwrap();
        assert!(matches!(module.validate(), Err(ModuleError::TypeMismatch { .. })));
    }

    #[test]
    fn rejects_recursive_relax_calls() {
        let x = Value::new("x", tensor_ty());
        let y = Value::new("y", tensor_ty());
        let mut func = RelaxFunction::new("main", vec![x.clone()], tensor_ty());
        func.bindings
            .push(Binding { dst: y.clone(), expr: Expr::Call { callee: "main".into(), args: vec![Expr::Value(x)] } });
        func.ret = Expr::Value(y);

        let module =
            Module { functions: vec![ModuleFunc { name: "main".into(), body: FuncBody::Relax(func) }], entry: Some("main".into()) };
        assert!(matches!(module.validate(), Err(ModuleError::RecursiveCall(_))));
    }
}
