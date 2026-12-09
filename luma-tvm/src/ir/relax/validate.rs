use std::collections::{HashMap, HashSet};
use super::{Error, Expr, Function, Result, ValueType, Value};
use crate::ir::TensorType;

/// Validate a Relax function: SSA definitions, references, and local types.
pub fn validate_function(func: &Function) -> Result<()> {
    let mut names = HashSet::new();
    let mut defined = HashMap::with_capacity(func.params.len() + func.bindings.len());

    for param in &func.params {
        if !names.insert(param.name.clone()) {
            return Err(Error::DuplicateName(param.name.clone()));
        }
        if defined.insert(param.clone(), param.ty.clone()).is_some() {
            return Err(Error::DuplicateValue(param.clone()));
        }
    }

    for binding in &func.bindings {
        if !names.insert(binding.dst.name.clone()) {
            return Err(Error::DuplicateName(binding.dst.name.clone()));
        }
        if defined.contains_key(&binding.dst) {
            return Err(Error::DuplicateValue(binding.dst.clone()));
        }

        if let Some(inferred) = check_expr_type(&binding.expr, &defined)?
            && inferred != binding.dst.ty
        {
            return Err(Error::BindingTypeMismatch { name: binding.dst.name.clone(), declared: binding.dst.ty.clone(), inferred });
        }

        defined.insert(binding.dst.clone(), binding.dst.ty.clone());
    }

    let inferred = check_expr_type(&func.ret, &defined)?.ok_or(Error::CannotInferType)?;
    if inferred != func.ret_ty {
        return Err(Error::ReturnTypeMismatch { declared: func.ret_ty.clone(), inferred });
    }

    Ok(())
}

impl Function {
    pub fn validate(&self) -> Result<()> {
        validate_function(self)
    }
}

pub(crate) fn call_tir_value_type(out: &[TensorType]) -> ValueType {
    if out.len() == 1 {
        ValueType::Tensor(out[0].clone())
    } else {
        ValueType::Tuple(out.iter().cloned().map(ValueType::Tensor).collect())
    }
}

fn check_expr_type(expr: &Expr, defined: &HashMap<Value, ValueType>) -> Result<Option<ValueType>> {
    match expr {
        Expr::Value(val) => {
            let ty = defined.get(val).cloned().ok_or(Error::UnknownValue(val.clone()))?;
            Ok(Some(ty))
        }
        Expr::CallTir { args, out, .. } => {
            for arg in args {
                check_expr_type(arg, defined)?;
            }
            if out.is_empty() {
                return Err(Error::EmptyCallTirOutput);
            }
            Ok(Some(call_tir_value_type(out)))
        }
        Expr::Call { args, .. } => {
            for arg in args {
                check_expr_type(arg, defined)?;
            }
            Ok(None)
        }
        Expr::Tuple(values) => {
            let mut types = Vec::with_capacity(values.len());
            let mut known = true;
            for value in values {
                match check_expr_type(value, defined)? {
                    Some(ty) => types.push(ty),
                    None => known = false,
                }
            }
            Ok(known.then_some(ValueType::Tuple(types)))
        }
        Expr::TupleGetItem { tuple, index } => match check_expr_type(tuple, defined)? {
            Some(ValueType::Tuple(elements)) => {
                let ty = elements.get(*index).cloned().ok_or(Error::TupleIndexOutOfRange { index: *index, len: elements.len() })?;
                Ok(Some(ty))
            }
            Some(other) => Err(Error::NotATuple(other)),
            None => Ok(None),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::relax::{Binding, Value};
    use crate::ir::{DType, TensorType, VarType};

    fn tensor() -> ValueType {
        ValueType::Tensor(TensorType::new([4], DType::F32))
    }

    fn valid_function() -> Function {
        let x = Value::new("x", tensor());
        let y = Value::new("y", tensor());
        let z = Value::new("z", tensor());
        let mut func = Function::new("main", vec![x.clone(), y.clone()], tensor());
        func.bindings.push(Binding {
            dst: z.clone(),
            expr: Expr::CallTir {
                callee: "callee".to_string(),
                args: vec![Expr::Value(x), Expr::Value(y)],
                out: vec![TensorType::new([4], DType::F32)],
            },
        });
        func.ret = Expr::Value(z);
        func
    }

    #[test]
    fn accepts_valid_function() {
        valid_function().validate().unwrap();
    }

    #[test]
    fn rejects_unknown_value() {
        let x = Value::new("x", tensor());
        let mut func = Function::new("main", vec![x], tensor());
        func.ret = Expr::Value(Value::new("ret", ValueType::Scalar(VarType::Index)));
        assert!(matches!(func.validate(), Err(Error::UnknownValue(_))));
    }

    #[test]
    fn rejects_duplicate_names() {
        let x = Value::new("x", tensor());
        let y = Value::new("x", tensor());
        let func = Function::new("main", vec![x, y], tensor());
        assert!(matches!(func.validate(), Err(Error::DuplicateName(_))));
    }

    #[test]
    fn rejects_return_type_mismatch() {
        let x = Value::new("x", tensor());
        let mut func = Function::new("main", vec![x.clone()], value_type_i32());
        func.ret = Expr::Value(x);
        assert!(matches!(func.validate(), Err(Error::ReturnTypeMismatch { .. })));
    }

    fn value_type_i32() -> ValueType {
        ValueType::Scalar(VarType::Data(DType::I32))
    }
}
