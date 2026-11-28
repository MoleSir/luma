use std::collections::{HashMap, HashSet};

use super::{Binding, Error, Expr, Function, Result, Value, ValueId, ValueType};
use crate::ir::{AttrValue, FuncId, TensorType};

/// Builder for a Relax [`Function`].
///
/// The builder maintains the function signature, an ordered list of SSA
/// bindings, and a return expression. Construction methods return the
/// [`Value`] defined by the new binding, so calls can be chained:
///
/// ```ignore
/// let mut f = FuncBuilder::new("main", out_ty.clone());
/// let x = f.param("x", ValueType::tensor([4], DataType::Float32));
/// let y = f.param("y", ValueType::tensor([4], DataType::Float32));
/// let z = f.call_tir("z", add_id, [x, y], vec![out_ty.clone()])?;
/// f.ret(z);
/// let func = f.build()?;
/// ```
pub struct FuncBuilder {
    name: String,
    params: Vec<Value>,
    bindings: Vec<Binding>,
    ret: Option<Expr>,
    ret_ty: ValueType,
    attrs: HashMap<String, AttrValue>,
    defined: HashMap<ValueId, ValueType>,
}

impl FuncBuilder {
    pub fn new(name: impl Into<String>, ret_ty: ValueType) -> Self {
        Self {
            name: name.into(),
            params: Vec::new(),
            bindings: Vec::new(),
            ret: None,
            ret_ty,
            attrs: HashMap::new(),
            defined: HashMap::new(),
        }
    }

    /// Declare a function parameter.
    pub fn param(&mut self, name: impl Into<String>, ty: ValueType) -> Value {
        let value = Value::new(name, ty);
        self.params.push(value.clone());
        self.defined.insert(value.id, value.ty.clone());
        value
    }

    /// Call a TIR function by module reference.
    ///
    /// The result type is inferred from `out`: one output is a tensor, and
    /// multiple outputs are a tuple of tensors.
    pub fn call_tir(
        &mut self,
        name: impl Into<String>,
        callee: FuncId,
        args: impl IntoIterator<Item = Value>,
        out: Vec<TensorType>,
    ) -> Result<Value> {
        if out.is_empty() {
            return Err(Error::EmptyCallTirOutput);
        }
        let ty = call_tir_value_type(&out);
        let value = Value::new(name, ty);
        let expr = Expr::CallTir { callee, args: args.into_iter().map(Expr::from).collect(), out };
        Ok(self.push_binding(value, expr))
    }

    /// Call another Relax function by module reference.
    ///
    /// The result type must be supplied by the caller because an [`Expr::Call`]
    /// does not itself carry its result type.
    pub fn call(&mut self, name: impl Into<String>, callee: FuncId, args: impl IntoIterator<Item = Value>, ret_ty: ValueType) -> Value {
        let value = Value::new(name, ret_ty);
        let expr = Expr::Call { callee, args: args.into_iter().map(Expr::from).collect() };
        self.push_binding(value, expr)
    }

    /// Build a tuple value from existing values.
    pub fn tuple(&mut self, name: impl Into<String>, values: impl IntoIterator<Item = Value>) -> Value {
        let values: Vec<Value> = values.into_iter().collect();
        let ty = ValueType::Tuple(values.iter().map(|value| value.ty.clone()).collect());
        let value = Value::new(name, ty);
        let expr = Expr::Tuple(values.into_iter().map(Expr::from).collect());
        self.push_binding(value, expr)
    }

    /// Extract one element of a tuple value.
    pub fn tuple_get_item(&mut self, name: impl Into<String>, tuple: &Value, index: usize) -> Result<Value> {
        let elements = match &tuple.ty {
            ValueType::Tuple(elements) => elements,
            other => return Err(Error::NotATuple(other.clone())),
        };
        let ty = elements.get(index).cloned().ok_or(Error::TupleIndexOutOfRange { index, len: elements.len() })?;
        let value = Value::new(name, ty);
        let expr = Expr::TupleGetItem { tuple: Box::new(Expr::from(tuple)), index };
        Ok(self.push_binding(value, expr))
    }

    /// Bind an arbitrary expression to a value with an explicit type.
    pub fn bind(&mut self, name: impl Into<String>, ty: ValueType, expr: Expr) -> Value {
        let value = Value::new(name, ty);
        self.push_binding(value, expr)
    }

    /// Set the return expression.
    pub fn ret(&mut self, expr: impl Into<Expr>) {
        self.ret = Some(expr.into());
    }

    pub fn attr(&mut self, key: impl Into<String>, value: AttrValue) {
        self.attrs.insert(key.into(), value);
    }

    /// Finish the function and validate SSA references and types.
    pub fn build(self) -> Result<Function> {
        let ret = self.ret.ok_or(Error::MissingReturn)?;
        let mut names = HashSet::new();
        let mut defined = HashMap::with_capacity(self.params.len() + self.bindings.len());

        for param in &self.params {
            if !names.insert(param.name.clone()) {
                return Err(Error::DuplicateName(param.name.clone()));
            }
            if defined.insert(param.id, param.ty.clone()).is_some() {
                return Err(Error::DuplicateValue(param.id));
            }
        }

        for binding in &self.bindings {
            if !names.insert(binding.dst.name.clone()) {
                return Err(Error::DuplicateName(binding.dst.name.clone()));
            }
            if defined.contains_key(&binding.dst.id) {
                return Err(Error::DuplicateValue(binding.dst.id));
            }

            if let Some(inferred) = check_expr_type(&binding.expr, &defined)?
                && inferred != binding.dst.ty
            {
                return Err(Error::BindingTypeMismatch { name: binding.dst.name.clone(), declared: binding.dst.ty.clone(), inferred });
            }

            defined.insert(binding.dst.id, binding.dst.ty.clone());
        }

        let inferred = check_expr_type(&ret, &defined)?.ok_or(Error::CannotInferType)?;
        if inferred != self.ret_ty {
            return Err(Error::ReturnTypeMismatch { declared: self.ret_ty, inferred });
        }

        Ok(Function { name: self.name, params: self.params, bindings: self.bindings, ret, ret_ty: self.ret_ty, attrs: self.attrs })
    }

    fn push_binding(&mut self, dst: Value, expr: Expr) -> Value {
        self.defined.insert(dst.id, dst.ty.clone());
        self.bindings.push(Binding { dst: dst.clone(), expr });
        dst
    }
}

fn call_tir_value_type(out: &[TensorType]) -> ValueType {
    if out.len() == 1 {
        ValueType::Tensor(out[0].clone())
    } else {
        ValueType::Tuple(out.iter().cloned().map(ValueType::Tensor).collect())
    }
}

fn check_expr_type(expr: &Expr, defined: &HashMap<ValueId, ValueType>) -> Result<Option<ValueType>> {
    match expr {
        Expr::Value(id) => {
            let ty = defined.get(id).cloned().ok_or(Error::UnknownValue(*id))?;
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
    use crate::ir::{DataType, FuncId, TensorType};

    fn f32_tensor(shape: [usize; 1]) -> ValueType {
        ValueType::tensor(shape, DataType::Float32)
    }

    #[test]
    fn builds_single_call_tir() {
        let mut builder = FuncBuilder::new("main", f32_tensor([4]));
        let x = builder.param("x", f32_tensor([4]));
        let y = builder.param("y", f32_tensor([4]));
        let out = TensorType::new([4], DataType::Float32);
        let z = builder.call_tir("z", FuncId::new(), [x, y], vec![out]).unwrap();
        builder.ret(z);

        let func = builder.build().unwrap();
        assert_eq!(func.params.len(), 2);
        assert_eq!(func.bindings.len(), 1);
        assert!(matches!(func.ret, Expr::Value(_)));
    }

    #[test]
    fn builds_multi_output_tuple_get_item() {
        let mut builder = FuncBuilder::new("main", f32_tensor([4]));
        let x = builder.param("x", f32_tensor([4]));
        let out = TensorType::new([4], DataType::Float32);
        let pair = builder.call_tir("pair", FuncId::new(), [x], vec![out.clone(), out]).unwrap();
        let first = builder.tuple_get_item("first", &pair, 0).unwrap();
        builder.ret(first);

        let func = builder.build().unwrap();
        assert_eq!(func.bindings.len(), 2);
    }

    #[test]
    fn missing_return_is_rejected() {
        let builder = FuncBuilder::new("main", f32_tensor([4]));
        assert!(matches!(builder.build(), Err(Error::MissingReturn)));
    }

    #[test]
    fn duplicate_name_is_rejected() {
        let mut builder = FuncBuilder::new("main", f32_tensor([4]));
        builder.param("x", f32_tensor([4]));
        let x = builder.param("x", f32_tensor([4]));
        builder.ret(x);
        assert!(matches!(builder.build(), Err(Error::DuplicateName(_))));
    }

    #[test]
    fn tuple_get_item_rejects_non_tuple() {
        let mut builder = FuncBuilder::new("main", f32_tensor([4]));
        let x = builder.param("x", f32_tensor([4]));
        assert!(matches!(builder.tuple_get_item("first", &x, 0), Err(Error::NotATuple(_))));
    }
}
