use std::collections::HashMap;

use luma_tensor::Shape;

use super::validate::call_tir_value_type;
use super::{Binding, Error, Expr, Function, Result, Value, ValueId, ValueType};
use crate::ir::{AttrValue, DType, TensorType, VarType};

/// Builder for a Relax [`Function`].
///
/// The builder maintains the function signature, an ordered list of SSA
/// bindings, and a return expression. Construction methods return the
/// [`Value`] defined by the new binding, so calls can be chained:
///
/// ```ignore
/// let mut f = FunctionBuilder::new("main", out_ty.clone());
/// let x = f.param_tensor("x", [4], DType::F32);
/// let y = f.param_tensor("y", [4], DType::F32);
/// let z = f.call_tir("z", "add", [x, y], vec![out_ty.clone()])?;
/// f.ret(z);
/// let func = f.build()?;
/// ```
pub struct FunctionBuilder {
    name: String,
    params: Vec<Value>,
    bindings: Vec<Binding>,
    ret: Option<Expr>,
    ret_ty: ValueType,
    attrs: HashMap<String, AttrValue>,
    defined: HashMap<ValueId, ValueType>,
}

impl FunctionBuilder {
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

    /// Declare a parameter with an explicit [`ValueType`].
    ///
    /// This is the generic entry point; `param_tensor` and `param_scalar` are
    /// the common convenience forms.
    pub fn param_typed(&mut self, name: impl Into<String>, ty: impl Into<ValueType>) -> Value {
        let value = Value::new(name, ty.into());
        self.params.push(value.clone());
        self.defined.insert(value.id, value.ty.clone());
        value
    }

    /// Declare a tensor parameter.
    pub fn param_tensor(&mut self, name: impl Into<String>, shape: impl Into<Shape>, dtype: DType) -> Value {
        let typ = ValueType::Tensor(TensorType::new(shape, dtype));
        self.param_typed(name, typ)
    }

    /// Declare a scalar parameter.
    pub fn param_scalar(&mut self, name: impl Into<String>, vtype: impl Into<VarType>) -> Value {
        self.param_typed(name, ValueType::Scalar(vtype.into()))
    }

    /// Call a TIR function by module name.
    ///
    /// The result type is inferred from `out`: one output is a tensor, and
    /// multiple outputs are a tuple of tensors.
    pub fn call_tir(
        &mut self,
        name: impl Into<String>,
        callee: impl Into<String>,
        args: impl IntoIterator<Item = Value>,
        out: Vec<TensorType>,
    ) -> Result<Value> {
        if out.is_empty() {
            return Err(Error::EmptyCallTirOutput);
        }
        let ty = call_tir_value_type(&out);
        let value = Value::new(name, ty);
        let expr = Expr::CallTir { callee: callee.into(), args: args.into_iter().map(Expr::from).collect(), out };
        Ok(self.push_binding(value, expr))
    }

    /// Call another Relax function by module name.
    ///
    /// The result type must be supplied by the caller because an [`Expr::Call`]
    /// does not itself carry its result type.
    pub fn call(
        &mut self,
        name: impl Into<String>,
        callee: impl Into<String>,
        args: impl IntoIterator<Item = Value>,
        ret_ty: ValueType,
    ) -> Value {
        let value = Value::new(name, ret_ty);
        let expr = Expr::Call { callee: callee.into(), args: args.into_iter().map(Expr::from).collect() };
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
        let function =
            Function { name: self.name, params: self.params, bindings: self.bindings, ret, ret_ty: self.ret_ty, attrs: self.attrs };
        function.validate()?;
        Ok(function)
    }

    fn push_binding(&mut self, dst: Value, expr: Expr) -> Value {
        self.defined.insert(dst.id, dst.ty.clone());
        self.bindings.push(Binding { dst: dst.clone(), expr });
        dst
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{DType, TensorType};

    fn f32_tensor(shape: [usize; 1]) -> ValueType {
        ValueType::tensor(shape, DType::F32)
    }

    #[test]
    fn builds_single_call_tir() {
        let mut builder = FunctionBuilder::new("main", f32_tensor([4]));
        let x = builder.param_tensor("x", [4], DType::F32);
        let y = builder.param_tensor("y", [4], DType::F32);
        let out = TensorType::new([4], DType::F32);
        let z = builder.call_tir("z", "add", [x, y], vec![out]).unwrap();
        builder.ret(z);

        let func = builder.build().unwrap();
        assert_eq!(func.params.len(), 2);
        assert_eq!(func.bindings.len(), 1);
        assert!(matches!(func.ret, Expr::Value(_)));
    }

    #[test]
    fn builds_multi_output_tuple_get_item() {
        let mut builder = FunctionBuilder::new("main", f32_tensor([4]));
        let x = builder.param_tensor("x", [4], DType::F32);
        let out = TensorType::new((4,), DType::F32);
        let pair = builder.call_tir("pair", "pair", [x], vec![out.clone(), out]).unwrap();
        let first = builder.tuple_get_item("first", &pair, 0).unwrap();
        builder.ret(first);

        let func = builder.build().unwrap();
        assert_eq!(func.bindings.len(), 2);
    }

    #[test]
    fn declares_scalar_parameter() {
        let mut builder = FunctionBuilder::new("main", ValueType::Scalar(VarType::Index));
        let n = builder.param_scalar("n", VarType::Index);
        builder.ret(n);

        let func = builder.build().unwrap();
        assert_eq!(func.params[0].ty, ValueType::Scalar(VarType::Index));
    }

    #[test]
    fn missing_return_is_rejected() {
        let builder = FunctionBuilder::new("main", f32_tensor([4]));
        assert!(matches!(builder.build(), Err(Error::MissingReturn)));
    }

    #[test]
    fn duplicate_name_is_rejected() {
        let mut builder = FunctionBuilder::new("main", f32_tensor([4]));
        builder.param_tensor("x", [4], DType::F32);
        let x = builder.param_tensor("x", [4], DType::F32);
        builder.ret(x);
        assert!(matches!(builder.build(), Err(Error::DuplicateName(_))));
    }

    #[test]
    fn tuple_get_item_rejects_non_tuple() {
        let mut builder = FunctionBuilder::new("main", f32_tensor([4]));
        let x = builder.param_tensor("x", [4], DType::F32);
        assert!(matches!(builder.tuple_get_item("first", &x, 0), Err(Error::NotATuple(_))));
    }
}
