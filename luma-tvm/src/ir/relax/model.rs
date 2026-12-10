use crate::ir::{AttrValue, DType, Shape, TensorType, VarType};
use std::{
    collections::HashMap,
    fmt,
    hash::{Hash, Hasher},
    ops::Deref,
    sync::Arc,
};

#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// A use of an already-defined SSA value.
    Value(Value),

    /// Call a TIR-level function (`tir::Function`) by module name.
    CallTir { callee: String, args: Vec<Expr>, out: Vec<TensorType> },

    /// Call another Relax function by module name.
    Call { callee: String, args: Vec<Expr> },

    /// Group several values into a tuple.
    Tuple(Vec<Expr>),

    /// Read one element of a tuple value.
    TupleGetItem { tuple: Box<Expr>, index: usize },
}

#[derive(Clone, Debug)]
pub struct Value(Arc<ValueImpl>);

/// An SSA value definition inside a Relax function.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ValueImpl {
    pub name: String,
    pub ty: ValueType,
}

impl Value {
    pub fn new(name: impl Into<String>, ty: impl Into<ValueType>) -> Self {
        Self(Arc::new(ValueImpl { name: name.into(), ty: ty.into() }))
    }

    pub fn expr(&self) -> Expr {
        Expr::Value(self.clone())
    }
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Hash for Value {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let ptr = Arc::as_ptr(&self.0);
        ptr.hash(state);
    }
}

impl Deref for Value {
    type Target = ValueImpl;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Eq for Value {}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name)
    }
}

impl From<Value> for Expr {
    fn from(value: Value) -> Self {
        Expr::Value(value)
    }
}

impl From<&Value> for Expr {
    fn from(value: &Value) -> Self {
        Expr::Value(value.clone())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ValueType {
    /// A scalar value, e.g. an integer index or a boolean predicate.
    Scalar(VarType),
    /// A tensor value described by element dtype and shape.
    Tensor(TensorType),
    /// A tuple of values, used for multiple results.
    Tuple(Vec<ValueType>),
}

impl ValueType {
    pub fn tensor(shape: impl Into<Shape>, dtype: DType) -> Self {
        Self::Tensor(TensorType::new(shape, dtype))
    }
}

impl Into<ValueType> for VarType {
    fn into(self) -> ValueType {
        ValueType::Scalar(self)
    }
}

impl Into<ValueType> for DType {
    fn into(self) -> ValueType {
        ValueType::Scalar(VarType::Data(self))
    }
}

impl Into<ValueType> for TensorType {
    fn into(self) -> ValueType {
        ValueType::Tensor(self)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Binding {
    pub dst: Value,
    pub expr: Expr,
}

/// A Relax-level function: parameters, a sequence of SSA definitions, and a
/// return expression.
#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    pub name: String,
    pub params: Vec<Value>,
    pub bindings: Vec<Binding>,
    pub ret: Expr,
    pub ret_ty: ValueType,
    pub attrs: HashMap<String, AttrValue>,
}

impl Function {
    pub fn new(name: impl Into<String>, params: Vec<Value>, ret_ty: ValueType) -> Self {
        Self { name: name.into(), params, bindings: Vec::new(), ret: Expr::Tuple(Vec::new()), ret_ty, attrs: HashMap::new() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{DType, TensorType};

    #[test]
    fn call_tir_binds_a_value() {
        let x = Value::new("x", ValueType::tensor([4], DType::F32));
        let out_ty = TensorType::new([4], DType::F32);
        let z = Value::new("z", ValueType::Tensor(out_ty.clone()));
        let mut func = Function::new("main", vec![x.clone()], z.ty.clone());
        func.bindings.push(Binding {
            dst: z.clone(),
            expr: Expr::CallTir { callee: "callee".to_string(), args: vec![Expr::Value(x)], out: vec![out_ty] },
        });
        func.ret = Expr::Value(z.clone());

        assert_eq!(func.params.len(), 1);
        assert_eq!(func.bindings.len(), 1);
        assert!(matches!(func.ret, Expr::Value(id) if id == z));
    }
}
