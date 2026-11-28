use crate::id::define_id;
use crate::ir::{AttrValue, DataType, FuncId, TensorType};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// A use of an already-defined SSA value.
    Value(ValueId),

    /// Call a TIR-level function (`tir::Function`) by module reference.
    CallTir { callee: FuncId, args: Vec<Expr>, out: Vec<TensorType> },

    /// Call another Relax function by module reference.
    Call { callee: FuncId, args: Vec<Expr> },

    /// Group several values into a tuple.
    Tuple(Vec<Expr>),

    /// Read one element of a tuple value.
    TupleGetItem { tuple: Box<Expr>, index: usize },
}

define_id!(ValueId);

/// An SSA value definition inside a Relax function.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Value {
    pub id: ValueId,
    pub name: String,
    pub ty: ValueType,
}

impl Value {
    pub fn new(name: impl Into<String>, ty: ValueType) -> Self {
        Self { id: ValueId::new(), name: name.into(), ty }
    }
}

impl From<Value> for Expr {
    fn from(value: Value) -> Self {
        Expr::Value(value.id)
    }
}

impl From<&Value> for Expr {
    fn from(value: &Value) -> Self {
        Expr::Value(value.id)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ValueType {
    /// A scalar value, e.g. an integer index or a boolean predicate.
    Scalar(DataType),
    /// A tensor value described by element dtype and shape.
    Tensor(TensorType),
    /// A tuple of values, used for multiple results.
    Tuple(Vec<ValueType>),
}

impl ValueType {
    pub fn tensor(shape: impl Into<Vec<usize>>, dtype: DataType) -> Self {
        Self::Tensor(TensorType::new(shape, dtype))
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
    use crate::ir::{DataType, FuncId, TensorType};

    #[test]
    fn call_tir_binds_a_value() {
        let x = Value::new("x", ValueType::tensor([4], DataType::Float32));
        let out_ty = TensorType::new([4], DataType::Float32);
        let z = Value::new("z", ValueType::Tensor(out_ty.clone()));
        let mut func = Function::new("main", vec![x.clone()], z.ty.clone());
        func.bindings.push(Binding {
            dst: z.clone(),
            expr: Expr::CallTir { callee: FuncId::new(), args: vec![Expr::Value(x.id)], out: vec![out_ty] },
        });
        func.ret = Expr::Value(z.id);

        assert_eq!(func.params.len(), 1);
        assert_eq!(func.bindings.len(), 1);
        assert!(matches!(func.ret, Expr::Value(id) if id == z.id));
    }
}
