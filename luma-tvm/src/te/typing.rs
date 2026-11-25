use super::{TeError, TeResult};
use crate::id::define_id;
use crate::tir::{BinaryOp, CmpOp, DataType, FloatDType, IntDType, IterVar, UnaryOp, Var, VarId};
use std::collections::HashSet;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceKind {
    Sum,
    Max,
    Min,
}

#[derive(Clone, Debug)]
pub enum TeExpr {
    IntImm { dtype: IntDType, value: i64 },
    FloatImm { dtype: FloatDType, value: f64 },
    Index(usize),
    BoolImm(bool),
    Var { id: VarId, dtype: DataType },
    Load { tensor: Tensor, indices: Vec<TeExpr> },
    Binary { op: BinaryOp, lhs: Box<TeExpr>, rhs: Box<TeExpr> },
    Unary { op: UnaryOp, value: Box<TeExpr> },
    Cmp { op: CmpOp, lhs: Box<TeExpr>, rhs: Box<TeExpr> },
    Select { cond: Box<TeExpr>, true_value: Box<TeExpr>, false_value: Box<TeExpr> },
    Cast { dtype: DataType, value: Box<TeExpr> },
    Reduce { kind: ReduceKind, value: Box<TeExpr>, axis: IterVar },
}

define_id!(TensorId);

#[derive(Clone)]
pub struct Tensor {
    /// TE 层次的 Tensor 是一张不可变图的句柄；`Rc` 让 clone 只是一次引用计数，
    /// 同时打破 `ComputeOp.body -> TeExpr::Load -> Tensor` 的递归类型。
    pub(crate) node: Rc<TensorNode>,
}

pub(crate) struct TensorNode {
    pub(crate) id: TensorId,
    pub(crate) name: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) op: TensorOp,
}

pub(crate) enum TensorOp {
    /// 由输入得到的 Tensor
    Placeholder(PlaceholderOp),
    /// 由计算得到的 Tensor
    Compute(ComputeOp),
}

pub(crate) struct PlaceholderOp {
    pub(crate) dtype: DataType,
}

pub(crate) struct ComputeOp {
    pub(crate) spatial_axes: Vec<IterVar>, // var 来自 compute 闭包的 &[Var]
    pub(crate) body: TeExpr,
}

impl Tensor {
    pub fn id(&self) -> TensorId {
        self.node.id
    }

    pub fn name(&self) -> &str {
        &self.node.name
    }

    pub fn shape(&self) -> &[usize] {
        &self.node.shape
    }

    pub fn dtype(&self) -> TeResult<DataType> {
        match &self.node.op {
            TensorOp::Placeholder(op) => Ok(op.dtype),
            TensorOp::Compute(op) => op.body.dtype(),
        }
    }

    pub fn at(&self, indices: impl IntoIterator<Item = impl Into<TeExpr>>) -> TeExpr {
        TeExpr::Load { tensor: self.clone(), indices: indices.into_iter().map(Into::into).collect() }
    }

    pub(crate) fn op(&self) -> &TensorOp {
        &self.node.op
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor({}, id={:?})", self.name(), self.id())
    }
}

impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}

impl Eq for Tensor {}

impl Hash for Tensor {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id().hash(state);
    }
}

impl TeExpr {
    pub fn cast(self, dtype: DataType) -> TeExpr {
        TeExpr::Cast { dtype, value: Box::new(self) }
    }

    pub fn max(self, rhs: impl Into<TeExpr>) -> TeExpr {
        TeExpr::Binary { op: BinaryOp::Max, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
    }

    pub fn min(self, rhs: impl Into<TeExpr>) -> TeExpr {
        TeExpr::Binary { op: BinaryOp::Min, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
    }

    pub fn and(self, rhs: impl Into<TeExpr>) -> TeExpr {
        TeExpr::Binary { op: BinaryOp::And, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
    }

    pub fn or(self, rhs: impl Into<TeExpr>) -> TeExpr {
        TeExpr::Binary { op: BinaryOp::Or, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn not(self) -> TeExpr {
        TeExpr::Unary { op: UnaryOp::Not, value: Box::new(self) }
    }

    pub fn select(self, true_value: impl Into<TeExpr>, false_value: impl Into<TeExpr>) -> TeExpr {
        TeExpr::Select { cond: Box::new(self), true_value: Box::new(true_value.into()), false_value: Box::new(false_value.into()) }
    }

    pub fn collect_inputs(&self) -> Vec<Tensor> {
        let mut inputs = Vec::new();
        let mut seen = HashSet::new();
        self.collect_inputs_into(&mut inputs, &mut seen);
        inputs
    }

    fn collect_inputs_into(&self, inputs: &mut Vec<Tensor>, seen: &mut HashSet<TensorId>) {
        match self {
            TeExpr::IntImm { .. } | TeExpr::FloatImm { .. } | TeExpr::Index(_) | TeExpr::BoolImm(_) | TeExpr::Var { .. } => {}
            TeExpr::Load { tensor, indices } => {
                if seen.insert(tensor.id()) {
                    inputs.push(tensor.clone());
                }
                for index in indices {
                    index.collect_inputs_into(inputs, seen);
                }
            }
            TeExpr::Binary { lhs, rhs, .. } => {
                lhs.collect_inputs_into(inputs, seen);
                rhs.collect_inputs_into(inputs, seen);
            }
            TeExpr::Unary { value, .. } => {
                value.collect_inputs_into(inputs, seen);
            }
            TeExpr::Cmp { lhs, rhs, .. } => {
                lhs.collect_inputs_into(inputs, seen);
                rhs.collect_inputs_into(inputs, seen);
            }
            TeExpr::Select { cond, true_value, false_value } => {
                cond.collect_inputs_into(inputs, seen);
                true_value.collect_inputs_into(inputs, seen);
                false_value.collect_inputs_into(inputs, seen);
            }
            TeExpr::Cast { value, .. } => value.collect_inputs_into(inputs, seen),
            TeExpr::Reduce { value, .. } => value.collect_inputs_into(inputs, seen),
        }
    }

    pub fn collect_reduce_axes(&self) -> Vec<IterVar> {
        let mut axes = Vec::new();
        let mut seen = HashSet::new();
        self.collect_reduce_axes_into(&mut axes, &mut seen);
        axes
    }

    fn collect_reduce_axes_into(&self, axes: &mut Vec<IterVar>, seen: &mut HashSet<VarId>) {
        match self {
            TeExpr::IntImm { .. } | TeExpr::FloatImm { .. } | TeExpr::Index(_) | TeExpr::BoolImm(_) | TeExpr::Var { .. } => {}
            TeExpr::Load { indices, .. } => {
                for index in indices {
                    index.collect_reduce_axes_into(axes, seen);
                }
            }
            TeExpr::Binary { lhs, rhs, .. } => {
                lhs.collect_reduce_axes_into(axes, seen);
                rhs.collect_reduce_axes_into(axes, seen);
            }
            TeExpr::Unary { value, .. } => {
                value.collect_reduce_axes_into(axes, seen);
            }
            TeExpr::Cmp { lhs, rhs, .. } => {
                lhs.collect_reduce_axes_into(axes, seen);
                rhs.collect_reduce_axes_into(axes, seen);
            }
            TeExpr::Select { cond, true_value, false_value } => {
                cond.collect_reduce_axes_into(axes, seen);
                true_value.collect_reduce_axes_into(axes, seen);
                false_value.collect_reduce_axes_into(axes, seen);
            }
            TeExpr::Cast { value, .. } => value.collect_reduce_axes_into(axes, seen),
            TeExpr::Reduce { value, axis, .. } => {
                if seen.insert(axis.var.id) {
                    axes.push(axis.clone());
                }
                value.collect_reduce_axes_into(axes, seen);
            }
        }
    }

    pub fn dtype(&self) -> TeResult<DataType> {
        match self {
            TeExpr::IntImm { dtype, .. } => Ok(dtype.to_data_type()),
            TeExpr::FloatImm { dtype, .. } => Ok(dtype.to_data_type()),
            TeExpr::Index(_) => Ok(DataType::Index),
            TeExpr::BoolImm(_) => Ok(DataType::Bool),
            TeExpr::Var { dtype, .. } => Ok(*dtype),
            TeExpr::Load { tensor, .. } => tensor.dtype(),
            TeExpr::Binary { op, lhs, rhs } => match op {
                BinaryOp::And | BinaryOp::Or => Ok(DataType::Bool),
                _ => promote_dtype(lhs.dtype()?, rhs.dtype()?),
            },
            TeExpr::Unary { op: UnaryOp::Neg, value } => value.dtype(),
            TeExpr::Unary { op: UnaryOp::Not, .. } | TeExpr::Cmp { .. } => Ok(DataType::Bool),
            TeExpr::Select { true_value, false_value, .. } => promote_dtype(true_value.dtype()?, false_value.dtype()?),
            TeExpr::Cast { dtype, .. } => Ok(*dtype),
            TeExpr::Reduce { value, .. } => value.dtype(),
        }
    }
}

fn promote_dtype(lhs: DataType, rhs: DataType) -> TeResult<DataType> {
    if lhs == rhs {
        return Ok(lhs);
    }
    match (lhs, rhs) {
        (DataType::Int32, DataType::Int64) | (DataType::Int64, DataType::Int32) => Ok(DataType::Int64),
        (DataType::Int32, DataType::Index) | (DataType::Index, DataType::Int32) => Ok(DataType::Index),
        (DataType::Float16, DataType::Float32) | (DataType::Float32, DataType::Float16) => Ok(DataType::Float32),
        _ => Err(TeError::DTypeMismatch { lhs, rhs }),
    }
}

// =============================================================================
// Conversions and operators
// =============================================================================

impl From<&Var> for TeExpr {
    fn from(var: &Var) -> Self {
        TeExpr::Var { id: var.id, dtype: var.dtype }
    }
}

impl From<Var> for TeExpr {
    fn from(var: Var) -> Self {
        TeExpr::Var { id: var.id, dtype: var.dtype }
    }
}

impl From<bool> for TeExpr {
    fn from(value: bool) -> Self {
        TeExpr::BoolImm(value)
    }
}

impl From<i32> for TeExpr {
    fn from(value: i32) -> Self {
        TeExpr::IntImm { dtype: IntDType::I32, value: value as i64 }
    }
}

impl From<i64> for TeExpr {
    fn from(value: i64) -> Self {
        TeExpr::IntImm { dtype: IntDType::I64, value }
    }
}

impl From<usize> for TeExpr {
    fn from(value: usize) -> Self {
        TeExpr::Index(value)
    }
}

impl From<f32> for TeExpr {
    fn from(value: f32) -> Self {
        TeExpr::FloatImm { dtype: FloatDType::F32, value: value as f64 }
    }
}

impl From<f64> for TeExpr {
    fn from(value: f64) -> Self {
        TeExpr::FloatImm { dtype: FloatDType::F32, value }
    }
}

macro_rules! impl_te_binop {
    ($trait:ident, $method:ident, $op:ident) => {
        impl $trait for TeExpr {
            type Output = TeExpr;
            fn $method(self, rhs: TeExpr) -> TeExpr {
                TeExpr::Binary { op: BinaryOp::$op, lhs: Box::new(self), rhs: Box::new(rhs) }
            }
        }

        impl $trait<i32> for TeExpr {
            type Output = TeExpr;
            fn $method(self, rhs: i32) -> TeExpr {
                TeExpr::Binary { op: BinaryOp::$op, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<i64> for TeExpr {
            type Output = TeExpr;
            fn $method(self, rhs: i64) -> TeExpr {
                TeExpr::Binary { op: BinaryOp::$op, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<usize> for TeExpr {
            type Output = TeExpr;
            fn $method(self, rhs: usize) -> TeExpr {
                TeExpr::Binary { op: BinaryOp::$op, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<f32> for TeExpr {
            type Output = TeExpr;
            fn $method(self, rhs: f32) -> TeExpr {
                TeExpr::Binary { op: BinaryOp::$op, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<f64> for TeExpr {
            type Output = TeExpr;
            fn $method(self, rhs: f64) -> TeExpr {
                TeExpr::Binary { op: BinaryOp::$op, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<TeExpr> for i32 {
            type Output = TeExpr;
            fn $method(self, rhs: TeExpr) -> TeExpr {
                TeExpr::Binary { op: BinaryOp::$op, lhs: Box::new(self.into()), rhs: Box::new(rhs) }
            }
        }

        impl $trait<TeExpr> for i64 {
            type Output = TeExpr;
            fn $method(self, rhs: TeExpr) -> TeExpr {
                TeExpr::Binary { op: BinaryOp::$op, lhs: Box::new(self.into()), rhs: Box::new(rhs) }
            }
        }

        impl $trait<TeExpr> for usize {
            type Output = TeExpr;
            fn $method(self, rhs: TeExpr) -> TeExpr {
                TeExpr::Binary { op: BinaryOp::$op, lhs: Box::new(self.into()), rhs: Box::new(rhs) }
            }
        }

        impl $trait<TeExpr> for f32 {
            type Output = TeExpr;
            fn $method(self, rhs: TeExpr) -> TeExpr {
                TeExpr::Binary { op: BinaryOp::$op, lhs: Box::new(self.into()), rhs: Box::new(rhs) }
            }
        }

        impl $trait<TeExpr> for f64 {
            type Output = TeExpr;
            fn $method(self, rhs: TeExpr) -> TeExpr {
                TeExpr::Binary { op: BinaryOp::$op, lhs: Box::new(self.into()), rhs: Box::new(rhs) }
            }
        }
    };
}

impl_te_binop!(Add, add, Add);
impl_te_binop!(Sub, sub, Sub);
impl_te_binop!(Mul, mul, Mul);
impl_te_binop!(Div, div, Div);

impl Neg for TeExpr {
    type Output = TeExpr;

    fn neg(self) -> TeExpr {
        TeExpr::Unary { op: UnaryOp::Neg, value: Box::new(self) }
    }
}

fn cmp(op: CmpOp, lhs: impl Into<TeExpr>, rhs: impl Into<TeExpr>) -> TeExpr {
    TeExpr::Cmp { op, lhs: Box::new(lhs.into()), rhs: Box::new(rhs.into()) }
}

pub fn lt(lhs: impl Into<TeExpr>, rhs: impl Into<TeExpr>) -> TeExpr {
    cmp(CmpOp::Lt, lhs, rhs)
}

pub fn le(lhs: impl Into<TeExpr>, rhs: impl Into<TeExpr>) -> TeExpr {
    cmp(CmpOp::Le, lhs, rhs)
}

pub fn gt(lhs: impl Into<TeExpr>, rhs: impl Into<TeExpr>) -> TeExpr {
    cmp(CmpOp::Gt, lhs, rhs)
}

pub fn ge(lhs: impl Into<TeExpr>, rhs: impl Into<TeExpr>) -> TeExpr {
    cmp(CmpOp::Ge, lhs, rhs)
}

pub fn eq(lhs: impl Into<TeExpr>, rhs: impl Into<TeExpr>) -> TeExpr {
    cmp(CmpOp::Eq, lhs, rhs)
}

pub fn ne(lhs: impl Into<TeExpr>, rhs: impl Into<TeExpr>) -> TeExpr {
    cmp(CmpOp::Ne, lhs, rhs)
}

pub fn and(lhs: impl Into<TeExpr>, rhs: impl Into<TeExpr>) -> TeExpr {
    TeExpr::Binary { op: BinaryOp::And, lhs: Box::new(lhs.into()), rhs: Box::new(rhs.into()) }
}

pub fn or(lhs: impl Into<TeExpr>, rhs: impl Into<TeExpr>) -> TeExpr {
    TeExpr::Binary { op: BinaryOp::Or, lhs: Box::new(lhs.into()), rhs: Box::new(rhs.into()) }
}

pub fn not(value: impl Into<TeExpr>) -> TeExpr {
    TeExpr::Unary { op: UnaryOp::Not, value: Box::new(value.into()) }
}

pub fn select(cond: impl Into<TeExpr>, true_value: impl Into<TeExpr>, false_value: impl Into<TeExpr>) -> TeExpr {
    TeExpr::Select { cond: Box::new(cond.into()), true_value: Box::new(true_value.into()), false_value: Box::new(false_value.into()) }
}

pub fn cast(value: impl Into<TeExpr>, dtype: DataType) -> TeExpr {
    value.into().cast(dtype)
}

pub fn floordiv(lhs: impl Into<TeExpr>, rhs: impl Into<TeExpr>) -> TeExpr {
    TeExpr::Binary { op: BinaryOp::FloorDiv, lhs: Box::new(lhs.into()), rhs: Box::new(rhs.into()) }
}

pub fn floormod(lhs: impl Into<TeExpr>, rhs: impl Into<TeExpr>) -> TeExpr {
    TeExpr::Binary { op: BinaryOp::Mod, lhs: Box::new(lhs.into()), rhs: Box::new(rhs.into()) }
}
