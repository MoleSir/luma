use super::{TeError, TeResult};
use crate::tir::{BinaryOp, CmpOp, DataType, IterVar, UnaryOp, Var, VarId};
use std::collections::HashSet;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceKind {
    Sum,
    Max,
    Min,
}

#[derive(Clone, Debug)]
pub enum TeExpr {
    IntImm { dtype: DataType, value: i64 },
    FloatImm { dtype: DataType, value: f64 },
    BoolImm(bool),
    Var(VarId),
    Load { tensor: Tensor, indices: Vec<TeExpr> },
    Binary { op: BinaryOp, lhs: Box<TeExpr>, rhs: Box<TeExpr> },
    Unary { op: UnaryOp, value: Box<TeExpr> },
    Cmp { op: CmpOp, lhs: Box<TeExpr>, rhs: Box<TeExpr> },
    And(Box<TeExpr>, Box<TeExpr>),
    Or(Box<TeExpr>, Box<TeExpr>),
    Select { cond: Box<TeExpr>, true_value: Box<TeExpr>, false_value: Box<TeExpr> },
    Cast { dtype: DataType, value: Box<TeExpr> },
    Reduce { kind: ReduceKind, value: Box<TeExpr>, axis: IterVar },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TensorId(pub u64);

static NEXT_TENSOR_ID: AtomicU64 = AtomicU64::new(0);

impl TensorId {
    pub fn new() -> Self {
        TensorId(NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed))
    }
}

impl Default for TensorId {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone)]
pub struct Tensor {
    /// Te 层次的 Tensor 只是一张不可变的图，表示这个 Tensor 如何得到（计算/输入）
    pub(crate) op: Rc<TensorOp>,
}

pub enum TensorOp {
    /// 由输入得到的 Tensor
    Placeholder(Placeholder),
    /// 由计算得到的 Tensor
    Compute(Compute),
}

pub struct Placeholder {
    pub(crate) id: TensorId,
    pub(crate) name: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: DataType,
}

pub struct Compute {
    pub(crate) id: TensorId,
    pub(crate) name: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) spatial_axes: Vec<IterVar>, // var 来自 compute 闭包的 &[Var]
    pub(crate) body: TeExpr,
}

impl Placeholder {
    pub fn new(name: impl Into<String>, shape: impl Into<Vec<usize>>, dtype: DataType) -> Self {
        Self { id: TensorId::new(), name: name.into(), shape: shape.into(), dtype }
    }
}

impl Tensor {
    pub fn id(&self) -> TensorId {
        match &*self.op {
            TensorOp::Placeholder(placeholder) => placeholder.id,
            TensorOp::Compute(compute) => compute.id,
        }
    }

    pub fn name(&self) -> &str {
        match &*self.op {
            TensorOp::Placeholder(placeholder) => &placeholder.name,
            TensorOp::Compute(compute) => &compute.name,
        }
    }

    pub fn shape(&self) -> &[usize] {
        match &*self.op {
            TensorOp::Placeholder(placeholder) => &placeholder.shape,
            TensorOp::Compute(compute) => &compute.shape,
        }
    }

    pub fn dtype(&self) -> TeResult<DataType> {
        match &*self.op {
            TensorOp::Placeholder(placeholder) => Ok(placeholder.dtype),
            TensorOp::Compute(compute) => compute.body.dtype(),
        }
    }

    pub fn at(&self, indices: impl IntoIterator<Item = impl Into<TeExpr>>) -> TeExpr {
        TeExpr::Load { tensor: self.clone(), indices: indices.into_iter().map(Into::into).collect() }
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

    pub fn collect_inputs(&self) -> Vec<Tensor> {
        let mut inputs = Vec::new();
        let mut seen = HashSet::new();
        self.collect_inputs_into(&mut inputs, &mut seen);
        inputs
    }

    fn collect_inputs_into(&self, inputs: &mut Vec<Tensor>, seen: &mut HashSet<TensorId>) {
        match self {
            TeExpr::IntImm { .. } | TeExpr::FloatImm { .. } | TeExpr::BoolImm(_) | TeExpr::Var(_) => {}
            TeExpr::Load { tensor, indices } => {
                if seen.insert(tensor.id()) {
                    inputs.push(tensor.clone());
                }
                for index in indices {
                    index.collect_inputs_into(inputs, seen);
                }
            }
            TeExpr::Binary { lhs, rhs, .. } | TeExpr::And(lhs, rhs) | TeExpr::Or(lhs, rhs) => {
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
            TeExpr::IntImm { .. } | TeExpr::FloatImm { .. } | TeExpr::BoolImm(_) | TeExpr::Var(_) => {}
            TeExpr::Load { indices, .. } => {
                for index in indices {
                    index.collect_reduce_axes_into(axes, seen);
                }
            }
            TeExpr::Binary { lhs, rhs, .. } | TeExpr::And(lhs, rhs) | TeExpr::Or(lhs, rhs) => {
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
            TeExpr::IntImm { dtype, .. } | TeExpr::FloatImm { dtype, .. } => Ok(*dtype),
            TeExpr::BoolImm(_) => Ok(DataType::Bool),
            TeExpr::Var(_) => Ok(DataType::Int64),
            TeExpr::Load { tensor, .. } => tensor.dtype(),
            TeExpr::Binary { lhs, rhs, .. } => promote_dtype(lhs.dtype()?, rhs.dtype()?),
            TeExpr::Unary { op: UnaryOp::Neg, value } => value.dtype(),
            TeExpr::Unary { op: UnaryOp::Not, .. } | TeExpr::Cmp { .. } | TeExpr::And(..) | TeExpr::Or(..) => Ok(DataType::Bool),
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
        (DataType::Float16, DataType::Float32) | (DataType::Float32, DataType::Float16) => Ok(DataType::Float32),
        _ => Err(TeError::DTypeMismatch { lhs, rhs }),
    }
}

// =============================================================================
// Conversions and operators
// =============================================================================

impl From<VarId> for TeExpr {
    fn from(id: VarId) -> Self {
        TeExpr::Var(id)
    }
}

impl From<&Var> for TeExpr {
    fn from(var: &Var) -> Self {
        TeExpr::Var(var.id)
    }
}

impl From<Var> for TeExpr {
    fn from(var: Var) -> Self {
        TeExpr::Var(var.id)
    }
}

impl From<bool> for TeExpr {
    fn from(value: bool) -> Self {
        TeExpr::BoolImm(value)
    }
}

impl From<i32> for TeExpr {
    fn from(value: i32) -> Self {
        TeExpr::IntImm { dtype: DataType::Int32, value: value as i64 }
    }
}

impl From<i64> for TeExpr {
    fn from(value: i64) -> Self {
        TeExpr::IntImm { dtype: DataType::Int64, value }
    }
}

impl From<usize> for TeExpr {
    fn from(value: usize) -> Self {
        TeExpr::IntImm { dtype: DataType::Int64, value: value as i64 }
    }
}

impl From<f32> for TeExpr {
    fn from(value: f32) -> Self {
        TeExpr::FloatImm { dtype: DataType::Float32, value: value as f64 }
    }
}

impl From<f64> for TeExpr {
    fn from(value: f64) -> Self {
        TeExpr::FloatImm { dtype: DataType::Float32, value }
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
    TeExpr::And(Box::new(lhs.into()), Box::new(rhs.into()))
}

pub fn or(lhs: impl Into<TeExpr>, rhs: impl Into<TeExpr>) -> TeExpr {
    TeExpr::Or(Box::new(lhs.into()), Box::new(rhs.into()))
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
