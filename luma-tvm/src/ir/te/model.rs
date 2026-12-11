use super::{Error, Result};
use crate::ir::{Shape, BinaryOp, CmpOp, DType, FloatDType, FloatUnaryOp, IntDType, UnaryOp, VarType, tirx};
use std::collections::HashSet;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{Add, Deref, Div, Mul, Neg, Sub};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceKind {
    Sum,
    Max,
    Min,
}

#[derive(Clone, Debug)]
pub enum Expr {
    IntImm { dtype: IntDType, value: i64 },
    FloatImm { dtype: FloatDType, value: f64 },
    Index(usize),
    BoolImm(bool),
    Var { var: tirx::Var, vtype: VarType },
    Load { tensor: Tensor, indices: Vec<Expr> },
    Binary { op: BinaryOp, lhs: Box<Expr>, rhs: Box<Expr> },
    Unary { op: UnaryOp, value: Box<Expr> },
    Cmp { op: CmpOp, lhs: Box<Expr>, rhs: Box<Expr> },
    Select { cond: Box<Expr>, true_value: Box<Expr>, false_value: Box<Expr> },
    Cast { vtype: VarType, value: Box<Expr> },
    Reduce { kind: ReduceKind, value: Box<Expr>, axis: tirx::IterVar },
}

#[derive(Clone)]
pub struct Tensor(pub(crate) Arc<TensorNode>);

pub struct TensorNode {
    pub(crate) name: String,
    pub(crate) shape: Shape,
    pub(crate) op: TensorOp,
}

pub(crate) enum TensorOp {
    /// 由输入得到的 Tensor
    Placeholder(PlaceholderOp),
    /// 由计算得到的 Tensor
    Compute(ComputeOp),
}

pub(crate) struct PlaceholderOp {
    pub(crate) dtype: DType,
}

pub(crate) struct ComputeOp {
    pub(crate) spatial_axes: Vec<tirx::IterVar>, // var 来自 compute 闭包的 &[Var]
    pub(crate) body: Expr,
}

impl Tensor {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    pub fn dtype(&self) -> Result<DType> {
        match &self.op {
            TensorOp::Placeholder(op) => Ok(op.dtype),
            TensorOp::Compute(op) => match op.body.vtype()? {
                VarType::Data(dtype) => Ok(dtype),
                VarType::Index => Err(Error::Unsupported("tensor compute body cannot have index type".to_string())),
            },
        }
    }

    pub fn at(&self, indices: impl IntoIterator<Item = impl Into<Expr>>) -> Expr {
        Expr::Load { tensor: self.clone(), indices: indices.into_iter().map(Into::into).collect() }
    }

    pub(crate) fn op(&self) -> &TensorOp {
        &self.op
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor({}, ptr={:?})", self.name(), Arc::as_ptr(&self.0))
    }
}

impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Hash for Tensor {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let ptr = Arc::as_ptr(&self.0);
        ptr.hash(state);
    }
}

impl Deref for Tensor {
    type Target = TensorNode;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Eq for Tensor {}

impl Expr {
    pub fn cast(self, vtype: impl Into<VarType>) -> Expr {
        Expr::Cast { vtype: vtype.into(), value: Box::new(self) }
    }

    pub fn binary(lhs: impl Into<Expr>, rhs: impl Into<Expr>, op: BinaryOp) -> Expr {
        Expr::Binary { op, lhs: Box::new(lhs.into()), rhs: Box::new(rhs.into()) }
    }

    pub fn max(self, rhs: impl Into<Expr>) -> Expr {
        Expr::Binary { op: BinaryOp::Max, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
    }

    pub fn min(self, rhs: impl Into<Expr>) -> Expr {
        Expr::Binary { op: BinaryOp::Min, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
    }

    pub fn and(self, rhs: impl Into<Expr>) -> Expr {
        Expr::Binary { op: BinaryOp::And, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
    }

    pub fn or(self, rhs: impl Into<Expr>) -> Expr {
        Expr::Binary { op: BinaryOp::Or, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn not(self) -> Expr {
        Expr::Unary { op: UnaryOp::Not, value: Box::new(self) }
    }

    pub fn float_unary(self, op: FloatUnaryOp) -> Expr {
        Expr::Unary { op: UnaryOp::Float(op), value: Box::new(self) }
    }

    pub fn select(self, true_value: impl Into<Expr>, false_value: impl Into<Expr>) -> Expr {
        Expr::Select { cond: Box::new(self), true_value: Box::new(true_value.into()), false_value: Box::new(false_value.into()) }
    }

    pub fn collect_inputs(&self) -> Vec<Tensor> {
        let mut inputs = Vec::new();
        let mut seen = HashSet::new();
        self.collect_inputs_into(&mut inputs, &mut seen);
        inputs
    }

    fn collect_inputs_into(&self, inputs: &mut Vec<Tensor>, seen: &mut HashSet<Tensor>) {
        match self {
            Expr::IntImm { .. } | Expr::FloatImm { .. } | Expr::Index(_) | Expr::BoolImm(_) | Expr::Var { .. } => {}
            Expr::Load { tensor, indices } => {
                if seen.insert(tensor.clone()) {
                    inputs.push(tensor.clone());
                }
                for index in indices {
                    index.collect_inputs_into(inputs, seen);
                }
            }
            Expr::Binary { lhs, rhs, .. } => {
                lhs.collect_inputs_into(inputs, seen);
                rhs.collect_inputs_into(inputs, seen);
            }
            Expr::Unary { value, .. } => {
                value.collect_inputs_into(inputs, seen);
            }
            Expr::Cmp { lhs, rhs, .. } => {
                lhs.collect_inputs_into(inputs, seen);
                rhs.collect_inputs_into(inputs, seen);
            }
            Expr::Select { cond, true_value, false_value } => {
                cond.collect_inputs_into(inputs, seen);
                true_value.collect_inputs_into(inputs, seen);
                false_value.collect_inputs_into(inputs, seen);
            }
            Expr::Cast { value, .. } => value.collect_inputs_into(inputs, seen),
            Expr::Reduce { value, .. } => value.collect_inputs_into(inputs, seen),
        }
    }

    pub fn collect_reduce_axes(&self) -> Vec<tirx::IterVar> {
        let mut axes = Vec::new();
        let mut seen = HashSet::new();
        self.collect_reduce_axes_into(&mut axes, &mut seen);
        axes
    }

    fn collect_reduce_axes_into(&self, axes: &mut Vec<tirx::IterVar>, seen: &mut HashSet<tirx::Var>) {
        match self {
            Expr::IntImm { .. } | Expr::FloatImm { .. } | Expr::Index(_) | Expr::BoolImm(_) | Expr::Var { .. } => {}
            Expr::Load { indices, .. } => {
                for index in indices {
                    index.collect_reduce_axes_into(axes, seen);
                }
            }
            Expr::Binary { lhs, rhs, .. } => {
                lhs.collect_reduce_axes_into(axes, seen);
                rhs.collect_reduce_axes_into(axes, seen);
            }
            Expr::Unary { value, .. } => {
                value.collect_reduce_axes_into(axes, seen);
            }
            Expr::Cmp { lhs, rhs, .. } => {
                lhs.collect_reduce_axes_into(axes, seen);
                rhs.collect_reduce_axes_into(axes, seen);
            }
            Expr::Select { cond, true_value, false_value } => {
                cond.collect_reduce_axes_into(axes, seen);
                true_value.collect_reduce_axes_into(axes, seen);
                false_value.collect_reduce_axes_into(axes, seen);
            }
            Expr::Cast { value, .. } => value.collect_reduce_axes_into(axes, seen),
            Expr::Reduce { value, axis, .. } => {
                if seen.insert(axis.var.clone()) {
                    axes.push(axis.clone());
                }
                value.collect_reduce_axes_into(axes, seen);
            }
        }
    }

    pub fn vtype(&self) -> Result<VarType> {
        match self {
            Expr::IntImm { dtype, .. } => Ok(VarType::from(*dtype)),
            Expr::FloatImm { dtype, .. } => Ok(VarType::from(*dtype)),
            Expr::Index(_) => Ok(VarType::Index),
            Expr::BoolImm(_) => Ok(VarType::Data(DType::Bool)),
            Expr::Var { vtype, .. } => Ok(*vtype),
            Expr::Load { tensor, .. } => Ok(VarType::Data(tensor.dtype()?)),
            Expr::Binary { op, lhs, rhs } => match op {
                BinaryOp::And | BinaryOp::Or | BinaryOp::Xor => Ok(VarType::Data(DType::Bool)),
                _ => promote_vtype(lhs.vtype()?, rhs.vtype()?),
            },
            Expr::Unary { op: UnaryOp::Neg, value } => value.vtype(),
            Expr::Unary { op: UnaryOp::Not, .. } | Expr::Cmp { .. } => Ok(VarType::Data(DType::Bool)),
            Expr::Unary { op: UnaryOp::Float(_), value } => match value.vtype()? {
                VarType::Data(dtype) if dtype.is_float() => Ok(VarType::Data(dtype)),
                vtype => Err(Error::Unsupported(format!("float unary requires a float operand, got {vtype:?}"))),
            },
            Expr::Select { true_value, false_value, .. } => promote_vtype(true_value.vtype()?, false_value.vtype()?),
            Expr::Cast { vtype, .. } => Ok(*vtype),
            Expr::Reduce { value, .. } => value.vtype(),
        }
    }
}

fn promote_vtype(lhs: VarType, rhs: VarType) -> Result<VarType> {
    if lhs == rhs {
        return Ok(lhs);
    }
    match (lhs, rhs) {
        (VarType::Data(DType::I32), VarType::Index) | (VarType::Index, VarType::Data(DType::I32)) => Ok(VarType::Index),
        (VarType::Data(DType::F16), VarType::Data(DType::F32)) | (VarType::Data(DType::F32), VarType::Data(DType::F16)) => {
            Ok(VarType::Data(DType::F32))
        }
        (lhs, rhs) => Err(Error::DTypeMismatch { lhs, rhs }),
    }
}

// =============================================================================
// Conversions and operators
// =============================================================================

impl From<&tirx::Var> for Expr {
    fn from(var: &tirx::Var) -> Self {
        Expr::Var { var: var.clone(), vtype: var.vtype }
    }
}

impl From<tirx::Var> for Expr {
    fn from(var: tirx::Var) -> Self {
        let vtype = var.vtype;
        Expr::Var { var, vtype }
    }
}

impl From<bool> for Expr {
    fn from(value: bool) -> Self {
        Expr::BoolImm(value)
    }
}

impl From<i32> for Expr {
    fn from(value: i32) -> Self {
        Expr::IntImm { dtype: IntDType::I32, value: value as i64 }
    }
}

impl From<usize> for Expr {
    fn from(value: usize) -> Self {
        Expr::Index(value)
    }
}

impl From<f32> for Expr {
    fn from(value: f32) -> Self {
        Expr::FloatImm { dtype: FloatDType::F32, value: value as f64 }
    }
}

impl From<f64> for Expr {
    fn from(value: f64) -> Self {
        Expr::FloatImm { dtype: FloatDType::F32, value }
    }
}

macro_rules! impl_te_binop {
    ($trait:ident, $method:ident, $op:ident) => {
        impl $trait for Expr {
            type Output = Expr;
            fn $method(self, rhs: Expr) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self), rhs: Box::new(rhs) }
            }
        }

        impl $trait<i32> for Expr {
            type Output = Expr;
            fn $method(self, rhs: i32) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<usize> for Expr {
            type Output = Expr;
            fn $method(self, rhs: usize) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<f32> for Expr {
            type Output = Expr;
            fn $method(self, rhs: f32) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<f64> for Expr {
            type Output = Expr;
            fn $method(self, rhs: f64) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<Expr> for i32 {
            type Output = Expr;
            fn $method(self, rhs: Expr) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.into()), rhs: Box::new(rhs) }
            }
        }

        impl $trait<Expr> for usize {
            type Output = Expr;
            fn $method(self, rhs: Expr) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.into()), rhs: Box::new(rhs) }
            }
        }

        impl $trait<Expr> for f32 {
            type Output = Expr;
            fn $method(self, rhs: Expr) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.into()), rhs: Box::new(rhs) }
            }
        }

        impl $trait<Expr> for f64 {
            type Output = Expr;
            fn $method(self, rhs: Expr) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.into()), rhs: Box::new(rhs) }
            }
        }
    };
}

impl_te_binop!(Add, add, Add);
impl_te_binop!(Sub, sub, Sub);
impl_te_binop!(Mul, mul, Mul);
impl_te_binop!(Div, div, Div);

impl Neg for Expr {
    type Output = Expr;

    fn neg(self) -> Expr {
        Expr::Unary { op: UnaryOp::Neg, value: Box::new(self) }
    }
}

fn cmp(op: CmpOp, lhs: impl Into<Expr>, rhs: impl Into<Expr>) -> Expr {
    Expr::Cmp { op, lhs: Box::new(lhs.into()), rhs: Box::new(rhs.into()) }
}

pub fn lt(lhs: impl Into<Expr>, rhs: impl Into<Expr>) -> Expr {
    cmp(CmpOp::Lt, lhs, rhs)
}

pub fn le(lhs: impl Into<Expr>, rhs: impl Into<Expr>) -> Expr {
    cmp(CmpOp::Le, lhs, rhs)
}

pub fn gt(lhs: impl Into<Expr>, rhs: impl Into<Expr>) -> Expr {
    cmp(CmpOp::Gt, lhs, rhs)
}

pub fn ge(lhs: impl Into<Expr>, rhs: impl Into<Expr>) -> Expr {
    cmp(CmpOp::Ge, lhs, rhs)
}

pub fn eq(lhs: impl Into<Expr>, rhs: impl Into<Expr>) -> Expr {
    cmp(CmpOp::Eq, lhs, rhs)
}

pub fn ne(lhs: impl Into<Expr>, rhs: impl Into<Expr>) -> Expr {
    cmp(CmpOp::Ne, lhs, rhs)
}

pub fn and(lhs: impl Into<Expr>, rhs: impl Into<Expr>) -> Expr {
    Expr::Binary { op: BinaryOp::And, lhs: Box::new(lhs.into()), rhs: Box::new(rhs.into()) }
}

pub fn or(lhs: impl Into<Expr>, rhs: impl Into<Expr>) -> Expr {
    Expr::Binary { op: BinaryOp::Or, lhs: Box::new(lhs.into()), rhs: Box::new(rhs.into()) }
}

pub fn not(value: impl Into<Expr>) -> Expr {
    Expr::Unary { op: UnaryOp::Not, value: Box::new(value.into()) }
}

pub fn select(cond: impl Into<Expr>, true_value: impl Into<Expr>, false_value: impl Into<Expr>) -> Expr {
    Expr::Select { cond: Box::new(cond.into()), true_value: Box::new(true_value.into()), false_value: Box::new(false_value.into()) }
}

pub fn cast(value: impl Into<Expr>, vtype: impl Into<VarType>) -> Expr {
    value.into().cast(vtype)
}

pub fn floordiv(lhs: impl Into<Expr>, rhs: impl Into<Expr>) -> Expr {
    Expr::Binary { op: BinaryOp::FloorDiv, lhs: Box::new(lhs.into()), rhs: Box::new(rhs.into()) }
}

pub fn floormod(lhs: impl Into<Expr>, rhs: impl Into<Expr>) -> Expr {
    Expr::Binary { op: BinaryOp::Mod, lhs: Box::new(lhs.into()), rhs: Box::new(rhs.into()) }
}
