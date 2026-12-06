use crate::ir::tir::{BinaryOp, Buffer, CmpOp, DataType, Expr, FloatDType, IntDType, UnaryOp, Var, VarId};
use std::{
    collections::HashMap,
    ops::{Add, Div, Mul, Neg, Sub},
};

impl From<VarId> for Expr {
    fn from(id: VarId) -> Self {
        Expr::Var(id)
    }
}

impl From<&Var> for Expr {
    fn from(var: &Var) -> Self {
        Expr::var(var)
    }
}

impl From<Var> for Expr {
    fn from(var: Var) -> Self {
        Expr::var(&var)
    }
}

impl From<bool> for Expr {
    fn from(value: bool) -> Self {
        Expr::BoolImm(value)
    }
}

impl From<i32> for Expr {
    fn from(value: i32) -> Self {
        Expr::int(IntDType::I32, value as i64)
    }
}

impl From<i64> for Expr {
    fn from(value: i64) -> Self {
        Expr::int(IntDType::I64, value)
    }
}

impl From<usize> for Expr {
    fn from(value: usize) -> Self {
        Expr::Index(value)
    }
}

impl From<f32> for Expr {
    fn from(value: f32) -> Self {
        Expr::float(FloatDType::F32, value as f64)
    }
}

impl From<f64> for Expr {
    fn from(value: f64) -> Self {
        Expr::float(FloatDType::F32, value)
    }
}

macro_rules! impl_expr_binop {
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

        impl $trait<i64> for Expr {
            type Output = Expr;
            fn $method(self, rhs: i64) -> Expr {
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

        impl $trait<usize> for Expr {
            type Output = Expr;
            fn $method(self, rhs: usize) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<&Expr> for Expr {
            type Output = Expr;
            fn $method(self, rhs: &Expr) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self), rhs: Box::new(rhs.clone()) }
            }
        }

        impl $trait<Expr> for i32 {
            type Output = Expr;
            fn $method(self, rhs: Expr) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.into()), rhs: Box::new(rhs) }
            }
        }

        impl $trait<Expr> for i64 {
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

        impl $trait<Expr> for usize {
            type Output = Expr;
            fn $method(self, rhs: Expr) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.into()), rhs: Box::new(rhs) }
            }
        }
    };
}

impl_expr_binop!(Add, add, Add);
impl_expr_binop!(Sub, sub, Sub);
impl_expr_binop!(Mul, mul, Mul);
impl_expr_binop!(Div, div, Div);

macro_rules! impl_var_binop {
    ($trait:ident, $method:ident, $op:ident) => {
        impl $trait<Expr> for &Var {
            type Output = Expr;
            fn $method(self, rhs: Expr) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs) }
            }
        }

        impl $trait<&Expr> for &Var {
            type Output = Expr;
            fn $method(self, rhs: &Expr) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs.clone()) }
            }
        }

        impl $trait<&Var> for &Var {
            type Output = Expr;
            fn $method(self, rhs: &Var) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs.expr()) }
            }
        }

        impl $trait<Var> for &Var {
            type Output = Expr;
            fn $method(self, rhs: Var) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs.expr()) }
            }
        }

        impl $trait<i32> for &Var {
            type Output = Expr;
            fn $method(self, rhs: i32) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<i64> for &Var {
            type Output = Expr;
            fn $method(self, rhs: i64) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<usize> for &Var {
            type Output = Expr;
            fn $method(self, rhs: usize) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<f32> for &Var {
            type Output = Expr;
            fn $method(self, rhs: f32) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<f64> for &Var {
            type Output = Expr;
            fn $method(self, rhs: f64) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<Expr> for Var {
            type Output = Expr;
            fn $method(self, rhs: Expr) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs) }
            }
        }

        impl $trait<&Expr> for Var {
            type Output = Expr;
            fn $method(self, rhs: &Expr) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs.clone()) }
            }
        }

        impl $trait<&Var> for Var {
            type Output = Expr;
            fn $method(self, rhs: &Var) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs.expr()) }
            }
        }

        impl $trait<Var> for Var {
            type Output = Expr;
            fn $method(self, rhs: Var) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs.expr()) }
            }
        }

        impl $trait<i32> for Var {
            type Output = Expr;
            fn $method(self, rhs: i32) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<i64> for Var {
            type Output = Expr;
            fn $method(self, rhs: i64) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<usize> for Var {
            type Output = Expr;
            fn $method(self, rhs: usize) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<f32> for Var {
            type Output = Expr;
            fn $method(self, rhs: f32) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<f64> for Var {
            type Output = Expr;
            fn $method(self, rhs: f64) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self.expr()), rhs: Box::new(rhs.into()) }
            }
        }

        impl $trait<&Var> for Expr {
            type Output = Expr;
            fn $method(self, rhs: &Var) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self), rhs: Box::new(rhs.expr()) }
            }
        }

        impl $trait<Var> for Expr {
            type Output = Expr;
            fn $method(self, rhs: Var) -> Expr {
                Expr::Binary { op: BinaryOp::$op, lhs: Box::new(self), rhs: Box::new(rhs.expr()) }
            }
        }
    };
}

impl_var_binop!(Add, add, Add);
impl_var_binop!(Sub, sub, Sub);
impl_var_binop!(Mul, mul, Mul);
impl_var_binop!(Div, div, Div);

impl Neg for &Var {
    type Output = Expr;
    fn neg(self) -> Expr {
        Expr::Unary { op: UnaryOp::Neg, value: Box::new(self.expr()) }
    }
}

impl Neg for Var {
    type Output = Expr;
    fn neg(self) -> Expr {
        Expr::Unary { op: UnaryOp::Neg, value: Box::new(self.expr()) }
    }
}

impl Neg for Expr {
    type Output = Expr;

    fn neg(self) -> Expr {
        Expr::Unary { op: UnaryOp::Neg, value: Box::new(self) }
    }
}

impl Expr {
    pub fn var(var: &Var) -> Expr {
        Expr::Var(var.id)
    }

    pub fn int(dtype: IntDType, value: i64) -> Expr {
        Expr::IntImm { dtype, value }
    }

    pub fn float(dtype: FloatDType, value: f64) -> Expr {
        Expr::FloatImm { dtype, value }
    }

    pub fn int32(value: i64) -> Expr {
        Expr::int(IntDType::I32, value)
    }

    pub fn int64(value: i64) -> Expr {
        Expr::int(IntDType::I64, value)
    }

    pub fn index(value: usize) -> Expr {
        Expr::Index(value)
    }

    pub fn float32(value: f64) -> Expr {
        Expr::float(FloatDType::F32, value)
    }

    pub fn boolean(value: bool) -> Expr {
        Expr::BoolImm(value)
    }

    pub fn cast(self, dtype: DataType) -> Expr {
        Expr::Cast { dtype, value: Box::new(self) }
    }

    pub fn load(buffer: &Buffer, indices: impl IntoIterator<Item = impl Into<Expr>>) -> Expr {
        buffer.load(indices)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn add(self, rhs: impl Into<Expr>) -> Expr {
        self + rhs.into()
    }

    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, rhs: impl Into<Expr>) -> Expr {
        self - rhs.into()
    }

    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: impl Into<Expr>) -> Expr {
        self * rhs.into()
    }

    #[allow(clippy::should_implement_trait)]
    pub fn div(self, rhs: impl Into<Expr>) -> Expr {
        self / rhs.into()
    }

    pub fn floordiv(self, rhs: impl Into<Expr>) -> Expr {
        Expr::Binary { op: BinaryOp::FloorDiv, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
    }

    pub fn floormod(self, rhs: impl Into<Expr>) -> Expr {
        Expr::Binary { op: BinaryOp::Mod, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
    }

    pub fn min(self, rhs: impl Into<Expr>) -> Expr {
        Expr::Binary { op: BinaryOp::Min, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
    }

    pub fn max(self, rhs: impl Into<Expr>) -> Expr {
        Expr::Binary { op: BinaryOp::Max, lhs: Box::new(self), rhs: Box::new(rhs.into()) }
    }

    pub fn lt(self, rhs: impl Into<Expr>) -> Expr {
        cmp(CmpOp::Lt, self, rhs)
    }

    pub fn le(self, rhs: impl Into<Expr>) -> Expr {
        cmp(CmpOp::Le, self, rhs)
    }

    pub fn gt(self, rhs: impl Into<Expr>) -> Expr {
        cmp(CmpOp::Gt, self, rhs)
    }

    pub fn ge(self, rhs: impl Into<Expr>) -> Expr {
        cmp(CmpOp::Ge, self, rhs)
    }

    /// Named `equal` to avoid confusing this expression constructor with
    /// `PartialEq::eq` (which is structural equality).
    pub fn equal(self, rhs: impl Into<Expr>) -> Expr {
        cmp(CmpOp::Eq, self, rhs)
    }

    pub fn not_equal(self, rhs: impl Into<Expr>) -> Expr {
        cmp(CmpOp::Ne, self, rhs)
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

    pub fn select(self, true_value: impl Into<Expr>, false_value: impl Into<Expr>) -> Expr {
        Expr::Select { cond: Box::new(self), true_value: Box::new(true_value.into()), false_value: Box::new(false_value.into()) }
    }

    /// 将 self 中可能存在的 Var 根据 map 进行替换
    /// 例如 Add(Var(var1), Var(var2))，map 中 { var1: expr1, var2: expr2 } => Add(expr1, expr2)
    pub fn substitute(&self, map: &HashMap<VarId, Expr>) -> Self {
        match self {
            Expr::IntImm { .. } | Expr::FloatImm { .. } | Expr::Index(_) | Expr::BoolImm(_) => self.clone(),
            Expr::Var(id) => map.get(id).cloned().unwrap_or_else(|| self.clone()),
            Expr::BufferLoad { buffer, indices } => {
                let indices = indices.iter().map(|index| index.substitute(map)).collect();
                Expr::BufferLoad { buffer: *buffer, indices }
            }
            Expr::Binary { op, lhs, rhs } => {
                let lhs = lhs.substitute(map);
                let rhs = rhs.substitute(map);
                Expr::Binary { op: *op, lhs: Box::new(lhs), rhs: Box::new(rhs) }
            }
            Expr::Unary { op, value } => Expr::Unary { op: *op, value: Box::new(value.substitute(map)) },
            Expr::Cmp { op, lhs, rhs } => Expr::Cmp { op: *op, lhs: Box::new(lhs.substitute(map)), rhs: Box::new(rhs.substitute(map)) },
            Expr::Select { cond, true_value, false_value } => Expr::Select {
                cond: Box::new(cond.substitute(map)),
                true_value: Box::new(true_value.substitute(map)),
                false_value: Box::new(false_value.substitute(map)),
            },
            Expr::Cast { dtype, value } => Expr::Cast { dtype: *dtype, value: Box::new(value.substitute(map)) },
        }
    }
}

pub fn cast(value: impl Into<Expr>, dtype: DataType) -> Expr {
    value.into().cast(dtype)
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

/// Named `eq_expr` to avoid confusion with `PartialEq::eq`.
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

pub fn min(lhs: impl Into<Expr>, rhs: impl Into<Expr>) -> Expr {
    Expr::Binary { op: BinaryOp::Min, lhs: Box::new(lhs.into()), rhs: Box::new(rhs.into()) }
}

pub fn max(lhs: impl Into<Expr>, rhs: impl Into<Expr>) -> Expr {
    Expr::Binary { op: BinaryOp::Max, lhs: Box::new(lhs.into()), rhs: Box::new(rhs.into()) }
}

pub fn select(cond: impl Into<Expr>, true_value: impl Into<Expr>, false_value: impl Into<Expr>) -> Expr {
    Expr::Select { cond: Box::new(cond.into()), true_value: Box::new(true_value.into()), false_value: Box::new(false_value.into()) }
}

pub fn floordiv(lhs: impl Into<Expr>, rhs: impl Into<Expr>) -> Expr {
    Expr::Binary { op: BinaryOp::FloorDiv, lhs: Box::new(lhs.into()), rhs: Box::new(rhs.into()) }
}

pub fn floormod(lhs: impl Into<Expr>, rhs: impl Into<Expr>) -> Expr {
    Expr::Binary { op: BinaryOp::Mod, lhs: Box::new(lhs.into()), rhs: Box::new(rhs.into()) }
}

/// Ceiling division for positive integers: `(a + b - 1) / b`.
pub fn ceildiv(lhs: impl Into<Expr>, rhs: impl Into<Expr>) -> Expr {
    let lhs = lhs.into();
    let rhs = rhs.into();
    (lhs + rhs.clone() - Expr::index(1)) / rhs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expr_constructors() {
        let i = Var::new("i", DataType::Index);
        assert_eq!(i.expr(), Expr::Var(i.id));
        assert_eq!(Expr::var(&i), Expr::Var(i.id));
        assert_eq!(Expr::int(IntDType::I32, 3), Expr::IntImm { dtype: IntDType::I32, value: 3 });
        assert_eq!(Expr::float(FloatDType::F32, 0.5), Expr::FloatImm { dtype: FloatDType::F32, value: 0.5 });
        assert_eq!(Expr::from(32usize), Expr::Index(32));
    }

    #[test]
    fn convenience_constructors() {
        let buffer = crate::ir::tir::Buffer::new("B", [4], DataType::Float32);
        let i = Var::index("i");
        let load = Expr::load(&buffer, [&i]);
        assert!(matches!(load, Expr::BufferLoad { .. }));

        let sum = load.add(1.0f32).mul(2.0f32);
        assert!(matches!(sum, Expr::Binary { op: BinaryOp::Mul, .. }));

        let cmp = Expr::index(1).lt(Expr::index(2));
        assert!(matches!(cmp, Expr::Cmp { op: CmpOp::Lt, .. }));

        let logic = cmp.and(Expr::boolean(true));
        assert!(matches!(logic, Expr::Binary { op: BinaryOp::And, .. }));

        let selected = Expr::boolean(true).select(1.0f32, 2.0f32);
        assert!(matches!(selected, Expr::Select { .. }));
    }

    #[test]
    fn var_and_scalar_operators() {
        let i = Var::new("i", DataType::Index);
        let j = Var::new("j", DataType::Index);

        let index = &i * 32usize + &j;
        match index {
            Expr::Binary { op: BinaryOp::Add, lhs, rhs } => {
                assert!(matches!(*lhs, Expr::Binary { op: BinaryOp::Mul, .. }));
                assert!(matches!(*rhs, Expr::Var(id) if id == j.id));
            }
            other => panic!("unexpected expr: {other:?}"),
        }

        assert!(matches!(i.clone() + j.clone(), Expr::Binary { op: BinaryOp::Add, .. }));
        assert!(matches!(-&i, Expr::Unary { op: UnaryOp::Neg, .. }));
        assert!(matches!(Expr::index(1) + &j, Expr::Binary { op: BinaryOp::Add, .. }));
        assert!(matches!(2usize * Expr::index(3), Expr::Binary { op: BinaryOp::Mul, .. }));
        assert!(matches!(Expr::index(1) + &Expr::index(2), Expr::Binary { op: BinaryOp::Add, .. }));
    }
}
