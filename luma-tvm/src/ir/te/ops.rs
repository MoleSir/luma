use std::sync::atomic::{AtomicUsize, Ordering};

use crate::ir::te::{self, Expr, Result, Tensor};
use crate::ir::{BinaryOp, CmpOp, DataType, UnaryOp};

static NEXT_NAME: AtomicUsize = AtomicUsize::new(0);

fn unique_name(prefix: &str) -> String {
    format!("{prefix}_{}", NEXT_NAME.fetch_add(1, Ordering::Relaxed))
}

pub fn matmul(m: usize, n: usize, k: usize, dtype: DataType) -> Result<Tensor> {
    let a = te::placeholder([m, k], dtype, unique_name("A"))?;
    let b = te::placeholder([k, n], dtype, unique_name("B"))?;
    let iter_k = te::reduce_axis("k", k);
    let k = &iter_k.var;
    te::compute([m, n], unique_name("matmul"), |axes| {
        let i = &axes[0];
        let j = &axes[1];
        te::sum(a.at([i, k]) * b.at([k, j]), iter_k.clone())
    })
}

/// Elementwise binary op over two tensors of the same shape.
pub fn binary(a: &Tensor, b: &Tensor, op: BinaryOp) -> Result<Tensor> {
    same_shape(a, b)?;
    if matches!(op, BinaryOp::And | BinaryOp::Or | BinaryOp::Xor) {
        let bool_ty = DataType::Bool;
        if a.dtype()? != bool_ty || b.dtype()? != bool_ty {
            return Err(te::Error::DTypeMismatch { lhs: a.dtype()?, rhs: b.dtype()? });
        }
    }
    let shape = a.shape().to_vec();
    te::compute(shape, unique_name("binary"), |axes| Expr::binary(a.at(axes), b.at(axes), op))
}

/// Elementwise binary op with a scalar on the right-hand side.
pub fn binary_scalar_rhs(a: &Tensor, scalar: impl Into<Expr>, op: BinaryOp) -> Result<Tensor> {
    let shape = a.shape().to_vec();
    te::compute(shape, unique_name("binary_scalar_rhs"), |axes| Expr::binary(a.at(axes), scalar, op))
}

/// Elementwise binary op with a scalar on the left-hand side.
pub fn binary_scalar_lhs(scalar: impl Into<Expr>, b: &Tensor, op: BinaryOp) -> Result<Tensor> {
    let shape = b.shape().to_vec();
    te::compute(shape, unique_name("binary_scalar_lhs"), |axes| Expr::binary(scalar, b.at(axes), op))
}

/// Elementwise unary op.
pub fn unary(a: &Tensor, op: UnaryOp) -> Result<Tensor> {
    let shape = a.shape().to_vec();
    te::compute(shape, unique_name("unary"), |axes| Expr::Unary { op, value: Box::new(a.at(axes)) })
}

/// Elementwise comparison of two tensors of the same shape.
pub fn cmp(a: &Tensor, b: &Tensor, op: CmpOp) -> Result<Tensor> {
    same_shape(a, b)?;
    let shape = a.shape().to_vec();
    te::compute(shape, unique_name("cmp"), |axes| Expr::Cmp { op, lhs: Box::new(a.at(axes)), rhs: Box::new(b.at(axes)) })
}

/// Elementwise comparison with a scalar on the right-hand side.
pub fn cmp_scalar(a: &Tensor, scalar: impl Into<Expr>, op: CmpOp) -> Result<Tensor> {
    let shape = a.shape().to_vec();
    te::compute(shape, unique_name("cmp_scalar"), |axes| Expr::Cmp { op, lhs: Box::new(a.at(axes)), rhs: Box::new(scalar.into()) })
}

/// Elementwise cast to `dtype`.
pub fn cast(a: &Tensor, dtype: DataType) -> Result<Tensor> {
    let shape = a.shape().to_vec();
    te::compute(shape, unique_name("cast"), |axes| a.at(axes).cast(dtype))
}

pub fn and(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(a, b, BinaryOp::And)
}

pub fn or(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(a, b, BinaryOp::Or)
}

pub fn xor(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(a, b, BinaryOp::Xor)
}

pub fn not(a: &Tensor) -> Result<Tensor> {
    unary(a, UnaryOp::Not)
}

fn same_shape(a: &Tensor, b: &Tensor) -> Result<()> {
    if a.shape() == b.shape() {
        Ok(())
    } else {
        Err(te::Error::Unsupported(format!("binary op requires equal shapes, got {:?} and {:?}", a.shape(), b.shape())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_tensor(shape: [usize; 2]) -> Tensor {
        te::placeholder(shape, DataType::Float32, unique_name("test")).unwrap()
    }

    #[test]
    fn binary_builds_elementwise_tensor() {
        let a = f32_tensor([2, 3]);
        let b = f32_tensor([2, 3]);
        let c = binary(&a, &b, BinaryOp::Add).unwrap();
        assert_eq!(c.shape(), &[2, 3]);
        assert_eq!(c.dtype().unwrap(), DataType::Float32);
    }

    #[test]
    fn binary_scalar_and_cmp_build_tensors() {
        let a = f32_tensor([2, 3]);
        let c = binary_scalar_rhs(&a, 2.0f32, BinaryOp::Mul).unwrap();
        assert_eq!(c.shape(), &[2, 3]);

        let mask = cmp_scalar(&a, 0.0f32, CmpOp::Gt).unwrap();
        assert_eq!(mask.dtype().unwrap(), DataType::Bool);
    }

    #[test]
    fn cast_and_logical_ops_build_tensors() {
        let a = f32_tensor([2, 3]);
        let b = f32_tensor([2, 3]);
        let mask_a = cmp_scalar(&a, 0.0f32, CmpOp::Gt).unwrap();
        let mask_b = cmp_scalar(&b, 0.0f32, CmpOp::Lt).unwrap();

        let combined = and(&mask_a, &mask_b).unwrap();
        assert_eq!(combined.dtype().unwrap(), DataType::Bool);
        assert_eq!(not(&combined).unwrap().dtype().unwrap(), DataType::Bool);
        assert_eq!(cast(&a, DataType::Int32).unwrap().dtype().unwrap(), DataType::Int32);
    }

    #[test]
    fn binary_rejects_shape_mismatch() {
        let a = f32_tensor([2, 3]);
        let b = f32_tensor([2, 2]);
        assert!(matches!(binary(&a, &b, BinaryOp::Add), Err(te::Error::Unsupported(_))));
    }
}
