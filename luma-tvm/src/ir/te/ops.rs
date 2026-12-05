use std::sync::atomic::{AtomicUsize, Ordering};

use crate::ir::te::{self, Expr, ReduceKind, Result, Tensor};
use crate::ir::{BinaryOp, CmpOp, DataType, UnaryOp};

static NEXT_NAME: AtomicUsize = AtomicUsize::new(0);

fn unique_name(prefix: &str) -> String {
    format!("{prefix}_{}", NEXT_NAME.fetch_add(1, Ordering::Relaxed))
}

pub fn matmul_kernel(m: usize, n: usize, k: usize, dtype: DataType) -> Result<Tensor> {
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

/// Batched matrix multiplication.
///
/// The last two dimensions are `[m, k]` and `[k, n]`; all leading batch
/// dimensions must match exactly.
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let a_shape = a.shape();
    let b_shape = b.shape();
    let rank = a_shape.len();
    if rank < 2 || b_shape.len() != rank {
        return Err(te::Error::Unsupported(format!("matmul requires equal ranks >= 2, got {:?} and {:?}", a_shape, b_shape)));
    }

    let (m, k) = (a_shape[rank - 2], a_shape[rank - 1]);
    let (k2, n) = (b_shape[rank - 2], b_shape[rank - 1]);
    if k != k2 || a_shape[..rank - 2] != b_shape[..rank - 2] {
        return Err(te::Error::Unsupported(format!(
            "matmul requires matching batch dims and inner dim, got {:?} and {:?}",
            a_shape, b_shape
        )));
    }
    if a.dtype()? != b.dtype()? {
        return Err(te::Error::DTypeMismatch { lhs: a.dtype()?, rhs: b.dtype()? });
    }

    let mut out_shape = a_shape[..rank - 2].to_vec();
    out_shape.push(m);
    out_shape.push(n);

    let reduce = te::reduce_axis(unique_name("k"), k);
    let kvar = &reduce.var;
    te::compute(out_shape, unique_name("matmul"), |axes| {
        let batch_axes = &axes[..rank - 2];
        let i = &axes[rank - 2];
        let j = &axes[rank - 1];

        let mut a_indices: Vec<Expr> = batch_axes.iter().map(Expr::from).collect();
        a_indices.push(Expr::from(i));
        a_indices.push(Expr::from(kvar));

        let mut b_indices: Vec<Expr> = batch_axes.iter().map(Expr::from).collect();
        b_indices.push(Expr::from(kvar));
        b_indices.push(Expr::from(j));

        te::sum(a.at(a_indices) * b.at(b_indices), reduce.clone())
    })
}

/// Reduce one axis with Sum/Max/Min.
pub fn reduce(a: &Tensor, kind: ReduceKind, axis: usize, keepdim: bool) -> Result<Tensor> {
    let input_shape = a.shape();
    if axis >= input_shape.len() {
        return Err(te::Error::InvalidReduceAxis(format!("{axis} for rank {}", input_shape.len())));
    }

    let mut out_shape = input_shape.to_vec();
    if keepdim {
        out_shape[axis] = 1;
    } else {
        out_shape.remove(axis);
    }

    let reduce = te::reduce_axis(unique_name("reduce"), input_shape[axis]);
    let reduce_var = &reduce.var;

    te::compute(out_shape, unique_name("reduce"), |axes| {
        let mut indices = Vec::with_capacity(input_shape.len());
        let mut out_axis = 0;
        for input_axis in 0..input_shape.len() {
            if input_axis == axis {
                indices.push(Expr::from(reduce_var));
            } else {
                indices.push(Expr::from(&axes[out_axis]));
                out_axis += 1;
            }
        }

        Expr::Reduce { kind, value: Box::new(a.at(indices)), axis: reduce.clone() }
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

    #[test]
    fn matmul_and_reduce_build_tensors() {
        let a = te::placeholder([2, 3], DataType::Float32, unique_name("a")).unwrap();
        let b = te::placeholder([3, 4], DataType::Float32, unique_name("b")).unwrap();

        let c = matmul(&a, &b).unwrap();
        assert_eq!(c.shape(), &[2, 4]);
        assert_eq!(c.dtype().unwrap(), DataType::Float32);

        let reduced = reduce(&c, ReduceKind::Sum, 1, false).unwrap();
        assert_eq!(reduced.shape(), &[2]);

        let keepdim = reduce(&c, ReduceKind::Max, 1, true).unwrap();
        assert_eq!(keepdim.shape(), &[2, 1]);
    }

    #[test]
    fn batched_matmul_builds_tensor() {
        let a = te::placeholder([2, 3, 4], DataType::Float32, unique_name("a")).unwrap();
        let b = te::placeholder([2, 4, 5], DataType::Float32, unique_name("b")).unwrap();

        let c = matmul(&a, &b).unwrap();
        assert_eq!(c.shape(), &[2, 3, 5]);
        assert_eq!(c.dtype().unwrap(), DataType::Float32);
    }
}
