use std::sync::atomic::{AtomicUsize, Ordering};

use crate::ir::te::{self, Expr, ReduceKind, Result, Tensor};
use crate::ir::tir::Var;
use crate::ir::{BinaryOp, CmpOp, DataType, FloatUnaryOp, UnaryOp};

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

/// Reshape preserving row-major element order.
pub fn reshape(a: &Tensor, shape: impl Into<Vec<usize>>) -> Result<Tensor> {
    let out_shape = shape.into();
    let in_numel = a.shape().iter().product::<usize>();
    let out_numel = out_shape.iter().product::<usize>();
    if in_numel != out_numel {
        return Err(te::Error::Unsupported(format!("reshape cannot change element count: {:?} -> {:?}", a.shape(), out_shape)));
    }

    let map_shape = out_shape.clone();
    copy(a, out_shape, "reshape", |out_axes| {
        let mut flat = Expr::from(0usize);
        let mut stride = 1usize;
        for axis in (0..out_axes.len()).rev() {
            flat = flat + Expr::from(&out_axes[axis]) * Expr::from(stride);
            stride *= map_shape[axis];
        }

        let mut remaining = flat;
        let mut indices = vec![Expr::from(0usize); a.shape().len()];
        for axis in (0..a.shape().len()).rev() {
            let dim = a.shape()[axis];
            indices[axis] = te::floormod(remaining.clone(), dim);
            remaining = te::floordiv(remaining, dim);
        }
        indices
    })
}

/// Swap two axes.
pub fn transpose(a: &Tensor, d1: usize, d2: usize) -> Result<Tensor> {
    let rank = a.shape().len();
    if d1 >= rank || d2 >= rank {
        return Err(te::Error::Unsupported(format!("transpose axes {d1}, {d2} out of range for rank {rank}")));
    }
    let mut out_shape = a.shape().to_vec();
    out_shape.swap(d1, d2);
    copy(a, out_shape, "transpose", |out_axes| {
        let mut indices: Vec<Expr> = out_axes.iter().map(Expr::from).collect();
        indices.swap(d1, d2);
        indices
    })
}

/// Permute all axes.
pub fn permute(a: &Tensor, dims: &[usize]) -> Result<Tensor> {
    let rank = a.shape().len();
    let mut seen = vec![false; rank];
    if dims.len() != rank || dims.iter().any(|&dim| dim >= rank || std::mem::replace(&mut seen[dim], true)) {
        return Err(te::Error::Unsupported(format!("invalid permute {dims:?} for rank {rank}")));
    }

    let out_shape: Vec<usize> = dims.iter().map(|&dim| a.shape()[dim]).collect();
    let mut out_pos = vec![0usize; rank];
    for (out_axis, &in_axis) in dims.iter().enumerate() {
        out_pos[in_axis] = out_axis;
    }

    copy(a, out_shape, "permute", |out_axes| out_pos.iter().map(|&pos| Expr::from(&out_axes[pos])).collect())
}

/// Broadcast a tensor to `shape`, right-aligning dimensions.
pub fn broadcast(a: &Tensor, shape: impl Into<Vec<usize>>) -> Result<Tensor> {
    let out_shape = shape.into();
    let in_shape = a.shape();
    if out_shape.len() < in_shape.len() {
        return Err(te::Error::Unsupported(format!("cannot broadcast {:?} to {:?}", in_shape, out_shape)));
    }

    let offset = out_shape.len() - in_shape.len();
    for (i, &dim) in in_shape.iter().enumerate() {
        let out_dim = out_shape[offset + i];
        if dim != 1 && dim != out_dim {
            return Err(te::Error::Unsupported(format!("cannot broadcast {:?} to {:?}", in_shape, out_shape)));
        }
    }

    copy(a, out_shape, "broadcast", |out_axes| {
        in_shape
            .iter()
            .enumerate()
            .map(|(i, &dim)| if dim == 1 { Expr::from(0usize) } else { Expr::from(&out_axes[offset + i]) })
            .collect()
    })
}

/// Remove a size-one dimension.
pub fn squeeze(a: &Tensor, dim: usize) -> Result<Tensor> {
    let in_shape = a.shape();
    if dim >= in_shape.len() || in_shape[dim] != 1 {
        return Err(te::Error::Unsupported(format!("cannot squeeze dim {dim} of {:?}", in_shape)));
    }
    let mut out_shape = in_shape.to_vec();
    out_shape.remove(dim);

    copy(a, out_shape, "squeeze", |out_axes| {
        let mut indices = Vec::with_capacity(in_shape.len());
        for axis in 0..in_shape.len() {
            if axis == dim {
                indices.push(Expr::from(0usize));
            } else if axis < dim {
                indices.push(Expr::from(&out_axes[axis]));
            } else {
                indices.push(Expr::from(&out_axes[axis - 1]));
            }
        }
        indices
    })
}

/// Insert a size-one dimension.
pub fn unsqueeze(a: &Tensor, dim: usize) -> Result<Tensor> {
    let in_shape = a.shape();
    if dim > in_shape.len() {
        return Err(te::Error::Unsupported(format!("cannot unsqueeze dim {dim} of {:?}", in_shape)));
    }
    let mut out_shape = in_shape.to_vec();
    out_shape.insert(dim, 1);

    copy(a, out_shape, "unsqueeze", |out_axes| {
        (0..in_shape.len())
            .map(|axis| if axis < dim { Expr::from(&out_axes[axis]) } else { Expr::from(&out_axes[axis + 1]) })
            .collect()
    })
}

fn copy<F>(a: &Tensor, out_shape: Vec<usize>, name: &str, map: F) -> Result<Tensor>
where
    F: FnOnce(&[Var]) -> Vec<Expr>,
{
    te::compute(out_shape, unique_name(name), |out_axes| a.at(map(out_axes)))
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

/// Elementwise float unary op.
pub fn float_unary(a: &Tensor, op: FloatUnaryOp) -> Result<Tensor> {
    let dtype = a.dtype()?;
    if !matches!(dtype, DataType::Float16 | DataType::Float32) {
        return Err(te::Error::Unsupported(format!("float unary requires a float input, got {dtype}")));
    }
    unary(a, UnaryOp::Float(op))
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
    fn float_unary_builds_tensor() {
        let a = f32_tensor([2, 3]);
        let relu = float_unary(&a, FloatUnaryOp::Relu).unwrap();
        assert_eq!(relu.shape(), &[2, 3]);
        assert_eq!(relu.dtype().unwrap(), DataType::Float32);

        let i = te::placeholder([2, 3], DataType::Int32, unique_name("int")).unwrap();
        assert!(matches!(float_unary(&i, FloatUnaryOp::Relu), Err(te::Error::Unsupported(_))));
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

    #[test]
    fn view_ops_build_tensors() {
        let a = te::placeholder([2, 3], DataType::Float32, unique_name("a")).unwrap();
        assert_eq!(reshape(&a, [3, 2]).unwrap().shape(), &[3, 2]);
        assert_eq!(transpose(&a, 0, 1).unwrap().shape(), &[3, 2]);
        assert_eq!(permute(&a, &[1, 0]).unwrap().shape(), &[3, 2]);

        let bias = te::placeholder([3], DataType::Float32, unique_name("bias")).unwrap();
        assert_eq!(broadcast(&bias, [2, 3]).unwrap().shape(), &[2, 3]);
        assert_eq!(unsqueeze(&bias, 0).unwrap().shape(), &[1, 3]);

        let singleton = te::placeholder([1, 3], DataType::Float32, unique_name("singleton")).unwrap();
        assert_eq!(squeeze(&singleton, 0).unwrap().shape(), &[3]);
    }
}
