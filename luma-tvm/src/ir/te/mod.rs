mod typing;
use std::rc::Rc;
pub use typing::*;
mod error;
pub use error::*;
mod lower;
use crate::ir::tir::{DataType, IterType, IterVar, Var};
pub use lower::*;
pub mod ops;
pub use ops::{binary, binary_scalar_lhs, binary_scalar_rhs, cmp, cmp_scalar, matmul, matmul_kernel, reduce, unary, xor};

pub fn placeholder(shape: impl Into<Vec<usize>>, dtype: DataType, name: impl Into<String>) -> Result<Tensor> {
    let node =
        TensorNode { id: TensorId::new(), name: name.into(), shape: shape.into(), op: TensorOp::Placeholder(PlaceholderOp { dtype }) };
    Ok(Tensor { node: Rc::new(node) })
}

pub fn compute<F>(shape: impl Into<Vec<usize>>, name: impl Into<String>, f: F) -> Result<Tensor>
where
    F: FnOnce(&[Var]) -> Expr,
{
    let shape = shape.into();

    // 为每个 dims 生成一个 IterVar
    let iter_vars: Vec<IterVar> = shape.iter().enumerate().map(|(i, &len)| IterVar::spatial(format!("iter{}", i), len)).collect();
    let vars: Vec<Var> = iter_vars.iter().map(|iter_var| iter_var.var.clone()).collect();

    // 传入 F 获得表达式
    let expr = f(&vars);

    // inputs / reduce_axes / dtype 都从 body 推导，ComputeOp 只保存计算信息
    let node = TensorNode {
        id: TensorId::new(),
        name: name.into(),
        shape,
        op: TensorOp::Compute(ComputeOp { spatial_axes: iter_vars, body: expr }),
    };

    Ok(Tensor { node: Rc::new(node) })
}

pub fn reduce_axis(name: impl Into<String>, len: usize) -> IterVar {
    IterVar { var: Var::index(name), len, iter_type: IterType::Reduce }
}

pub fn sum(value: impl Into<Expr>, axis: IterVar) -> Expr {
    let value = value.into();
    Expr::Reduce { kind: ReduceKind::Sum, value: Box::new(value), axis }
}

pub fn max(value: impl Into<Expr>, axis: IterVar) -> Expr {
    let value = value.into();
    Expr::Reduce { kind: ReduceKind::Max, value: Box::new(value), axis }
}

pub fn min(value: impl Into<Expr>, axis: IterVar) -> Expr {
    let value = value.into();
    Expr::Reduce { kind: ReduceKind::Min, value: Box::new(value), axis }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{te, tir::IterType};

    fn gemm() -> (Tensor, Tensor, Tensor) {
        let a = te::placeholder(vec![4, 4], DataType::Float32, "A").unwrap();
        let b = te::placeholder(vec![4, 4], DataType::Float32, "B").unwrap();
        let k = te::reduce_axis("k", 4);
        let c = te::compute(vec![4, 4], "C", |axes| {
            let i = &axes[0];
            let j = &axes[1];
            let kv = &k.var;
            te::sum(a.at([i, kv]) * b.at([kv, j]), k.clone())
        })
        .unwrap();
        (a, b, c)
    }

    #[test]
    fn tensor_metadata() {
        let (a, _, c) = gemm();
        assert_eq!(a.name(), "A");
        assert_eq!(a.shape(), &[4, 4]);
        assert_eq!(a.dtype().unwrap(), DataType::Float32);
        assert_eq!(c.name(), "C");
        assert_eq!(c.shape(), &[4, 4]);
        assert_eq!(c.dtype().unwrap(), DataType::Float32);
        assert_ne!(a.id(), c.id());
    }

    #[test]
    fn compute_graph_is_derived_from_body() {
        let (a, b, c) = gemm();
        let compute = match c.op() {
            TensorOp::Compute(compute) => compute,
            TensorOp::Placeholder(_) => panic!("expected compute tensor"),
        };

        assert_eq!(compute.spatial_axes.len(), 2);

        let inputs = compute.body.collect_inputs();
        assert_eq!(inputs.len(), 2);
        assert!(inputs.contains(&a));
        assert!(inputs.contains(&b));

        let reduce_axes = compute.body.collect_reduce_axes();
        assert_eq!(reduce_axes.len(), 1);
        assert_eq!(reduce_axes[0].iter_type, IterType::Reduce);
    }

    #[test]
    fn expression_dtype() {
        let (a, b, _) = gemm();
        let expr = a.at([0usize, 0usize]) * b.at([0usize, 0usize]);
        assert_eq!(expr.dtype().unwrap(), DataType::Float32);
        assert_eq!((expr.clone() + 1.0f32).dtype().unwrap(), DataType::Float32);
    }

    #[test]
    fn vars_and_literals_carry_their_dtype() {
        let i = Var::index("i");
        let i_expr: Expr = (&i).into();
        assert_eq!(i_expr.dtype().unwrap(), DataType::Index);

        let f = Var::float32("f");
        let f_expr: Expr = (&f).into();
        assert_eq!(f_expr.dtype().unwrap(), DataType::Float32);

        let index_imm: Expr = 1usize.into();
        assert_eq!(index_imm.dtype().unwrap(), DataType::Index);

        let i64_imm: Expr = 1i64.into();
        assert_eq!(i64_imm.dtype().unwrap(), DataType::Int64);

        let int_imm: Expr = 1i32.into();
        assert_eq!(int_imm.dtype().unwrap(), DataType::Int32);

        let float_imm: Expr = 1.0f32.into();
        assert_eq!(float_imm.dtype().unwrap(), DataType::Float32);
    }

    #[test]
    fn dtype_mismatch_is_reported() {
        let (a, _, _) = gemm();
        let expr = a.at([0usize, 0usize]) + 1i64;
        assert!(matches!(expr.dtype(), Err(Error::DTypeMismatch { .. })));
    }
}
