use crate::ir::te::{self, Result, Tensor};
use crate::ir::tir::DataType;

pub fn matmul(m: usize, n: usize, k: usize, dtype: DataType) -> Result<Tensor> {
    let a = te::placeholder([m, k], dtype, "A")?;
    let b = te::placeholder([k, n], dtype, "B")?;
    let iter_k = te::reduce_axis("k", k);
    let k = &iter_k.var;
    te::compute([m, n], "C", |axes| {
        let i = &axes[0];
        let j = &axes[1];
        te::sum(a.at([i, k]) * b.at([k, j]), iter_k.clone())
    })
}
