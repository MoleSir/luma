use super::BufferId;
use crate::tir::{Buffer, DataType, Expr, Stmt, StoreStmt, TirError, TirResult};

impl Buffer {
    pub fn new(name: impl Into<String>, shape: impl IntoIterator<Item = usize>, dtype: DataType) -> Self {
        Self { id: BufferId::new(), name: name.into(), shape: shape.into_iter().collect(), dtype }
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn load(&self, indices: impl IntoIterator<Item = impl Into<Expr>>) -> Expr {
        Expr::BufferLoad { buffer: self.id, indices: indices.into_iter().map(Into::into).collect() }
    }

    pub fn store(&self, indices: impl IntoIterator<Item = impl Into<Expr>>, value: impl Into<Expr>) -> Stmt {
        Stmt::Store(StoreStmt { buffer: self.id, indices: indices.into_iter().map(Into::into).collect(), value: value.into() })
    }

    // 给 N 维度的 Buffer 传入 N 个 Expr 作为索引，返回对应的全局索引
    pub fn linearize(&self, indices: &[Expr]) -> TirResult<Expr> {
        if indices.len() != self.shape.len() {
            return Err(TirError::IndexCountMismatch { buffer: self.name.clone(), expected: self.shape.len(), got: indices.len() });
        }
        let mut offset = Expr::int64(0);
        for (index, &stride) in indices.iter().zip(&self.shape) {
            offset = offset + Expr::int64(stride as i64) * index;
        }
        Ok(offset)
    }
}
