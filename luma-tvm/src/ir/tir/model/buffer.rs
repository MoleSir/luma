use std::sync::Arc;

use luma_tensor::Shape;

use super::BufferId;
use crate::ir::TensorType;
use crate::ir::tir::BufferKind;
use crate::ir::tir::{Buffer, DType, Error, Expr, Result, Stmt, StoreStmt};

impl Buffer {
    pub fn new(name: impl Into<Arc<str>>, shape: impl Into<Shape>, dtype: DType, kind: BufferKind) -> Self {
        Self { id: BufferId::new(), name: name.into(), ty: TensorType::new(shape, dtype), kind }
    }

    pub fn new_param(name: impl Into<Arc<str>>, shape: impl Into<Shape>, dtype: DType) -> Self {
        Buffer::new(name, shape, dtype, BufferKind::Param)
    }

    pub fn new_local(name: impl Into<Arc<str>>, shape: impl Into<Shape>, dtype: DType) -> Self {
        Buffer::new(name, shape, dtype, BufferKind::Local)
    }

    pub fn new_shared(name: impl Into<Arc<str>>, shape: impl Into<Shape>, dtype: DType) -> Self {
        Buffer::new(name, shape, dtype, BufferKind::Shared)
    }

    pub fn shape(&self) -> &Shape {
        &self.ty.shape
    }

    pub fn dtype(&self) -> DType {
        self.ty.dtype
    }

    pub fn rank(&self) -> usize {
        self.ty.rank()
    }

    pub fn load(&self, indices: impl IntoIterator<Item = impl Into<Expr>>) -> Expr {
        Expr::BufferLoad { buffer: self.id, indices: indices.into_iter().map(Into::into).collect() }
    }

    pub fn store(&self, indices: impl IntoIterator<Item = impl Into<Expr>>, value: impl Into<Expr>) -> Stmt {
        Stmt::Store(StoreStmt { buffer: self.id, indices: indices.into_iter().map(Into::into).collect(), value: value.into() })
    }

    // 给 N 维度的 Buffer 传入 N 个 Expr 作为索引，返回对应的全局索引
    pub fn linearize(&self, indices: &[Expr]) -> Result<Expr> {
        if indices.len() != self.ty.shape.rank() {
            return Err(Error::IndexCountMismatch { buffer: self.name.to_string(), expected: self.ty.shape.rank(), got: indices.len() });
        }
        let mut offset = Expr::index(0);
        for (index, &stride) in indices.iter().zip(self.ty.shape.dims()) {
            offset = offset + Expr::index(stride) * index;
        }
        Ok(offset)
    }
}
