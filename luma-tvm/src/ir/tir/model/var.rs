use std::sync::Arc;

use crate::ir::{
    VarType,
    tir::{DType, Expr, IterType, IterVar, Var},
};

impl Var {
    pub fn expr(&self) -> Expr {
        Expr::var(self)
    }

    pub fn int32(name: impl Into<Arc<str>>) -> Self {
        Var::new(name, DType::I32)
    }

    pub fn index(name: impl Into<Arc<str>>) -> Self {
        Var::new(name, VarType::Index)
    }

    pub fn float32(name: impl Into<Arc<str>>) -> Self {
        Var::new(name, DType::F32)
    }
}

impl IterVar {
    pub fn spatial(name: impl Into<Arc<str>>, len: usize) -> Self {
        let var = Var::index(name);
        Self { var, len, iter_type: IterType::Spatial }
    }

    pub fn reduce(name: impl Into<Arc<str>>, len: usize) -> Self {
        let var = Var::index(name);
        Self { var, len, iter_type: IterType::Reduce }
    }
}
