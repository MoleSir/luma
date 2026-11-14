use crate::tir::{DataType, Expr, IterType, IterVar, Var, VarId};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_VAR_ID: AtomicU64 = AtomicU64::new(0);

impl VarId {
    pub fn new() -> Self {
        VarId(NEXT_VAR_ID.fetch_add(1, Ordering::Relaxed))
    }
}

impl Default for VarId {
    fn default() -> Self {
        Self::new()
    }
}

impl Var {
    pub fn expr(&self) -> Expr {
        Expr::var(self)
    }

    pub fn int32(name: impl Into<String>) -> Self {
        Var::new(name, DataType::Int32)
    }

    pub fn int64(name: impl Into<String>) -> Self {
        Var::new(name, DataType::Int64)
    }

    pub fn float32(name: impl Into<String>) -> Self {
        Var::new(name, DataType::Float32)
    }
}

impl IterVar {
    pub fn spatial(name: impl Into<String>, len: usize) -> Self {
        let var = Var::int64(name);
        Self { var, len, iter_type: IterType::Spatial }
    }

    pub fn reduce(name: impl Into<String>, len: usize) -> Self {
        let var = Var::int64(name);
        Self { var, len, iter_type: IterType::Reduce }
    }
}
