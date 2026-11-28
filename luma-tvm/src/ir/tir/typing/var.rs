use crate::ir::tir::{DataType, Expr, IterType, IterVar, Var};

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

    pub fn index(name: impl Into<String>) -> Self {
        Var::new(name, DataType::Index)
    }

    pub fn float32(name: impl Into<String>) -> Self {
        Var::new(name, DataType::Float32)
    }
}

impl IterVar {
    pub fn spatial(name: impl Into<String>, len: usize) -> Self {
        let var = Var::index(name);
        Self { var, len, iter_type: IterType::Spatial }
    }

    pub fn reduce(name: impl Into<String>, len: usize) -> Self {
        let var = Var::index(name);
        Self { var, len, iter_type: IterType::Reduce }
    }
}
