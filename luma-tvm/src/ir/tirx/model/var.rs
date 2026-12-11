use super::Expr;
use crate::ir::{DType, VarType};
use std::{
    fmt::Display,
    hash::{Hash, Hasher},
    ops::Deref,
    sync::Arc,
};

#[derive(Clone, Debug)]
pub struct VarImpl {
    pub name: String,
    pub vtype: VarType,
}

#[derive(Clone, Debug)]
pub struct Var(pub(crate) Arc<VarImpl>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IterType {
    // An axis that identifies an output/data-parallel coordinate.
    Spatial,
    // An axis whose iterations contribute to a reduction.
    Reduce,
}

#[derive(Clone, Debug, PartialEq)]
pub struct IterVar {
    // The Block-local logical variable, e.g. vi, vj, or vk.
    pub var: Var,

    // The logical domain of this axis, e.g. [0, 128).
    pub len: usize,

    // The semantic role of this axis.
    pub iter_type: IterType,
}

impl Var {
    pub fn new(name: impl Into<String>, vtype: impl Into<VarType>) -> Self {
        let name = name.into();
        let vtype = vtype.into();
        Self(Arc::new(VarImpl { name, vtype }))
    }

    pub fn expr(&self) -> Expr {
        Expr::var(self)
    }

    pub fn int32(name: impl Into<String>) -> Self {
        Var::new(name, DType::I32)
    }

    pub fn index(name: impl Into<String>) -> Self {
        Var::new(name, VarType::Index)
    }

    pub fn float32(name: impl Into<String>) -> Self {
        Var::new(name, DType::F32)
    }
}

impl IterVar {
    pub fn new(name: impl Into<String>, kind: IterType, len: usize) -> Self {
        let var = Var::index(name);
        Self { var, len, iter_type: kind }
    }

    pub fn spatial(name: impl Into<String>, len: usize) -> Self {
        let var = Var::index(name);
        Self { var, len, iter_type: IterType::Spatial }
    }

    pub fn reduce(name: impl Into<String>, len: usize) -> Self {
        let var = Var::index(name);
        Self { var, len, iter_type: IterType::Reduce }
    }
}

impl PartialEq for Var {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Var {}

impl Hash for Var {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let ptr = Arc::as_ptr(&self.0);
        ptr.hash(state)
    }
}

impl Deref for Var {
    type Target = VarImpl;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Display for Var {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name)
    }
}
