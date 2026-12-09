use crate::ir::tirx::{Var, schedule::arena};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// Handle to an `arena::Stmt::Block` node.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BlockRef {
    /// 指向 graph.nodes 中的位置（一定是一个 BlockStmt）
    pub(super) id: arena::NodeId,
    /// block 的名称
    pub(super) name: Arc<str>,
}

impl BlockRef {
    pub(super) fn new(id: arena::NodeId, name: impl Into<Arc<str>>) -> Self {
        Self { id, name: name.into() }
    }

    pub fn name(&self) -> &str {
        self.name.as_ref()
    }

    pub fn id(&self) -> arena::NodeId {
        self.id
    }
}

/// Handle to an `arena::Stmt::For` node (`ForStmt`). Identity is the arena node id.
#[derive(Clone, Debug)]
pub struct LoopRef {
    /// 指向 graph.nodes 中的位置（一定是一个 ForStmt）
    pub(super) id: arena::NodeId,
    /// 循环变量
    pub(super) var: Var,
}

impl LoopRef {
    pub(super) fn new(id: arena::NodeId, var: Var) -> Self {
        Self { id, var }
    }

    pub fn var(&self) -> &Var {
        &self.var
    }

    pub fn name(&self) -> &str {
        self.var.name.as_ref()
    }

    pub fn id(&self) -> arena::NodeId {
        self.id
    }
}

impl PartialEq for LoopRef {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for LoopRef {}

impl Hash for LoopRef {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}
