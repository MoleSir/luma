use crate::ir::tir;
use crate::ir::tir::{Buffer, BufferId, Error, Expr, ForKind, IterVar, LoopRef, Result, Var, VarId};
use std::collections::HashMap;
use std::sync::Arc;

/// Arena node index.
///
/// Unlike the other ids this is not allocated from a global counter: it must
/// equal the index of the node in the arena's table, so the arena creates it
/// via [`NodeId::from_index`]. This is a schedule implementation detail.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub(crate) usize);

impl NodeId {
    pub(crate) fn from_index(index: usize) -> Self {
        Self(index)
    }
}

impl std::fmt::Display for NodeId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Clone, Debug)]
pub struct ForStmt {
    pub kind: ForKind,
    pub var: Var,
    pub len: usize,
    pub body: NodeId,
}

#[derive(Clone, Debug)]
pub struct BlockStmt {
    pub iter_values: Vec<Expr>,
    pub predicate: Expr,
    pub block: Block,
}

#[derive(Clone, Debug)]
pub struct StoreStmt {
    pub buffer: BufferId,
    pub indices: Vec<Expr>,
    pub value: Expr,
}

/// Flattened `crate::ir::tir::Stmt`: statement children are node ids.
#[derive(Clone, Debug)]
pub enum Stmt {
    Seq(Vec<NodeId>),
    For(ForStmt),
    Block(BlockStmt),
    Store(StoreStmt),
    Evaluate(Expr),
}

/// Flattened `crate::ir::tir::Block`: `body` and `init` are node ids.
#[derive(Clone, Debug)]
pub struct Block {
    pub name: Arc<str>,
    pub iter_vars: Vec<IterVar>,
    pub body: NodeId,
    pub init: Option<NodeId>,
    pub alloc_buffers: Vec<Buffer>,
}

/// Node 是一个 Stmt + 其父 Stmt id（在 Graph.nodes 数组的位置）
#[derive(Clone, Debug)]
pub struct Node {
    pub(crate) parent: Option<NodeId>,
    pub(crate) stmt: Stmt,
}

impl Node {
    #[allow(unused)]
    pub fn parent(&self) -> Option<NodeId> {
        self.parent
    }

    pub fn stmt(&self) -> &Stmt {
        &self.stmt
    }
}

#[derive(Clone, Debug)]
pub struct Graph {
    /// `None` marks a node consumed by `split`/`fuse`. Ids are never reused,
    /// so a stale `LoopRef` resolves to `None` and reports `LoopNotFound`
    /// instead of silently aliasing a new node.
    pub(crate) nodes: Vec<Option<Node>>,
    pub(crate) root: NodeId,
}

impl Graph {
    pub fn from_tir(stmt: tir::Stmt) -> Result<Self> {
        let mut nodes = Vec::new();
        let root = tir_to_arena(stmt, None, &mut nodes)?;
        Ok(Self { nodes, root })
    }

    pub fn to_tir(self) -> Result<tir::Stmt> {
        let mut nodes = self.nodes;
        let id = self.root;
        arena_to_tir(&mut nodes, id)
    }

    /// 找到 Graph 中的 BlockStmt 中 block.name == name 的这个 Stmt 的 NodeId
    pub fn find_block(&self, name: &str) -> Result<NodeId> {
        find_block(self, self.root, name).ok_or_else(|| Error::BlockNotFound(name.to_string()))
    }

    pub fn node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(id.0)?.as_ref()
    }

    pub(crate) fn node_mut(&mut self, id: NodeId) -> Option<&mut Node> {
        self.nodes.get_mut(id.0)?.as_mut()
    }

    /// Allocate a detached node (`parent == None`).
    pub(crate) fn alloc_node(&mut self, stmt: Stmt) -> NodeId {
        let id = NodeId::from_index(self.nodes.len());
        self.nodes.push(Some(Node { parent: None, stmt }));
        id
    }

    /// 将 id 从 nodes 数组删除
    pub(crate) fn tombstone(&mut self, id: NodeId) -> Option<Node> {
        self.nodes.get_mut(id.0)?.take()
    }

    /// 收集 node 之前所有的 For 父结点
    pub(crate) fn for_ancestors(&self, node: NodeId) -> Vec<LoopRef> {
        let mut loops = Vec::new();
        let mut current = self.node(node).and_then(|node| node.parent);
        // tree 的反向遍历，从根 -> root
        while let Some(id) = current {
            let Some(node) = self.node(id) else {
                break;
            };
            if let Stmt::For(for_) = &node.stmt {
                loops.push(LoopRef::new(id, for_.var.clone()));
            }
            current = node.parent;
        }
        loops.reverse();
        loops
    }

    /// 将 node id 以及其所有 child 结点的 var 替换为 Expr
    pub(crate) fn substitute(&mut self, id: NodeId, map: &HashMap<VarId, Expr>) -> Result<()> {
        let mut children = Vec::new();

        let node = self.node_mut(id).ok_or_else(|| Error::MalformedIr(format!("node {id} is missing")))?;

        match &mut node.stmt {
            Stmt::Seq(ids) => children = ids.clone(),
            Stmt::For(for_) => children.push(for_.body),
            Stmt::Block(br) => {
                br.iter_values = br.iter_values.iter().map(|expr| expr.substitute(map)).collect();
                br.predicate = br.predicate.substitute(map);
                children.push(br.block.body);
                if let Some(init) = br.block.init {
                    children.push(init);
                }
            }
            Stmt::Store(store) => {
                store.indices = store.indices.iter().map(|expr| expr.substitute(map)).collect();
                store.value = store.value.substitute(map);
            }
            Stmt::Evaluate(expr) => {
                *expr = expr.substitute(map);
            }
        }

        for child in children {
            self.substitute(child, map)?;
        }
        Ok(())
    }

    /// From: [parent] -> [old]
    /// To:   [parent] -> [new]
    pub(crate) fn replace_child_or_root(&mut self, parent: Option<NodeId>, old: NodeId, new: NodeId) -> Result<()> {
        match parent {
            Some(parent_id) => {
                // parent -> old
                let parent_node =
                    self.node_mut(parent_id).ok_or_else(|| Error::MalformedIr(format!("parent node {parent_id} is missing")))?;

                // 在 parent 的结构中找到 old，因为不确定 parent 是什么 Stmt
                match &mut parent_node.stmt {
                    Stmt::Seq(children) => {
                        let slot = children
                            .iter_mut()
                            .find(|child| **child == old)
                            .ok_or_else(|| Error::MalformedIr(format!("node {old} is not a child of {parent_id}")))?;
                        *slot = new;
                    }
                    Stmt::For(for_) => {
                        if for_.body != old {
                            Err(Error::MalformedIr(format!("node {old} is not the body of loop {parent_id}")))?;
                        }
                        for_.body = new;
                    }
                    Stmt::Block(br) => {
                        if br.block.body == old {
                            br.block.body = new;
                        } else if br.block.init == Some(old) {
                            br.block.init = Some(new);
                        } else {
                            Err(Error::MalformedIr(format!("node {old} is not a child of block statement {parent_id}")))?;
                        }
                    }
                    // 不可能有 child node
                    Stmt::Store(_) | Stmt::Evaluate(_) => {
                        Err(Error::MalformedIr(format!("node {parent_id} cannot have children")))?;
                    }
                }
            }
            // old 没有 parent，一定是 root！
            None => {
                if self.root != old {
                    Err(Error::MalformedIr(format!("node {old} is not the root")))?;
                }
                // old 是原来的 root，没有 parent，直接将 new 设置为 root
                self.root = new;
            }
        }

        let new_node = self.node_mut(new).ok_or_else(|| Error::MalformedIr(format!("replacement node {new} is missing")))?;
        new_node.parent = parent;
        Ok(())
    }

    /// 将 child 结点的 parent 设置为 parent
    pub(crate) fn set_parent(&mut self, child: NodeId, parent: Option<NodeId>) -> Result<()> {
        let node = self.node_mut(child).ok_or_else(|| Error::MalformedIr(format!("node {child} is missing")))?;
        node.parent = parent;
        Ok(())
    }

    pub(crate) fn is_strict_ancestor(&self, ancestor: NodeId, node: NodeId) -> bool {
        let mut current = self.node(node).and_then(Node::parent);
        while let Some(id) = current {
            if id == ancestor {
                return true;
            }
            current = self.node(id).and_then(Node::parent);
        }
        false
    }

    /// Detach `id` from a `Seq` parent. Other parent kinds are rejected for now.
    pub(crate) fn detach(&mut self, id: NodeId) -> Result<()> {
        let parent = self.node(id).and_then(Node::parent).ok_or_else(|| Error::MalformedIr(format!("node {id} has no parent")))?;
        let parent_node = self.node_mut(parent).ok_or_else(|| Error::MalformedIr(format!("parent node {parent} is missing")))?;
        match &mut parent_node.stmt {
            Stmt::Seq(children) => {
                let position = children
                    .iter()
                    .position(|child| *child == id)
                    .ok_or_else(|| Error::MalformedIr(format!("node {id} is not a child of {parent}")))?;
                children.remove(position);
            }
            _ => {
                return Err(Error::Unsupported("detaching a node requires a Seq parent".to_string()));
            }
        }
        self.set_parent(id, None)?;
        Ok(())
    }

    /// Replace every `BufferLoad` of `from` with `to` in the subtree at `id`.
    pub(crate) fn replace_buffer_loads(&mut self, id: NodeId, from: BufferId, to: BufferId) -> Result<()> {
        let mut children = Vec::new();
        let node = self.node_mut(id).ok_or_else(|| Error::MalformedIr(format!("node {id} is missing")))?;
        match &mut node.stmt {
            Stmt::Seq(ids) => children = ids.clone(),
            Stmt::For(for_) => children.push(for_.body),
            Stmt::Block(br) => {
                for value in &mut br.iter_values {
                    replace_buffer_loads_in_expr(value, from, to);
                }
                replace_buffer_loads_in_expr(&mut br.predicate, from, to);
                children.push(br.block.body);
                if let Some(init) = br.block.init {
                    children.push(init);
                }
            }
            Stmt::Store(store) => {
                for index in &mut store.indices {
                    replace_buffer_loads_in_expr(index, from, to);
                }
                replace_buffer_loads_in_expr(&mut store.value, from, to);
            }
            Stmt::Evaluate(expr) => replace_buffer_loads_in_expr(expr, from, to),
        }

        for child in children {
            self.replace_buffer_loads(child, from, to)?;
        }
        Ok(())
    }
}

fn replace_buffer_loads_in_expr(expr: &mut Expr, from: BufferId, to: BufferId) {
    match expr {
        Expr::IntImm { .. } | Expr::FloatImm { .. } | Expr::Index(_) | Expr::BoolImm(_) | Expr::Var(_) => {}
        Expr::BufferLoad { buffer, indices } => {
            if *buffer == from {
                *buffer = to;
            }
            for index in indices {
                replace_buffer_loads_in_expr(index, from, to);
            }
        }
        Expr::Binary { lhs, rhs, .. } => {
            replace_buffer_loads_in_expr(lhs, from, to);
            replace_buffer_loads_in_expr(rhs, from, to);
        }
        Expr::Unary { value, .. } => replace_buffer_loads_in_expr(value, from, to),
        Expr::Cmp { lhs, rhs, .. } => {
            replace_buffer_loads_in_expr(lhs, from, to);
            replace_buffer_loads_in_expr(rhs, from, to);
        }
        Expr::Select { cond, true_value, false_value } => {
            replace_buffer_loads_in_expr(cond, from, to);
            replace_buffer_loads_in_expr(true_value, from, to);
            replace_buffer_loads_in_expr(false_value, from, to);
        }
        Expr::Cast { value, .. } => replace_buffer_loads_in_expr(value, from, to),
    }
}

fn tir_to_arena(stmt: tir::Stmt, parent: Option<NodeId>, nodes: &mut Vec<Option<Node>>) -> Result<NodeId> {
    // Reserve the id first so children can point back to it.
    let index = nodes.len();
    let id = NodeId::from_index(index);
    // 先占个位子
    nodes.push(None);

    let flat = match stmt {
        tir::Stmt::Seq(stmts) => {
            // tir 的 Seq，直接递归其中的子 stmts
            let children = stmts.into_iter().map(|stmt| tir_to_arena(stmt, Some(id), nodes)).collect::<Result<Vec<_>>>()?;
            Stmt::Seq(children)
        }
        tir::Stmt::For(for_) => {
            // for stmt 的 body 递归，同时记录新 node 的 parent 是当前 node
            let body = tir_to_arena(*for_.body, Some(id), nodes)?;
            // 其他字段不变
            Stmt::For(ForStmt { kind: for_.kind, var: for_.var, len: for_.len, body })
        }
        tir::Stmt::Block(br) => {
            // 先得到 block stmt 的 block 对象（其中有多个 stmt）
            let tir::Block { name, iter_vars, body, init, alloc_buffers } = *br.block;
            // 递归处理 block stmt 中的 body / init stmt
            let body = tir_to_arena(*body, Some(id), nodes)?;
            let init = match init {
                Some(init) => Some(tir_to_arena(*init, Some(id), nodes)?),
                None => None,
            };
            Stmt::Block(BlockStmt {
                iter_values: br.iter_values,
                predicate: br.predicate,
                block: Block { name, iter_vars, body, init, alloc_buffers },
            })
        }
        tir::Stmt::Store(store) => {
            // Store 操作没有 stmt，直接复制所有字段
            Stmt::Store(StoreStmt { buffer: store.buffer, indices: store.indices, value: store.value })
        }
        // eval 操作不变
        tir::Stmt::Evaluate(expr) => Stmt::Evaluate(expr),
    };

    // 将刚才占位的 nodes 赋值为一个 Node
    nodes[index] = Some(Node { parent, stmt: flat });
    Ok(id)
}

fn arena_to_tir(nodes: &mut Vec<Option<Node>>, id: NodeId) -> Result<tir::Stmt> {
    let node = nodes[id.0].take().expect("");

    match node.stmt {
        Stmt::Seq(children) => {
            Ok(tir::Stmt::Seq(children.into_iter().map(|child| arena_to_tir(nodes, child)).collect::<Result<Vec<_>>>()?))
        }
        Stmt::For(for_) => Ok(tir::Stmt::For(tir::ForStmt {
            kind: for_.kind,
            var: for_.var,
            len: for_.len,
            body: Box::new(arena_to_tir(nodes, for_.body)?),
        })),
        Stmt::Block(br) => {
            let Block { name, iter_vars, body, init, alloc_buffers } = br.block;
            let init = match init {
                Some(init) => Some(Box::new(arena_to_tir(nodes, init)?)),
                None => None,
            };
            Ok(tir::Stmt::Block(tir::BlockStmt {
                iter_values: br.iter_values,
                predicate: br.predicate,
                block: Box::new(tir::Block { name, iter_vars, body: Box::new(arena_to_tir(nodes, body)?), init, alloc_buffers }),
            }))
        }
        Stmt::Store(store) => Ok(tir::Stmt::Store(tir::StoreStmt { buffer: store.buffer, indices: store.indices, value: store.value })),
        Stmt::Evaluate(expr) => Ok(tir::Stmt::Evaluate(expr)),
    }
}

fn find_block(arena: &Graph, id: NodeId, name: &str) -> Option<NodeId> {
    let node = arena.node(id)?;
    match node.stmt() {
        Stmt::Block(br) => {
            if br.block.name.as_ref() == name {
                return Some(id);
            }
            find_block(arena, br.block.body, name).or_else(|| br.block.init.and_then(|init| find_block(arena, init, name)))
        }
        Stmt::Seq(children) => children.iter().find_map(|child| find_block(arena, *child, name)),
        Stmt::For(for_) => find_block(arena, for_.body, name),
        Stmt::Store(_) | Stmt::Evaluate(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::NodeId;

    #[test]
    fn node_id_is_an_arena_index() {
        assert_eq!(NodeId::from_index(3).to_string(), "3");
    }
}
