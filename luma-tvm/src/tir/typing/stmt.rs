use crate::tir::{Block, BlockRealize, Buffer, BufferId, Expr, For, ForKind, Stmt, Var};
use std::collections::{HashMap, HashSet};

impl Stmt {
    /// 递归收集 Stmt AST 中的所有 Buffer
    pub fn collect_buffers(&self) -> HashMap<BufferId, Buffer> {
        let mut buffers = HashMap::new();
        collect_buffers(self, &mut buffers);
        buffers
    }

    /// All buffers written by a `BufferStore` in this statement, including
    /// `BlockRealize` bodies and their `init` sections.
    pub fn written_buffers(&self) -> HashSet<BufferId> {
        let mut written = HashSet::new();
        collect_written(self, &mut written);
        written
    }

    /// 递归收集 Stmt AST 中的所有 Block
    pub fn collect_block(&self) -> Vec<&Block> {
        let mut blocks = vec![];
        collect_blocks(self, &mut blocks);
        blocks
    }
}

/// Build a sequence, collapsing the empty/single-statement cases.
pub fn seq(stmts: impl IntoIterator<Item = Stmt>) -> Stmt {
    let stmts: Vec<Stmt> = stmts.into_iter().collect();
    if stmts.len() == 1 { stmts.into_iter().next().unwrap() } else { Stmt::Seq(stmts) }
}

pub fn evaluate(expr: impl Into<Expr>) -> Stmt {
    Stmt::Evaluate(expr.into())
}

pub fn for_kind(kind: ForKind, var: Var, len: usize, body: Stmt) -> Stmt {
    Stmt::For(For { kind, var, len, body: Box::new(body) })
}

pub fn for_range(var: Var, len: usize, body: Stmt) -> Stmt {
    for_kind(ForKind::Serial, var, len, body)
}

fn collect_buffers(stmt: &Stmt, buffers: &mut HashMap<BufferId, Buffer>) {
    match stmt {
        Stmt::Seq(stmts) => {
            for stmt in stmts {
                collect_buffers(stmt, buffers);
            }
        }
        Stmt::For(for_) => collect_buffers(&for_.body, buffers),
        Stmt::BlockRealize(BlockRealize { block, .. }) => {
            for buffer in &block.alloc_buffers {
                buffers.entry(buffer.id).or_insert_with(|| buffer.clone());
            }
            collect_buffers(&block.body, buffers);
            if let Some(init) = &block.init {
                collect_buffers(init, buffers);
            }
        }
        Stmt::BufferStore(_) | Stmt::Evaluate(_) => {}
    }
}

fn collect_blocks<'a>(stmt: &'a Stmt, blocks: &mut Vec<&'a Block>) {
    match stmt {
        Stmt::Seq(stmts) => {
            for stmt in stmts {
                collect_blocks(stmt, blocks);
            }
        }
        Stmt::For(for_) => collect_blocks(&for_.body, blocks),
        Stmt::BlockRealize(BlockRealize { block, .. }) => {
            blocks.push(block);
            collect_blocks(&block.body, blocks);
            if let Some(init) = &block.init {
                collect_blocks(init, blocks);
            }
        }
        Stmt::BufferStore(_) | Stmt::Evaluate(_) => {}
    }
}

fn collect_written(stmt: &Stmt, written: &mut HashSet<BufferId>) {
    match stmt {
        Stmt::Seq(stmts) => {
            for stmt in stmts {
                collect_written(stmt, written);
            }
        }
        Stmt::For(for_) => collect_written(&for_.body, written),
        Stmt::BlockRealize(BlockRealize { block, .. }) => {
            collect_written(&block.body, written);
            if let Some(init) = &block.init {
                collect_written(init, written);
            }
        }
        Stmt::BufferStore(store) => {
            written.insert(store.buffer);
        }
        Stmt::Evaluate(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tir::DataType;

    #[test]
    fn written_buffers_covers_body_and_init() {
        let a = Buffer::new("A", [2], DataType::Float32);
        let b = Buffer::new("B", [2], DataType::Float32);
        let block = Block {
            name: "root".to_string(),
            iter_vars: Vec::new(),
            body: Box::new(a.store([0i64], 1.0f32)),
            init: Some(Box::new(b.store([0i64], 2.0f32))),
            alloc_buffers: Vec::new(),
        };
        let stmt = Stmt::BlockRealize(BlockRealize { iter_values: Vec::new(), predicate: Expr::boolean(true), block: Box::new(block) });
        let written = stmt.written_buffers();
        assert!(written.contains(&a.id));
        assert!(written.contains(&b.id));
    }
}
