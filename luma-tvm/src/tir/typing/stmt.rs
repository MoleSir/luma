use crate::tir::{Block, BlockRealize, Buffer, BufferId, Expr, For, ForKind, Stmt, Var};
use std::collections::HashMap;

impl Stmt {
    pub fn collect_buffers(&self) -> HashMap<BufferId, Buffer> {
        let mut buffers = HashMap::new();
        collect_buffers(self, &mut buffers);
        buffers
    }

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
