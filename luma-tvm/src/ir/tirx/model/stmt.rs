use super::{Buffer, Expr, IterVar, Var};
use std::{collections::HashSet, fmt::Display};

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Seq(Vec<Stmt>),
    For(ForStmt),
    Block(BlockStmt),
    Store(StoreStmt),
    Evaluate(Expr),
}

// ==================================================================== //
//                 For
// ==================================================================== //

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForKind {
    Serial,
    Parallel,
    Vectorized,
    Unrolled,
    Bind(ForBind),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForBind {
    BlockIdxX,
    BlockIdxY,
    BlockIdxZ,
    ThreadIdxX,
    ThreadIdxY,
    ThreadIdxZ,
}

// A loop in the executable loop nest.
#[derive(Clone, Debug, PartialEq)]
pub struct ForStmt {
    pub kind: ForKind,
    pub var: Var,
    pub len: usize,
    pub body: Box<Stmt>,
}

// ==================================================================== //
//                 Block
// ==================================================================== //

// An execution instance of a Block.
//
// `iter_values[n]` supplies the value for `block.iter_vars[n]`.
// Example: [i, j, k] maps the Block axes [vi, vj, vk].
#[derive(Clone, Debug, PartialEq)]
pub struct BlockStmt {
    pub iter_values: Vec<Expr>,
    pub predicate: Expr,
    pub block: Box<Block>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub name: String,

    /// Logical iteration axes owned by this computation.
    pub iter_vars: Vec<IterVar>,

    /// The ordinary computation.
    pub body: Box<Stmt>,

    /// Optional initialization, commonly used by reductions.
    /// Conceptually executed at the appropriate reduction initialization point,
    /// not once for every reduction iteration.
    pub init: Option<Box<Stmt>>,

    /// Buffers allocated inside this Block.
    pub alloc_buffers: Vec<Buffer>,
}

// ==================================================================== //
//                 Stor
// ==================================================================== //

// A write to a buffer, e.g. Y[vi, vj] = expression.
#[derive(Clone, Debug, PartialEq)]
pub struct StoreStmt {
    pub buffer: Buffer,
    pub indices: Vec<Expr>,
    pub value: Expr,
}

impl Stmt {
    /// 递归收集 Stmt AST 中的所有 Buffer
    pub fn collect_buffers(&self) -> HashSet<Buffer> {
        let mut buffers = HashSet::new();
        collect_buffers(self, &mut buffers);
        buffers
    }

    /// All buffers written by a `StoreStmt` in this statement, including
    /// `BlockStmt` bodies and their `init` sections.
    pub fn collect_written_buffers(&self) -> HashSet<Buffer> {
        let mut written = HashSet::new();
        collect_written_buffers(self, &mut written);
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
    Stmt::For(ForStmt { kind, var, len, body: Box::new(body) })
}

pub fn for_range(var: Var, len: usize, body: Stmt) -> Stmt {
    for_kind(ForKind::Serial, var, len, body)
}

fn collect_buffers(stmt: &Stmt, buffers: &mut HashSet<Buffer>) {
    match stmt {
        Stmt::Seq(stmts) => {
            for stmt in stmts {
                collect_buffers(stmt, buffers);
            }
        }
        Stmt::For(for_) => collect_buffers(&for_.body, buffers),
        Stmt::Block(BlockStmt { iter_values, predicate, block }) => {
            for buffer in &block.alloc_buffers {
                buffers.insert(buffer.clone());
            }
            for value in iter_values {
                collect_expr_buffers(value, buffers);
            }
            collect_expr_buffers(predicate, buffers);
            collect_buffers(&block.body, buffers);
            if let Some(init) = &block.init {
                collect_buffers(init, buffers);
            }
        }
        Stmt::Store(store) => {
            buffers.insert(store.buffer.clone());
            for index in &store.indices {
                collect_expr_buffers(index, buffers);
            }
            collect_expr_buffers(&store.value, buffers);
        }
        Stmt::Evaluate(expr) => collect_expr_buffers(expr, buffers),
    }
}

fn collect_expr_buffers(expr: &Expr, buffers: &mut HashSet<Buffer>) {
    match expr {
        Expr::BufferLoad { buffer, indices } => {
            buffers.insert(buffer.clone());
            for index in indices {
                collect_expr_buffers(index, buffers);
            }
        }
        Expr::Binary { lhs, rhs, .. } => {
            collect_expr_buffers(lhs, buffers);
            collect_expr_buffers(rhs, buffers);
        }
        Expr::Unary { value, .. } => collect_expr_buffers(value, buffers),
        Expr::Cmp { lhs, rhs, .. } => {
            collect_expr_buffers(lhs, buffers);
            collect_expr_buffers(rhs, buffers);
        }
        Expr::Select { cond, true_value, false_value } => {
            collect_expr_buffers(cond, buffers);
            collect_expr_buffers(true_value, buffers);
            collect_expr_buffers(false_value, buffers);
        }
        Expr::Cast { value, .. } => collect_expr_buffers(value, buffers),
        Expr::IntImm { .. } | Expr::FloatImm { .. } | Expr::Index(_) | Expr::BoolImm(_) | Expr::Var(_) => {}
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
        Stmt::Block(BlockStmt { block, .. }) => {
            blocks.push(block);
            collect_blocks(&block.body, blocks);
            if let Some(init) = &block.init {
                collect_blocks(init, blocks);
            }
        }
        Stmt::Store(_) | Stmt::Evaluate(_) => {}
    }
}

fn collect_written_buffers(stmt: &Stmt, written: &mut HashSet<Buffer>) {
    match stmt {
        Stmt::Seq(stmts) => {
            for stmt in stmts {
                collect_written_buffers(stmt, written);
            }
        }
        Stmt::For(for_) => collect_written_buffers(&for_.body, written),
        Stmt::Block(BlockStmt { block, .. }) => {
            collect_written_buffers(&block.body, written);
            if let Some(init) = &block.init {
                collect_written_buffers(init, written);
            }
        }
        Stmt::Store(store) => {
            written.insert(store.buffer.clone());
        }
        Stmt::Evaluate(_) => {}
    }
}

impl ForBind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ForBind::BlockIdxX => "blockIdx.x",
            ForBind::BlockIdxY => "blockIdx.y",
            ForBind::BlockIdxZ => "blockIdx.z",
            ForBind::ThreadIdxX => "threadIdx.x",
            ForBind::ThreadIdxY => "threadIdx.y",
            ForBind::ThreadIdxZ => "threadIdx.z",
        }
    }
}

impl Display for ForBind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}
