pub mod buffer;
pub mod expr;
pub mod stmt;
pub mod var;
pub use crate::ir::{AttrValue, BinaryOp, CmpOp, DType, FloatDType, FloatUnaryOp, IntDType, TensorType, UnaryOp};
use crate::{
    id::define_id,
    ir::{VarType, tir},
    runtime::CompiledKernel,
};
pub use expr::*;
use std::{collections::HashMap, fmt::Display, sync::Arc};

// =============================================================================
// Identifiers and scalar types
// =============================================================================

define_id!(VarId);
define_id!(BufferId);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Var {
    pub id: VarId,
    pub name: Arc<str>,
    pub vtype: VarType,
}

impl Var {
    pub fn new(name: impl Into<Arc<str>>, vtype: impl Into<VarType>) -> Self {
        Self { id: VarId::new(), name: name.into(), vtype: vtype.into() }
    }
}

// =============================================================================
// Expressions
// =============================================================================

#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    IntImm {
        dtype: IntDType,
        value: i64,
    },
    FloatImm {
        dtype: FloatDType,
        value: f64,
    },
    /// Index literal. Stored as `usize`; codegen lowers it to the target index
    /// type (i64 in C).
    Index(usize),
    BoolImm(bool),
    Var(VarId),
    BufferLoad {
        buffer: BufferId,
        indices: Vec<Expr>,
    },
    Binary {
        op: BinaryOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Unary {
        op: UnaryOp,
        value: Box<Expr>,
    },
    Cmp {
        op: CmpOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Select {
        cond: Box<Expr>,
        true_value: Box<Expr>,
        false_value: Box<Expr>,
    },
    Cast {
        vtype: VarType,
        value: Box<Expr>,
    },
}

// =============================================================================
// Buffers and regions
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferKind {
    Param,
    Local,
    Shared,
}

impl BufferKind {
    pub fn as_str(self) -> &'static str {
        match self {
            BufferKind::Param => "param",
            BufferKind::Local => "local",
            BufferKind::Shared => "shared",
        }
    }
}

impl Display for BufferKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Buffer {
    pub id: BufferId,
    pub name: Arc<str>,
    pub ty: TensorType,
    pub kind: BufferKind,
}

// =============================================================================
// Block iteration semantics
// =============================================================================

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

// =============================================================================
// Statements and Blocks
// =============================================================================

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

// A write to a buffer, e.g. Y[vi, vj] = expression.
#[derive(Clone, Debug, PartialEq)]
pub struct StoreStmt {
    pub buffer: BufferId,
    pub indices: Vec<Expr>,
    pub value: Expr,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    // A sequence of statements.
    Seq(Vec<Stmt>),
    For(ForStmt),
    Block(BlockStmt),
    Store(StoreStmt),
    // A standalone expression statement, if needed.
    Evaluate(Expr),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub name: Arc<str>,

    // Logical iteration axes owned by this computation.
    pub iter_vars: Vec<IterVar>,

    // The ordinary computation.
    pub body: Box<Stmt>,

    // Optional initialization, commonly used by reductions.
    // Conceptually executed at the appropriate reduction initialization point,
    // not once for every reduction iteration.
    pub init: Option<Box<Stmt>>,

    // Buffers allocated inside this Block.
    pub alloc_buffers: Vec<Buffer>,
}

/// The role and payload of a TIR function parameter.
#[derive(Clone, Debug, PartialEq)]
pub enum ParamKind {
    Input(Buffer),
    Output(Buffer),
    Scalar(Var),
}

impl ParamKind {
    pub fn var(&self) -> Option<&Var> {
        match self {
            ParamKind::Scalar(var) => Some(var),
            ParamKind::Input(_) | ParamKind::Output(_) => None,
        }
    }

    pub fn buffer(&self) -> Option<&Buffer> {
        match self {
            ParamKind::Input(buffer) | ParamKind::Output(buffer) => Some(buffer),
            ParamKind::Scalar(_) => None,
        }
    }

    pub fn is_input(&self) -> bool {
        matches!(self, ParamKind::Input(_))
    }

    pub fn is_output(&self) -> bool {
        matches!(self, ParamKind::Output(_))
    }
}

/// A TIR-level function parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub index: usize,
    pub name: Arc<str>,
    pub kind: ParamKind,
}

impl Param {
    pub fn new(index: usize, kind: ParamKind) -> Self {
        let name = match &kind {
            ParamKind::Input(buffer) | ParamKind::Output(buffer) => buffer.name.clone(),
            ParamKind::Scalar(var) => var.name.clone(),
        };
        Self { index, name, kind }
    }

    pub fn var(&self) -> Option<&Var> {
        self.kind.var()
    }

    pub fn buffer(&self) -> Option<&Buffer> {
        self.kind.buffer()
    }

    pub fn is_input(&self) -> bool {
        self.kind.is_input()
    }

    pub fn is_output(&self) -> bool {
        self.kind.is_output()
    }
}

/// A TIR-level function.
#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    pub name: String,
    pub params: Vec<Param>,
    pub buffers: HashMap<BufferId, Buffer>,
    pub attrs: HashMap<String, AttrValue>,
    pub body: Stmt,
}

impl Function {
    pub fn compile<B: CompiledKernel>(&self, options: &B::Options) -> tir::Result<B> {
        let exe = B::compile(self, options).map_err(|e| tir::Error::Compile(e.to_string()))?;
        Ok(exe)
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

#[cfg(test)]
mod tests {
    use super::{BufferId, VarId};

    #[test]
    fn ids_are_unique_and_display_their_value() {
        let first = VarId::new();
        let second = VarId::new();
        assert_ne!(first, second);
        assert_eq!(first.to_string(), first.0.to_string());
        assert_eq!(first, first.clone());

        assert_ne!(BufferId::new(), BufferId::new());
    }
}
