pub mod buffer;
pub mod expr;
pub mod stmt;
pub mod var;
use std::collections::HashMap;
use std::fmt;

// =============================================================================
// Identifiers and scalar types
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VarId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DataType {
    Bool,
    Int32,
    Int64,
    Float16,
    Float32,
    /// A pointer/handle, used for buffer parameters.
    Handle,
}

impl fmt::Display for DataType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            DataType::Bool => "bool",
            DataType::Int32 => "int32",
            DataType::Int64 => "int64",
            DataType::Float16 => "float16",
            DataType::Float32 => "float32",
            DataType::Handle => "handle",
        };
        f.write_str(name)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Var {
    pub id: VarId,
    pub name: String,
    pub dtype: DataType,
}

impl Var {
    pub fn new(name: impl Into<String>, dtype: DataType) -> Self {
        Self { id: VarId::new(), name: name.into(), dtype }
    }
}

// =============================================================================
// Expressions
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

/// Shared by TIR and TE expressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    /// Truncating integer division (same as TVM's `Div`).
    Div,
    /// Floor division, the semantics of TVM script's `//`.
    FloorDiv,
    /// Floor modulo, the semantics of TVM script's `%`.
    Mod,
    Max,
    Min,
}

/// Shared by TIR and TE expressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Not,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    IntImm { dtype: DataType, value: i64 },
    FloatImm { dtype: DataType, value: f64 },
    BoolImm(bool),
    Var(VarId),
    BufferLoad { buffer: BufferId, dtype: DataType, indices: Vec<Expr> },
    Binary { op: BinaryOp, lhs: Box<Expr>, rhs: Box<Expr> },
    Unary { op: UnaryOp, value: Box<Expr> },
    Cmp { op: CmpOp, lhs: Box<Expr>, rhs: Box<Expr> },
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Select { cond: Box<Expr>, true_value: Box<Expr>, false_value: Box<Expr> },
    Cast { dtype: DataType, value: Box<Expr> },
}

// =============================================================================
// Buffers and regions
// =============================================================================

#[derive(Clone, Debug, PartialEq)]
pub struct Buffer {
    pub id: BufferId,
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DataType,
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
}

// A loop in the executable loop nest.
#[derive(Clone, Debug, PartialEq)]
pub struct For {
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
pub struct BlockRealize {
    pub iter_values: Vec<Expr>,
    pub predicate: Expr,
    pub block: Box<Block>,
}

// A write to a buffer, e.g. Y[vi, vj] = expression.
#[derive(Clone, Debug, PartialEq)]
pub struct BufferStore {
    pub buffer: BufferId,
    pub indices: Vec<Expr>,
    pub value: Expr,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    // A sequence of statements.
    Seq(Vec<Stmt>),
    For(For),
    BlockRealize(BlockRealize),
    BufferStore(BufferStore),
    // A standalone expression statement, if needed.
    Evaluate(Expr),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub name: String,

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

// =============================================================================
// Functions and modules
// =============================================================================

#[derive(Clone, Debug, PartialEq)]
pub enum AttrValue {
    Bool(bool),
    Int(i64),
    String(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct PrimFunc {
    pub params: Vec<Var>,

    // Maps a parameter variable to the Buffer describing its tensor data.
    pub buffer_map: HashMap<VarId, BufferId>,

    // All buffers visible to this function, including parameter buffers and
    // locally allocated buffers. A production IR may organize these separately.
    pub buffers: HashMap<BufferId, Buffer>,

    pub attrs: HashMap<String, AttrValue>,
    pub body: Stmt,
}
