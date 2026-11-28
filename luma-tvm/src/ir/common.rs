use crate::id::define_id;
use std::fmt;

define_id!(FuncId);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DataType {
    Bool,
    Int32,
    Int64,
    /// The index type (i64): loop variables, block axes and index math.
    Index,
    Float16,
    Float32,
    /// An opaque pointer/handle scalar type.
    Handle,
}

/// Integer types allowed on an `IntImm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntDType {
    I32,
    I64,
}

/// Float types allowed on a `FloatImm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatDType {
    F16,
    F32,
}

impl IntDType {
    pub fn to_data_type(self) -> DataType {
        match self {
            IntDType::I32 => DataType::Int32,
            IntDType::I64 => DataType::Int64,
        }
    }
}

impl FloatDType {
    pub fn to_data_type(self) -> DataType {
        match self {
            FloatDType::F16 => DataType::Float16,
            FloatDType::F32 => DataType::Float32,
        }
    }
}

impl fmt::Display for DataType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            DataType::Bool => "bool",
            DataType::Int32 => "int32",
            DataType::Int64 => "int64",
            DataType::Index => "index",
            DataType::Float16 => "float16",
            DataType::Float32 => "float32",
            DataType::Handle => "handle",
        };
        f.write_str(name)
    }
}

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
    And,
    Or,
}

/// Shared by TIR and TE expressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Not,
}

/// The type of a tensor value: element dtype plus static shape.
///
/// TIR attaches this type to a `Buffer`, while Relax attaches it to a
/// `Value`. The tensor type itself contains no storage or layout information.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorType {
    pub shape: Vec<usize>,
    pub dtype: DataType,
}

impl TensorType {
    pub fn new(shape: impl Into<Vec<usize>>, dtype: DataType) -> Self {
        Self { shape: shape.into(), dtype }
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Number of elements. Returns `None` if the shape overflows `usize`.
    pub fn numel(&self) -> Option<usize> {
        self.shape.iter().try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum AttrValue {
    Bool(bool),
    Int(i64),
    String(String),
}
