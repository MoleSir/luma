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
    Xor,
}

/// Float-only unary operations shared by TIR and TE expressions.
///
/// Kept separate from [`UnaryOp`] because [`FloatUnaryOp::LeakyRelu`] carries a
/// scalar parameter. The operand and result dtypes are the same.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FloatUnaryOp {
    Exp,
    Ln,
    Sin,
    Cos,
    Tanh,
    Sqr,
    Sqrt,
    Recip,
    Gelu,
    GeluErf,
    Erf,
    Relu,
    LeakyRelu(f64),
    Silu,
    Sigmoid,
    Floor,
    Ceil,
    Round,
}

impl FloatUnaryOp {
    /// TVMScript-facing intrinsic name used by the TIR printer.
    pub fn intrinsic_name(self) -> &'static str {
        match self {
            FloatUnaryOp::Exp => "exp",
            FloatUnaryOp::Ln => "log",
            FloatUnaryOp::Sin => "sin",
            FloatUnaryOp::Cos => "cos",
            FloatUnaryOp::Tanh => "tanh",
            FloatUnaryOp::Sqr => "square",
            FloatUnaryOp::Sqrt => "sqrt",
            FloatUnaryOp::Recip => "reciprocal",
            FloatUnaryOp::Gelu => "gelu",
            FloatUnaryOp::GeluErf => "gelu_erf",
            FloatUnaryOp::Erf => "erf",
            FloatUnaryOp::Relu => "relu",
            FloatUnaryOp::LeakyRelu(_) => "leaky_relu",
            FloatUnaryOp::Silu => "silu",
            FloatUnaryOp::Sigmoid => "sigmoid",
            FloatUnaryOp::Floor => "floor",
            FloatUnaryOp::Ceil => "ceil",
            FloatUnaryOp::Round => "round",
        }
    }
}

/// Shared by TIR and TE expressions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnaryOp {
    Neg,
    Not,
    /// A float-only unary operation; the operand and result share its dtype.
    Float(FloatUnaryOp),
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

    /// Number of elements
    pub fn num_elements(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum AttrValue {
    Bool(bool),
    Int(i64),
    String(String),
}
