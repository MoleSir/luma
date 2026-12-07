use crate::id::define_id;
pub use luma_tensor::Shape;
pub use luma_tensor::{CmpOp, DType, FloatDType, FloatUnaryOp, IntDType};

define_id!(FuncId);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VarType {
    Data(DType),
    Index,
}

impl From<DType> for VarType {
    fn from(dtype: DType) -> Self {
        VarType::Data(dtype)
    }
}

impl From<IntDType> for VarType {
    fn from(dtype: IntDType) -> Self {
        VarType::Data(dtype.into())
    }
}

impl From<FloatDType> for VarType {
    fn from(dtype: FloatDType) -> Self {
        VarType::Data(dtype.into())
    }
}

impl VarType {
    pub fn as_data(self) -> Option<DType> {
        match self {
            VarType::Data(dtype) => Some(dtype),
            VarType::Index => None,
        }
    }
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
    pub shape: Shape,
    pub dtype: DType,
}

impl TensorType {
    pub fn new(shape: impl Into<Shape>, dtype: DType) -> Self {
        Self { shape: shape.into(), dtype }
    }

    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    pub fn element_count(&self) -> usize {
        self.shape.element_count()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum AttrValue {
    Bool(bool),
    Int(i64),
    String(String),
}
