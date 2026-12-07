use crate::ir::{TensorType, relax::ValueType};

pub type Register = usize;
pub type KernelIndex = usize;
pub type FunctionIndex = usize;

#[derive(Clone, Debug)]
pub enum Instruction {
    CallTir { kernel: KernelIndex, args: Vec<Register>, dst: Register, out: Vec<TensorType> },
    Call { function: FunctionIndex, args: Vec<Register>, dst: Register },
    Tuple { dst: Register, fields: Vec<Register> },
    TupleGetItem { dst: Register, tuple: Register, index: usize },
    Ret(Register),
}

#[derive(Clone, Debug)]
pub struct BytecodeFunction {
    pub name: String,
    pub params: Vec<ValueType>,
    pub register_count: usize,
    pub instructions: Vec<Instruction>,
}
