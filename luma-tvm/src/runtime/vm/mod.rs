mod bytecode;
use super::{
    CompiledKernel, RuntimeError, RuntimeResult, VMExecutable,
    compile::{Entry, TirEntry, TirParam},
};
use crate::ir::{DType, relax};
pub use bytecode::*;
use luma_tensor::{Device, DynTensor, Shape};

/// Executes a compiled [`VMExecutable`] on a device.
pub struct VirtualMachine<'a, B: CompiledKernel> {
    pub execute: &'a VMExecutable<B>,
    pub device: B::Dev,
}

enum RuntimeValue<D: Device> {
    Tensor(DynTensor<D>),
    Tuple(Vec<RuntimeValue<D>>),
}

impl<'a, B: CompiledKernel> VirtualMachine<'a, B> {
    pub fn new(execute: &'a VMExecutable<B>, device: &B::Dev) -> Self {
        Self { execute, device: device.clone() }
    }

    pub fn run(&self, inputs: &[DynTensor<B::Dev>]) -> RuntimeResult<Vec<DynTensor<B::Dev>>> {
        let entry = self.execute.entry().to_string();
        self.run_entry(&entry, inputs)
    }

    pub fn run_entry(&self, entry: &str, inputs: &[DynTensor<B::Dev>]) -> RuntimeResult<Vec<DynTensor<B::Dev>>> {
        match self.execute.entries.get(entry).ok_or_else(|| RuntimeError::UnknownFunction(entry.to_string()))? {
            Entry::Tir(tir_entry) => self.execute_tir_entry(entry, tir_entry, inputs),
            Entry::Relax(index) => {
                let func = self
                    .execute
                    .functions
                    .get(*index)
                    .ok_or_else(|| RuntimeError::InvalidBytecode(format!("unknown Relax function {index}")))?;
                let args = self.entry_args(func, inputs)?;
                Ok(flatten(self.execute_function(*index, args)?))
            }
        }
    }

    fn execute_tir_entry(&self, entry: &str, tir_entry: &TirEntry, inputs: &[DynTensor<B::Dev>]) -> RuntimeResult<Vec<DynTensor<B::Dev>>> {
        let expected_inputs = tir_entry.params.iter().filter(|param| matches!(param, TirParam::Input(_))).count();
        if inputs.len() != expected_inputs {
            return Err(RuntimeError::InputCount { expected: expected_inputs, got: inputs.len() });
        }

        let kernel = self.execute.kernels.get(tir_entry.kernel).ok_or_else(|| RuntimeError::MissingKernel(entry.to_string()))?;
        let mut input_iter = inputs.iter();
        let mut input_index = 0;
        let mut outputs = Vec::new();
        let mut args = Vec::with_capacity(tir_entry.params.len());

        for param in &tir_entry.params {
            match param {
                TirParam::Input(expected) => {
                    let input = input_iter.next().expect("input count checked");
                    if !dtype_matches(expected.dtype, input.dtype()) || input.dims() != expected.shape.dims() {
                        return Err(RuntimeError::InputType {
                            index: input_index,
                            expected: relax::ValueType::Tensor(expected.clone()),
                            got: format!("{:?} {:?}", input.dtype(), input.dims()),
                        });
                    }
                    input_index += 1;
                    args.push(input.clone());
                }
                TirParam::Output(ty) => {
                    let output = allocate_tensor(ty.dtype, &ty.shape, &self.device)?;
                    outputs.push(output.clone());
                    args.push(output);
                }
                TirParam::Scalar { name, vtype } => {
                    return Err(RuntimeError::Unsupported(format!(
                        "scalar TIR parameter `{name}` ({vtype:?}) is not supported by the tensor ABI"
                    )));
                }
            }
        }

        kernel.run(&args).map_err(|err| RuntimeError::Backend(err.to_string()))?;
        Ok(outputs)
    }

    fn entry_args(&self, func: &BytecodeFunction, inputs: &[DynTensor<B::Dev>]) -> RuntimeResult<Vec<RuntimeValue<B::Dev>>> {
        if inputs.len() != func.params.len() {
            return Err(RuntimeError::InputCount { expected: func.params.len(), got: inputs.len() });
        }

        inputs
            .iter()
            .enumerate()
            .map(|(index, input)| match &func.params[index] {
                relax::ValueType::Tensor(expected) => {
                    if !dtype_matches(expected.dtype, input.dtype()) || input.dims() != expected.shape.dims() {
                        return Err(RuntimeError::InputType {
                            index,
                            expected: func.params[index].clone(),
                            got: format!("{:?} {:?}", input.dtype(), input.dims()),
                        });
                    }
                    Ok(RuntimeValue::Tensor(input.clone()))
                }
                other => Err(RuntimeError::Unsupported(format!("non-tensor Relax parameter in `{}`: {other:?}", func.name))),
            })
            .collect()
    }

    fn execute_function(&self, index: FunctionIndex, args: Vec<RuntimeValue<B::Dev>>) -> RuntimeResult<RuntimeValue<B::Dev>> {
        let func = self
            .execute
            .functions
            .get(index)
            .ok_or_else(|| RuntimeError::InvalidBytecode(format!("unknown Relax function {index}")))?;
        if args.len() != func.params.len() {
            return Err(RuntimeError::InputCount { expected: func.params.len(), got: args.len() });
        }

        let mut registers: Vec<Option<RuntimeValue<B::Dev>>> = (0..func.register_count).map(|_| None).collect();
        for (register, value) in args.into_iter().enumerate() {
            write_register(&mut registers, register, value)?;
        }

        for instruction in &func.instructions {
            match instruction {
                Instruction::CallTir { kernel, args, dst, out } => {
                    let mut call_args = Vec::with_capacity(args.len() + out.len());
                    for (arg_index, register) in args.iter().enumerate() {
                        match read_register(&registers, *register)? {
                            RuntimeValue::Tensor(tensor) => call_args.push(tensor),
                            RuntimeValue::Tuple(_) => return Err(RuntimeError::ArgumentNotTensor(arg_index)),
                        }
                    }

                    let mut outputs = Vec::with_capacity(out.len());
                    for output_ty in out {
                        let output = allocate_tensor(output_ty.dtype, &output_ty.shape, &self.device)?;
                        outputs.push(output.clone());
                        call_args.push(output);
                    }

                    let kernel =
                        self.execute.kernels.get(*kernel).ok_or_else(|| RuntimeError::MissingKernel(format!("kernel[{kernel}]")))?;
                    kernel.run(&call_args).map_err(|err| RuntimeError::Backend(err.to_string()))?;

                    let value = match outputs.len() {
                        0 => {
                            return Err(RuntimeError::InvalidBytecode(format!("call_tir in `{}` has no outputs", func.name)));
                        }
                        1 => RuntimeValue::Tensor(outputs.pop().expect("one output")),
                        _ => RuntimeValue::Tuple(outputs.into_iter().map(RuntimeValue::Tensor).collect()),
                    };
                    write_register(&mut registers, *dst, value)?;
                }
                Instruction::Call { function, args, dst } => {
                    let args = args.iter().map(|register| read_register(&registers, *register)).collect::<RuntimeResult<Vec<_>>>()?;
                    let value = self.execute_function(*function, args)?;
                    write_register(&mut registers, *dst, value)?;
                }
                Instruction::Tuple { dst, fields } => {
                    let values = fields.iter().map(|register| read_register(&registers, *register)).collect::<RuntimeResult<Vec<_>>>()?;
                    write_register(&mut registers, *dst, RuntimeValue::Tuple(values))?;
                }
                Instruction::TupleGetItem { dst, tuple, index } => match read_register(&registers, *tuple)? {
                    RuntimeValue::Tuple(values) => {
                        let len = values.len();
                        let value = values.into_iter().nth(*index).ok_or(RuntimeError::TupleIndexOutOfRange { index: *index, len })?;
                        write_register(&mut registers, *dst, value)?;
                    }
                    RuntimeValue::Tensor(_) => return Err(RuntimeError::NotATuple),
                },
                Instruction::Ret(register) => return read_register(&registers, *register),
            }
        }

        Err(RuntimeError::InvalidBytecode(format!("function `{}` did not return", func.name)))
    }
}

impl<D: Device> Clone for RuntimeValue<D> {
    fn clone(&self) -> Self {
        match self {
            RuntimeValue::Tensor(tensor) => RuntimeValue::Tensor(tensor.clone()),
            RuntimeValue::Tuple(values) => RuntimeValue::Tuple(values.clone()),
        }
    }
}

fn read_register<D: Device>(registers: &[Option<RuntimeValue<D>>], register: Register) -> RuntimeResult<RuntimeValue<D>> {
    registers.get(register).cloned().flatten().ok_or(RuntimeError::UninitializedRegister(register))
}

fn write_register<D: Device>(registers: &mut [Option<RuntimeValue<D>>], register: Register, value: RuntimeValue<D>) -> RuntimeResult<()> {
    let slot = registers.get_mut(register).ok_or_else(|| RuntimeError::InvalidBytecode(format!("register {register} out of range")))?;
    *slot = Some(value);
    Ok(())
}

fn flatten<D: Device>(value: RuntimeValue<D>) -> Vec<DynTensor<D>> {
    match value {
        RuntimeValue::Tensor(tensor) => vec![tensor],
        RuntimeValue::Tuple(values) => values.into_iter().flat_map(flatten).collect(),
    }
}

fn allocate_tensor<D: Device>(dtype: DType, shape: &Shape, device: &D) -> RuntimeResult<DynTensor<D>> {
    let bytes = vec![0u8; shape.element_count() * dtype.size_in_bytes()];
    Ok(DynTensor::from_bytes(&bytes, dtype, shape.clone(), device)?)
}

fn dtype_matches(expected: DType, got: DType) -> bool {
    expected == got
}
