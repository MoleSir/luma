mod codegen;
mod error;
mod kernel;
use super::CompileBackend;
use crate::ir::tir::{DataType, Function, Param, ParamKind};
pub use codegen::{GenerateC, generate_c};
pub use error::{CCompileError, CCompileResult};
pub use kernel::CompiledKernel;
use luma_cpu::{Cpu, CpuFloatStorage, CpuIntStorage};
use luma_tensor::{Bool, DynTensor, Float, Int, Shape, Tensor};
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::RwLockReadGuard;

/// C JIT backend targeting luma's CPU device.
pub struct CCompileBackend {
    device: Cpu,
    kernel: CompiledKernel,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OpenMpPolicy {
    /// Use OpenMP when the generated kernel has parallel/vectorized loops and
    /// fall back to a serial build if the compiler rejects the flag.
    #[default]
    Auto,
    /// Always pass `-fopenmp`; do not retry on failure.
    Enable,
    /// Never pass `-fopenmp`.
    Disable,
}

#[derive(Clone, Debug, Default)]
pub struct CCompileOptions {
    /// C compiler executable. `None` reads `$LUMA_TVM_CC`, then falls back to `cc`.
    pub cc: Option<PathBuf>,
    /// Extra compiler flags appended after the defaults.
    pub extra_flags: Vec<String>,
    pub openmp: OpenMpPolicy,
    /// Keep the generated source (and the temporary directory) for debugging.
    pub keep_source: bool,
}

impl CCompileBackend {
    pub fn compile_with(func: &Function, device: &Cpu, options: &CCompileOptions) -> CCompileResult<Self> {
        for param in &func.params {
            match &param.kind {
                ParamKind::Scalar(var) => {
                    return Err(CCompileError::ScalarParamUnsupported { index: param.index, name: param.name.clone(), dtype: var.dtype });
                }
                ParamKind::Input(buffer) | ParamKind::Output(buffer) => {
                    data_to_dtype(buffer.ty.dtype)?;
                }
            }
        }
        if !func.params.iter().any(|param| param.is_output()) {
            return Err(CCompileError::NoOutputs);
        }

        let kernel = CompiledKernel::compile(func, options)?;
        Ok(Self { device: device.clone(), kernel })
    }

    pub fn device(&self) -> &Cpu {
        &self.device
    }

    pub fn kernel(&self) -> &CompiledKernel {
        &self.kernel
    }

    fn execute_impl(&self, inputs: &[DynTensor<Cpu>]) -> CCompileResult<Vec<DynTensor<Cpu>>> {
        if inputs.len() != self.kernel.input_count() {
            return Err(CCompileError::InputCount { expected: self.kernel.input_count(), got: inputs.len() });
        }

        let input_params: Vec<&Param> = self.kernel.inputs().collect();
        for (index, (input, param)) in inputs.iter().zip(&input_params).enumerate() {
            let buffer = param.buffer().expect("input plan entries always carry a buffer");
            let expected = data_to_dtype(buffer.ty.dtype)?;
            if input.dtype() != expected {
                return Err(CCompileError::InputDtype { index, expected, got: input.dtype() });
            }
            if input.dims() != buffer.ty.shape.as_slice() {
                return Err(CCompileError::InputShape { index, expected: buffer.ty.shape.clone(), got: input.dims().to_vec() });
            }
        }

        // Make every input contiguous. `contiguous()` is an Arc clone when the
        // tensor already is, so the common path does not copy.
        let mut contiguous: Vec<DynTensor<Cpu>> = Vec::with_capacity(inputs.len());
        for input in inputs {
            contiguous.push(match input {
                DynTensor::Float(tensor) => DynTensor::Float(tensor.contiguous()?),
                DynTensor::Int(tensor) => DynTensor::Int(tensor.contiguous()?),
                DynTensor::Bool(tensor) => DynTensor::Bool(tensor.clone()),
            });
        }

        let mut prepared: Vec<PreparedInput<'_>> = Vec::with_capacity(contiguous.len());
        for (index, tensor) in contiguous.iter().enumerate() {
            match tensor {
                DynTensor::Float(tensor) => {
                    let guard = tensor.storage_read()?;
                    let pointer = match &*guard {
                        CpuFloatStorage::F32(values, _) => unsafe { values.as_ptr().add(tensor.layout().start_offset()) as *const c_void },
                        _ => return Err(CCompileError::MalformedIr("unexpected float storage variant".to_string())),
                    };
                    prepared.push(PreparedInput::F32 { _guard: guard, pointer });
                }
                DynTensor::Int(tensor) => {
                    let guard = tensor.storage_read()?;
                    let pointer = match &*guard {
                        CpuIntStorage::I32(values, _) => unsafe { values.as_ptr().add(tensor.layout().start_offset()) as *const c_void },
                        _ => return Err(CCompileError::MalformedIr("unexpected int storage variant".to_string())),
                    };
                    prepared.push(PreparedInput::I32 { _guard: guard, pointer });
                }
                DynTensor::Bool(_) => {
                    // luma stores Bool bit-packed; the C kernel expects one byte
                    // per element, so materialize a byte buffer for the call.
                    let bytes = inputs[index].to_bytes()?;
                    let pointer = bytes.as_ptr() as *const c_void;
                    prepared.push(PreparedInput::Bool { _bytes: bytes, pointer });
                }
            }
        }

        let output_params: Vec<&Param> = self.kernel.outputs().collect();
        let mut outputs: Vec<OutputBuffer> = Vec::with_capacity(output_params.len());
        for param in &output_params {
            let buffer = param.buffer().expect("output plan entries always carry a buffer");
            let len = buffer.ty.num_elements();
            outputs.push(match data_to_dtype(buffer.ty.dtype)? {
                luma_tensor::DType::F32 => OutputBuffer::F32(vec![0.0; len]),
                luma_tensor::DType::I32 => OutputBuffer::I32(vec![0; len]),
                luma_tensor::DType::Bool => OutputBuffer::Bool(vec![0; len]),
                _ => return Err(CCompileError::UnsupportedDtype(buffer.ty.dtype)),
            });
        }

        let mut args: Vec<*mut c_void> = Vec::with_capacity(self.kernel.params().len());
        let mut input_index = 0;
        let mut output_index = 0;
        for param in self.kernel.params() {
            match &param.kind {
                ParamKind::Input(_) => {
                    args.push(prepared[input_index].pointer());
                    input_index += 1;
                }
                ParamKind::Output(_) => {
                    args.push(outputs[output_index].pointer());
                    output_index += 1;
                }
                ParamKind::Scalar(_) => {
                    return Err(CCompileError::MalformedIr("scalar parameter reached execute()".to_string()));
                }
            }
        }

        // Safety: every buffer pointer comes from a live guard/owned Vec with
        // the shape/dtype checked above; `invoke_raw` checks count/null/alias.
        unsafe { self.kernel.invoke_raw(&mut args)? };

        let mut result = Vec::with_capacity(outputs.len());
        for (buffer, param) in outputs.into_iter().zip(output_params) {
            let shape = Shape::new(param.buffer().expect("output plan entry").ty.shape.clone());
            let tensor = match buffer {
                OutputBuffer::F32(values) => DynTensor::Float(Tensor::<Cpu, Float>::from_vec_f32(values, shape, &self.device)?),
                OutputBuffer::I32(values) => DynTensor::Int(Tensor::<Cpu, Int>::from_vec_i32(values, shape, &self.device)?),
                OutputBuffer::Bool(bytes) => {
                    let values: Vec<bool> = bytes.into_iter().map(|value| value != 0).collect();
                    DynTensor::Bool(Tensor::<Cpu, Bool>::from_vec_bool(values, shape, &self.device)?)
                }
            };
            result.push(tensor);
        }

        Ok(result)
    }
}

impl CompileBackend for CCompileBackend {
    type Dev = Cpu;
    type Options = CCompileOptions;
    type Error = CCompileError;

    fn compile(func: &Function, device: &Cpu, options: &CCompileOptions) -> CCompileResult<Self> {
        Self::compile_with(func, device, options)
    }

    fn execute(&self, inputs: &[DynTensor<Cpu>]) -> CCompileResult<Vec<DynTensor<Cpu>>> {
        self.execute_impl(inputs)
    }
}

fn data_to_dtype(dtype: DataType) -> CCompileResult<luma_tensor::DType> {
    match dtype {
        DataType::Float32 => Ok(luma_tensor::DType::F32),
        DataType::Int32 => Ok(luma_tensor::DType::I32),
        DataType::Bool => Ok(luma_tensor::DType::Bool),
        other => Err(CCompileError::UnsupportedDtype(other)),
    }
}

enum PreparedInput<'a> {
    F32 { _guard: RwLockReadGuard<'a, CpuFloatStorage>, pointer: *const c_void },
    I32 { _guard: RwLockReadGuard<'a, CpuIntStorage>, pointer: *const c_void },
    Bool { _bytes: Vec<u8>, pointer: *const c_void },
}

impl PreparedInput<'_> {
    fn pointer(&self) -> *mut c_void {
        match self {
            PreparedInput::F32 { pointer, .. } | PreparedInput::I32 { pointer, .. } | PreparedInput::Bool { pointer, .. } => {
                *pointer as *mut c_void
            }
        }
    }
}

enum OutputBuffer {
    F32(Vec<f32>),
    I32(Vec<i32>),
    Bool(Vec<u8>),
}

impl OutputBuffer {
    fn pointer(&mut self) -> *mut c_void {
        match self {
            OutputBuffer::F32(values) => values.as_mut_ptr() as *mut c_void,
            OutputBuffer::I32(values) => values.as_mut_ptr() as *mut c_void,
            OutputBuffer::Bool(values) => values.as_mut_ptr() as *mut c_void,
        }
    }
}
