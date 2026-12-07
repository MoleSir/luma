mod common;

use luma_cpu::{Cpu, CpuBoolStorage, CpuFloatStorage, CpuIntStorage};
use luma_tensor::{Bool, DynTensor, Float, Int, Shape, Tensor};
use luma_tvm::ir::te;
use luma_tvm::ir::tir;
use luma_tvm::ir::tir::{DataType, Function, FunctionBuilder, Schedule, Stmt};
use luma_tvm::runtime::CompileBackend;
use luma_tvm::runtime::c::generate_c;
use luma_tvm::runtime::c::{CCompileBackend, CCompileError, CCompileOptions, OpenMpPolicy};

fn f32_tensor(values: Vec<f32>, shape: Vec<usize>, cpu: &Cpu) -> Tensor<Cpu, Float> {
    Tensor::<Cpu, Float>::from_vec_f32(values, Shape::new(shape), cpu).unwrap()
}

fn i32_tensor(values: Vec<i32>, shape: Vec<usize>, cpu: &Cpu) -> Tensor<Cpu, Int> {
    Tensor::<Cpu, Int>::from_vec_i32(values, Shape::new(shape), cpu).unwrap()
}

fn bool_tensor(values: Vec<bool>, shape: Vec<usize>, cpu: &Cpu) -> Tensor<Cpu, Bool> {
    Tensor::<Cpu, Bool>::from_vec_bool(values, Shape::new(shape), cpu).unwrap()
}

fn f32_values(tensor: &DynTensor<Cpu>) -> Vec<f32> {
    match tensor {
        DynTensor::Float(tensor) => match &*tensor.storage_read().unwrap() {
            CpuFloatStorage::F32(values, _) => values.clone(),
            _ => panic!("unexpected float storage"),
        },
        _ => panic!("unexpected dtype {:?}", tensor.dtype()),
    }
}

fn i32_values(tensor: &DynTensor<Cpu>) -> Vec<i32> {
    match tensor {
        DynTensor::Int(tensor) => match &*tensor.storage_read().unwrap() {
            CpuIntStorage::I32(values, _) => values.clone(),
            _ => panic!("unexpected int storage"),
        },
        _ => panic!("unexpected dtype {:?}", tensor.dtype()),
    }
}

fn bool_values(tensor: &DynTensor<Cpu>) -> Vec<bool> {
    match tensor {
        DynTensor::Bool(tensor) => match &*tensor.storage_read().unwrap() {
            CpuBoolStorage(values, _) => values.clone(),
        },
        _ => panic!("unexpected dtype {:?}", tensor.dtype()),
    }
}

fn f32_output(shape: &[usize], cpu: &Cpu) -> DynTensor<Cpu> {
    DynTensor::Float(Tensor::<Cpu, Float>::zeros(Shape::new(shape.to_vec()), cpu).unwrap())
}

fn i32_output(shape: &[usize], cpu: &Cpu) -> DynTensor<Cpu> {
    DynTensor::Int(Tensor::<Cpu, Int>::zeros(Shape::new(shape.to_vec()), cpu).unwrap())
}

fn bool_output(shape: &[usize], cpu: &Cpu) -> DynTensor<Cpu> {
    DynTensor::Bool(Tensor::<Cpu, Bool>::falses(Shape::new(shape.to_vec()), cpu).unwrap())
}

/// The low-level backend receives the complete TIR parameter list. Tests
/// allocate output tensors here, then pass inputs followed by outputs.
fn run(backend: &CCompileBackend, inputs: Vec<DynTensor<Cpu>>, outputs: Vec<DynTensor<Cpu>>) -> Vec<DynTensor<Cpu>> {
    let mut args = inputs;
    args.extend(outputs.iter().cloned());
    backend.execute(&args).unwrap();
    outputs
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (lhs, rhs) in actual.iter().zip(expected) {
        assert!((lhs - rhs).abs() <= 1e-5, "expected {expected:?}, got {actual:?}");
    }
}

fn elementwise() -> Function {
    let a = te::placeholder(vec![4], DataType::Float32, "A").unwrap();
    let b = te::placeholder(vec![4], DataType::Float32, "B").unwrap();
    let c = te::compute(vec![4], "C", |axes| a.at([&axes[0]]) + b.at([&axes[0]])).unwrap();
    te::lower(&c).unwrap()
}

fn matmul() -> Function {
    matmul_size(2, 3, 2)
}

fn matmul_size(m: usize, k: usize, n: usize) -> Function {
    let a = te::placeholder(vec![m, k], DataType::Float32, "A").unwrap();
    let b = te::placeholder(vec![k, n], DataType::Float32, "B").unwrap();
    let k = te::reduce_axis("k", k);
    let c = te::compute(vec![m, n], "C", |axes| te::sum(a.at([&axes[0], &k.var]) * b.at([&k.var, &axes[1]]), k.clone())).unwrap();
    te::lower(&c).unwrap()
}

#[test]
fn f32_elementwise() {
    require_cc!();
    let cpu = Cpu::default();
    let backend = CCompileBackend::compile(&elementwise(), &cpu, &Default::default()).unwrap();
    let a = f32_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![4], &cpu);
    let b = f32_tensor(vec![10.0, 20.0, 30.0, 40.0], vec![4], &cpu);

    let outputs = run(&backend, vec![DynTensor::Float(a), DynTensor::Float(b)], vec![f32_output(&[4], &cpu)]);
    assert_eq!(outputs.len(), 1);
    assert_eq!(f32_values(&outputs[0]), vec![11.0, 22.0, 33.0, 44.0]);
}

#[test]
fn f32_matmul_matches_luma_cpu() {
    require_cc!();
    let cpu = Cpu::default();
    let backend = CCompileBackend::compile(&matmul(), &cpu, &Default::default()).unwrap();

    let lhs_values = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let rhs_values = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let lhs = f32_tensor(lhs_values, vec![2, 3], &cpu);
    let rhs = f32_tensor(rhs_values, vec![3, 2], &cpu);
    let expected = lhs.matmul(&rhs).unwrap();
    let expected = match &*expected.storage_read().unwrap() {
        CpuFloatStorage::F32(values, _) => values.clone(),
        _ => unreachable!(),
    };

    let outputs = run(&backend, vec![DynTensor::Float(lhs), DynTensor::Float(rhs)], vec![f32_output(&[2, 2], &cpu)]);
    assert_close(&f32_values(&outputs[0]), &expected);
}

#[test]
fn auto_scheduled_matmul_matches_luma_cpu() {
    require_cc!();
    let cpu = Cpu::default();
    let func = tir::auto_schedule(matmul_size(64, 64, 64), &Default::default()).unwrap();
    let backend = CCompileBackend::compile(&func, &cpu, &Default::default()).unwrap();

    let lhs_values: Vec<f32> = (0..64 * 64).map(|index| ((index * 7 + 3) % 23) as f32 / 23.0).collect();
    let rhs_values: Vec<f32> = (0..64 * 64).map(|index| ((index * 11 + 5) % 29) as f32 / 29.0).collect();
    let lhs = f32_tensor(lhs_values, vec![64, 64], &cpu);
    let rhs = f32_tensor(rhs_values, vec![64, 64], &cpu);

    let expected = lhs.matmul(&rhs).unwrap();
    let expected = match &*expected.storage_read().unwrap() {
        CpuFloatStorage::F32(values, _) => values.clone(),
        _ => unreachable!(),
    };
    let outputs = run(&backend, vec![DynTensor::Float(lhs), DynTensor::Float(rhs)], vec![f32_output(&[64, 64], &cpu)]);
    let actual = f32_values(&outputs[0]);
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert!((actual - expected).abs() <= 1e-4, "mismatch at {index}: actual={actual}, expected={expected}");
    }
}

#[test]
fn i32_elementwise() {
    require_cc!();
    let cpu = Cpu::default();
    let a = te::placeholder(vec![4], DataType::Int32, "A").unwrap();
    let b = te::placeholder(vec![4], DataType::Int32, "B").unwrap();
    let c = te::compute(vec![4], "C", |axes| a.at([&axes[0]]) + b.at([&axes[0]])).unwrap();
    let backend = CCompileBackend::compile(&te::lower(&c).unwrap(), &cpu, &Default::default()).unwrap();

    let a = i32_tensor(vec![1, 2, 3, 4], vec![4], &cpu);
    let b = i32_tensor(vec![10, 20, 30, 40], vec![4], &cpu);
    let outputs = run(&backend, vec![DynTensor::Int(a), DynTensor::Int(b)], vec![i32_output(&[4], &cpu)]);
    assert_eq!(i32_values(&outputs[0]), vec![11, 22, 33, 44]);
}

#[test]
fn bool_input_and_output() {
    require_cc!();
    let cpu = Cpu::default();
    let condition = te::placeholder(vec![4], DataType::Bool, "M").unwrap();
    let a = te::placeholder(vec![4], DataType::Float32, "A").unwrap();
    let b = te::placeholder(vec![4], DataType::Float32, "B").unwrap();
    let c = te::compute(vec![4], "C", |axes| te::select(condition.at([&axes[0]]), a.at([&axes[0]]), b.at([&axes[0]]))).unwrap();
    let backend = CCompileBackend::compile(&te::lower(&c).unwrap(), &cpu, &Default::default()).unwrap();

    let mask = bool_tensor(vec![true, false, true, false], vec![4], &cpu);
    let a = f32_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![4], &cpu);
    let b = f32_tensor(vec![10.0, 20.0, 30.0, 40.0], vec![4], &cpu);
    let outputs = run(&backend, vec![DynTensor::Bool(mask), DynTensor::Float(a), DynTensor::Float(b)], vec![f32_output(&[4], &cpu)]);
    assert_eq!(f32_values(&outputs[0]), vec![1.0, 20.0, 3.0, 40.0]);

    let lhs = te::placeholder(vec![4], DataType::Float32, "A").unwrap();
    let rhs = te::placeholder(vec![4], DataType::Float32, "B").unwrap();
    let cmp = te::compute(vec![4], "C", |axes| te::lt(lhs.at([&axes[0]]), rhs.at([&axes[0]]))).unwrap();
    let backend = CCompileBackend::compile(&te::lower(&cmp).unwrap(), &cpu, &Default::default()).unwrap();
    let lhs = f32_tensor(vec![1.0, 5.0, 3.0, 7.0], vec![4], &cpu);
    let rhs = f32_tensor(vec![2.0, 4.0, 3.0, 8.0], vec![4], &cpu);
    let outputs = run(&backend, vec![DynTensor::Float(lhs), DynTensor::Float(rhs)], vec![bool_output(&[4], &cpu)]);
    assert_eq!(bool_values(&outputs[0]), vec![true, false, false, true]);
}

#[test]
fn non_contiguous_input_is_materialized() {
    require_cc!();
    let cpu = Cpu::default();
    let a = te::placeholder(vec![2, 2], DataType::Float32, "A").unwrap();
    let b = te::placeholder(vec![2, 2], DataType::Float32, "B").unwrap();
    let c = te::compute(vec![2, 2], "C", |axes| a.at([&axes[0], &axes[1]]) + b.at([&axes[0], &axes[1]])).unwrap();
    let backend = CCompileBackend::compile(&te::lower(&c).unwrap(), &cpu, &Default::default()).unwrap();

    let base = f32_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], &cpu);
    let view = base.transpose(0, 1).unwrap();
    assert!(!view.is_contiguous());
    let b = f32_tensor(vec![10.0, 20.0, 30.0, 40.0], vec![2, 2], &cpu);

    let outputs = run(&backend, vec![DynTensor::Float(view), DynTensor::Float(b)], vec![f32_output(&[2, 2], &cpu)]);
    // view = [[1, 3], [2, 4]]; + [[10, 20], [30, 40]] = [[11, 23], [32, 44]]
    assert_eq!(f32_values(&outputs[0]), vec![11.0, 23.0, 32.0, 44.0]);
}

fn function_alloc_buffer() -> Function {
    let mut builder = FunctionBuilder::new("main");
    let a = builder.param("A", [4], DataType::Float32);
    let c = builder.output_param("C", [4], DataType::Float32);
    let y = builder.alloc_buffer("Y", [4], DataType::Float32);

    let stage_y = tir::grid([("i", 4)], |[i]| {
        let mut block = tir::BlockBuilder::new();
        let vi = block.spatial_axis("vi", 4, i);
        block.body(y.store([&vi], a.load([&vi]) * 2.0f32));
        block.build("Y").unwrap()
    });
    let stage_c = tir::grid([("i", 4)], |[i]| {
        let mut block = tir::BlockBuilder::new();
        let vi = block.spatial_axis("vi", 4, i);
        block.body(c.store([&vi], y.load([&vi]) + 1.0f32));
        block.build("C").unwrap()
    });

    builder.finish(Stmt::Seq(vec![stage_y, stage_c]))
}

#[test]
fn function_alloc_buffer_runs() {
    require_cc!();
    let cpu = Cpu::default();
    let func = function_alloc_buffer();
    let generated = generate_c(&func).unwrap();
    assert!(generated.source.contains("calloc("), "{}", generated.source);
    assert!(generated.source.contains("free("), "{}", generated.source);

    let rust = luma_tvm::runtime::rust::generate_rust(&func).unwrap();
    assert!(rust.source.contains(": Vec<f32>"), "{}", rust.source);

    let backend = CCompileBackend::compile(&func, &cpu, &Default::default()).unwrap();
    let a = f32_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![4], &cpu);
    let outputs = run(&backend, vec![DynTensor::Float(a)], vec![f32_output(&[4], &cpu)]);
    assert_eq!(f32_values(&outputs[0]), vec![3.0, 5.0, 7.0, 9.0]);
}

#[test]
fn multi_stage_chain() {
    require_cc!();
    let cpu = Cpu::default();
    let a = te::placeholder(vec![4], DataType::Float32, "A").unwrap();
    let b = te::placeholder(vec![4], DataType::Float32, "B").unwrap();
    let c = te::compute(vec![4], "C", |axes| a.at([&axes[0]]) + b.at([&axes[0]])).unwrap();
    let d = te::compute(vec![4], "D", |axes| c.at([&axes[0]]) * a.at([&axes[0]])).unwrap();
    let func = te::lower(&d).unwrap();
    let generated = generate_c(&func).unwrap();
    assert!(generated.source.contains("calloc("), "{}", generated.source);
    assert!(generated.source.contains("free("), "{}", generated.source);

    let backend = CCompileBackend::compile(&func, &cpu, &Default::default()).unwrap();
    let a = f32_tensor(vec![2.0, 3.0, 4.0, 5.0], vec![4], &cpu);
    let b = f32_tensor(vec![1.0, 1.0, 1.0, 1.0], vec![4], &cpu);
    let outputs = run(&backend, vec![DynTensor::Float(a), DynTensor::Float(b)], vec![f32_output(&[4], &cpu)]);
    assert_eq!(f32_values(&outputs[0]), vec![6.0, 12.0, 20.0, 30.0]);
}

#[test]
fn execute_repeatedly_with_different_inputs() {
    require_cc!();
    let cpu = Cpu::default();
    let backend = CCompileBackend::compile(&elementwise(), &cpu, &Default::default()).unwrap();

    let a = f32_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![4], &cpu);
    let b = f32_tensor(vec![1.0, 1.0, 1.0, 1.0], vec![4], &cpu);
    let first = run(&backend, vec![DynTensor::Float(a.clone()), DynTensor::Float(b)], vec![f32_output(&[4], &cpu)]);
    assert_eq!(f32_values(&first[0]), vec![2.0, 3.0, 4.0, 5.0]);

    let c = f32_tensor(vec![10.0, 10.0, 10.0, 10.0], vec![4], &cpu);
    let second = run(&backend, vec![DynTensor::Float(a), DynTensor::Float(c)], vec![f32_output(&[4], &cpu)]);
    assert_eq!(f32_values(&second[0]), vec![11.0, 12.0, 13.0, 14.0]);
    assert_eq!(f32_values(&first[0]), vec![2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn input_validation_errors() {
    require_cc!();
    let cpu = Cpu::default();
    let backend = CCompileBackend::compile(&elementwise(), &cpu, &Default::default()).unwrap();

    assert!(matches!(backend.execute(&[]), Err(CCompileError::ArgCount { expected: 3, got: 0 })));

    let a = f32_tensor(vec![1.0; 4], vec![4], &cpu);
    let wrong_dtype = i32_tensor(vec![1; 4], vec![4], &cpu);
    assert!(matches!(
        backend.execute(&[DynTensor::Float(a.clone()), DynTensor::Int(wrong_dtype), f32_output(&[4], &cpu)]),
        Err(CCompileError::InputDtype { index: 1, .. })
    ));

    let wrong_shape = f32_tensor(vec![1.0; 8], vec![8], &cpu);
    assert!(matches!(
        backend.execute(&[DynTensor::Float(a), DynTensor::Float(wrong_shape), f32_output(&[4], &cpu)]),
        Err(CCompileError::InputShape { index: 1, .. })
    ));
}

#[test]
fn zero_sized_and_rank_zero() {
    require_cc!();
    let cpu = Cpu::default();

    let a = te::placeholder(vec![0], DataType::Float32, "A").unwrap();
    let c = te::compute(vec![0], "C", |axes| a.at([&axes[0]]) + 1.0f32).unwrap();
    let backend = CCompileBackend::compile(&te::lower(&c).unwrap(), &cpu, &Default::default()).unwrap();
    let input = f32_tensor(vec![], vec![0], &cpu);
    let outputs = run(&backend, vec![DynTensor::Float(input)], vec![f32_output(&[0], &cpu)]);
    assert!(f32_values(&outputs[0]).is_empty());

    let c = te::compute(vec![], "C", |_axes| 42.0f32.into()).unwrap();
    let backend = CCompileBackend::compile(&te::lower(&c).unwrap(), &cpu, &Default::default()).unwrap();
    let outputs = run(&backend, vec![], vec![f32_output(&[], &cpu)]);
    assert_eq!(f32_values(&outputs[0]), vec![42.0]);
}

#[test]
fn rejects_scalar_params_and_missing_outputs() {
    require_cc!();
    let cpu = Cpu::default();

    let mut builder = FunctionBuilder::new("main");
    let a = builder.output_param("A", [4], DataType::Float32);
    let n = builder.scalar_param("n", DataType::Int32);
    let body = tir::grid([("i", 4)], |[i]| a.store([i], n.expr()));
    let func = builder.finish(body);
    assert!(matches!(
        CCompileBackend::compile(&func, &cpu, &Default::default()),
        Err(CCompileError::ScalarParamUnsupported { index: 1, .. })
    ));

    let mut builder = FunctionBuilder::new("main");
    let a = builder.param("A", [4], DataType::Float32);
    let func = builder.finish(Stmt::Evaluate(a.load([0usize])));
    assert!(matches!(CCompileBackend::compile(&func, &cpu, &Default::default()), Err(CCompileError::NoOutputs)));
}

#[test]
fn parallel_schedule_without_openmp() {
    require_cc!();
    let cpu = Cpu::default();
    let mut schedule = Schedule::new(elementwise()).unwrap();
    let block = schedule.get_block("C").unwrap();
    let loop_var = schedule.get_loops(&block).unwrap()[0].clone();
    let (outer, inner) = schedule.split(&loop_var, 2).unwrap();
    schedule.parallel(outer).unwrap();
    schedule.vectorize(inner).unwrap();
    let func = schedule.function().unwrap();

    let options = CCompileOptions { openmp: OpenMpPolicy::Disable, ..Default::default() };
    let backend = CCompileBackend::compile_with(&func, &cpu, &options).unwrap();

    let a = f32_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![4], &cpu);
    let b = f32_tensor(vec![5.0, 6.0, 7.0, 8.0], vec![4], &cpu);
    let outputs = run(&backend, vec![DynTensor::Float(a), DynTensor::Float(b)], vec![f32_output(&[4], &cpu)]);
    assert_eq!(f32_values(&outputs[0]), vec![6.0, 8.0, 10.0, 12.0]);
}

#[test]
fn two_kernels_named_main_are_independent() {
    require_cc!();
    let cpu = Cpu::default();
    let add = CCompileBackend::compile(&elementwise(), &cpu, &Default::default()).unwrap();

    let a = te::placeholder(vec![4], DataType::Float32, "A").unwrap();
    let b = te::placeholder(vec![4], DataType::Float32, "B").unwrap();
    let c = te::compute(vec![4], "C", |axes| a.at([&axes[0]]) * b.at([&axes[0]])).unwrap();
    let mul = CCompileBackend::compile(&te::lower(&c).unwrap(), &cpu, &Default::default()).unwrap();

    let lhs = f32_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![4], &cpu);
    let rhs = f32_tensor(vec![2.0, 2.0, 2.0, 2.0], vec![4], &cpu);
    let sum = run(&add, vec![DynTensor::Float(lhs.clone()), DynTensor::Float(rhs.clone())], vec![f32_output(&[4], &cpu)]);
    let product = run(&mul, vec![DynTensor::Float(lhs), DynTensor::Float(rhs)], vec![f32_output(&[4], &cpu)]);
    assert_eq!(f32_values(&sum[0]), vec![3.0, 4.0, 5.0, 6.0]);
    assert_eq!(f32_values(&product[0]), vec![2.0, 4.0, 6.0, 8.0]);
}
