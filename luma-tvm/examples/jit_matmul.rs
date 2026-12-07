use std::time::Instant;

use luma_cpu::{Cpu, CpuFloatStorage};
use luma_tensor::{DynTensor, Float, Shape, Tensor};
use luma_tvm::ir::te;
use luma_tvm::ir::tir::{DataType, Schedule};
use luma_tvm::runtime::CompileBackend;
use luma_tvm::runtime::c::{CCompileBackend, CCompileOptions};

fn main() {
    let n = 128usize;

    let a = te::placeholder(vec![n, n], DataType::Float32, "A").unwrap();
    let b = te::placeholder(vec![n, n], DataType::Float32, "B").unwrap();
    let k = te::reduce_axis("k", n);
    let c = te::compute(vec![n, n], "C", |axes| te::sum(a.at([&axes[0], &k.var]) * b.at([&k.var, &axes[1]]), k.clone())).unwrap();

    let func = te::lower(&c).unwrap();
    let mut schedule = Schedule::new(func).unwrap();
    let block = schedule.get_block("C").unwrap();
    let loops = schedule.get_loops(&block).unwrap();
    let (io, ii) = schedule.split(&loops[0], 32).unwrap();
    let (jo, ji) = schedule.split(&loops[1], 32).unwrap();
    schedule.reorder(&block, &[io.clone(), jo.clone(), loops[2].clone(), ii.clone(), ji.clone()]).unwrap();
    schedule.parallel(io).unwrap();
    schedule.vectorize(ji).unwrap();
    let func = schedule.function().unwrap();
    println!("{func}");

    let cpu = Cpu::default();
    let backend = CCompileBackend::compile_with(&func, &cpu, &CCompileOptions::default()).unwrap();

    let a_values: Vec<f32> = (0..n * n).map(|index| ((index * 7 + 3) % 23) as f32 / 23.0).collect();
    let b_values: Vec<f32> = (0..n * n).map(|index| ((index * 11 + 5) % 29) as f32 / 29.0).collect();
    let lhs = Tensor::<Cpu, Float>::from_vec_f32(a_values, Shape::new(vec![n, n]), &cpu).unwrap();
    let rhs = Tensor::<Cpu, Float>::from_vec_f32(b_values, Shape::new(vec![n, n]), &cpu).unwrap();

    let output = DynTensor::Float(Tensor::<Cpu, Float>::zeros(Shape::new(vec![n, n]), &cpu).unwrap());

    let start = Instant::now();
    backend.execute(&[DynTensor::Float(lhs.clone()), DynTensor::Float(rhs.clone()), output.clone()]).unwrap();
    let elapsed = start.elapsed();

    let expected = lhs.matmul(&rhs).unwrap();
    let expected = match &*expected.storage_read().unwrap() {
        CpuFloatStorage::F32(values, _) => values.clone(),
        _ => unreachable!(),
    };
    let actual = match &output {
        DynTensor::Float(tensor) => match &*tensor.storage_read().unwrap() {
            CpuFloatStorage::F32(values, _) => values.clone(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    let mismatches = actual.iter().zip(&expected).filter(|(actual, expected)| (**actual - **expected).abs() > 1e-4).count();

    let flops = 2.0 * (n as f64).powi(3);
    println!("{n}x{n}x{n} matmul: {elapsed:?} ({:.2} GFLOPS), mismatches={mismatches}", flops / elapsed.as_secs_f64() / 1e9);
    assert_eq!(mismatches, 0);
}
