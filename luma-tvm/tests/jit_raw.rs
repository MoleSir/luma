use std::ffi::c_void;

use luma_tvm::ir::te;
use luma_tvm::ir::tir::stmt::seq;
use luma_tvm::ir::tir::{DataType, Function, FunctionBuilder, Schedule, grid};
use luma_tvm::runtime::compile::c::{CCompileError, CompiledKernel};

fn cc_available() -> bool {
    let cc = std::env::var_os("LUMA_TVM_CC").unwrap_or_else(|| "cc".into());
    std::process::Command::new(cc).arg("--version").output().map(|output| output.status.success()).unwrap_or(false)
}

macro_rules! require_cc {
    () => {
        if !cc_available() {
            if std::env::var_os("LUMA_TVM_REQUIRE_CC").is_some() {
                panic!("LUMA_TVM_REQUIRE_CC is set but no C compiler is available");
            }
            eprintln!("skipping: no C compiler available");
            return;
        }
    };
}

fn elementwise() -> Function {
    let a = te::placeholder(vec![4], DataType::Float32, "A").unwrap();
    let b = te::placeholder(vec![4], DataType::Float32, "B").unwrap();
    let c = te::compute(vec![4], "C", |axes| a.at([&axes[0]]) + b.at([&axes[0]])).unwrap();
    te::lower(&c).unwrap()
}

fn matmul() -> Function {
    let a = te::placeholder(vec![2, 3], DataType::Float32, "A").unwrap();
    let b = te::placeholder(vec![3, 2], DataType::Float32, "B").unwrap();
    let k = te::reduce_axis("k", 3);
    let c = te::compute(vec![2, 2], "C", |axes| te::sum(a.at([&axes[0], &k.var]) * b.at([&k.var, &axes[1]]), k.clone())).unwrap();
    te::lower(&c).unwrap()
}

fn chain() -> Function {
    let a = te::placeholder(vec![4], DataType::Float32, "A").unwrap();
    let b = te::placeholder(vec![4], DataType::Float32, "B").unwrap();
    let c = te::compute(vec![4], "C", |axes| a.at([&axes[0]]) + b.at([&axes[0]])).unwrap();
    let d = te::compute(vec![4], "D", |axes| c.at([&axes[0]]) * a.at([&axes[0]])).unwrap();
    te::lower(&d).unwrap()
}

#[test]
fn elementwise_add_runs() {
    require_cc!();
    let kernel = CompiledKernel::compile(&elementwise(), &Default::default()).unwrap();
    assert_eq!(kernel.params().len(), 3);

    let mut a = vec![1.0f32, 2.0, 3.0, 4.0];
    let mut b = vec![10.0f32, 20.0, 30.0, 40.0];
    let mut out = vec![0.0f32; 4];
    let mut args = vec![a.as_mut_ptr() as *mut c_void, b.as_mut_ptr() as *mut c_void, out.as_mut_ptr() as *mut c_void];
    unsafe { kernel.invoke_raw(&mut args).unwrap() };
    assert_eq!(out, vec![11.0, 22.0, 33.0, 44.0]);
}

#[test]
fn scheduled_elementwise_runs() {
    require_cc!();
    let mut schedule = Schedule::new(elementwise()).unwrap();
    let block = schedule.get_block("C").unwrap();
    let loop_var = schedule.get_loops(&block).unwrap()[0].clone();
    let (outer, inner) = schedule.split(loop_var, 2).unwrap();
    schedule.parallel(outer).unwrap();
    schedule.vectorize(inner).unwrap();
    let func = schedule.function().unwrap();
    let kernel = CompiledKernel::compile(&func, &Default::default()).unwrap();

    let mut a = vec![1.0f32, 2.0, 3.0, 4.0];
    let mut b = vec![5.0f32, 6.0, 7.0, 8.0];
    let mut out = vec![0.0f32; 4];
    let mut args = vec![a.as_mut_ptr() as *mut c_void, b.as_mut_ptr() as *mut c_void, out.as_mut_ptr() as *mut c_void];
    unsafe { kernel.invoke_raw(&mut args).unwrap() };
    assert_eq!(out, vec![6.0, 8.0, 10.0, 12.0]);
}

#[test]
fn matmul_runs() {
    require_cc!();
    let kernel = CompiledKernel::compile(&matmul(), &Default::default()).unwrap();

    let mut a = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut b = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut out = vec![0.0f32; 4];
    let mut args = vec![a.as_mut_ptr() as *mut c_void, b.as_mut_ptr() as *mut c_void, out.as_mut_ptr() as *mut c_void];
    unsafe { kernel.invoke_raw(&mut args).unwrap() };
    assert_eq!(out, vec![22.0, 28.0, 49.0, 64.0]);
}

#[test]
fn multi_stage_materializes_with_heap_buffers() {
    require_cc!();
    let func = chain();
    let generated = luma_tvm::runtime::compile::c::generate_c(&func).unwrap();
    assert!(generated.source.contains("calloc("), "{}", generated.source);
    assert!(generated.source.contains("free("), "{}", generated.source);

    let kernel = CompiledKernel::compile(&func, &Default::default()).unwrap();
    let mut a = vec![2.0f32, 3.0, 4.0, 5.0];
    let mut b = vec![1.0f32, 1.0, 1.0, 1.0];
    let mut out = vec![0.0f32; 4];
    let mut args = vec![a.as_mut_ptr() as *mut c_void, b.as_mut_ptr() as *mut c_void, out.as_mut_ptr() as *mut c_void];
    unsafe { kernel.invoke_raw(&mut args).unwrap() };
    assert_eq!(out, vec![6.0, 12.0, 20.0, 30.0]);
}

#[test]
fn same_kernel_runs_twice_with_independent_outputs() {
    require_cc!();
    let kernel = CompiledKernel::compile(&elementwise(), &Default::default()).unwrap();

    let mut a = vec![1.0f32, 2.0, 3.0, 4.0];
    let mut b = vec![1.0f32, 1.0, 1.0, 1.0];
    let mut first = vec![0.0f32; 4];
    let mut args = vec![a.as_mut_ptr() as *mut c_void, b.as_mut_ptr() as *mut c_void, first.as_mut_ptr() as *mut c_void];
    unsafe { kernel.invoke_raw(&mut args).unwrap() };
    assert_eq!(first, vec![2.0, 3.0, 4.0, 5.0]);

    let mut c = vec![10.0f32, 10.0, 10.0, 10.0];
    let mut second = vec![0.0f32; 4];
    let mut args = vec![a.as_mut_ptr() as *mut c_void, c.as_mut_ptr() as *mut c_void, second.as_mut_ptr() as *mut c_void];
    unsafe { kernel.invoke_raw(&mut args).unwrap() };
    assert_eq!(second, vec![11.0, 12.0, 13.0, 14.0]);
    assert_eq!(first, vec![2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn invoke_raw_rejects_wrong_argument_count() {
    require_cc!();
    let kernel = CompiledKernel::compile(&elementwise(), &Default::default()).unwrap();
    let result = unsafe { kernel.invoke_raw(&mut []) };
    assert!(matches!(result, Err(CCompileError::ArgCount { expected: 3, got: 0 })));
}

#[test]
fn invoke_raw_rejects_null_and_aliased_buffers() {
    require_cc!();
    let kernel = CompiledKernel::compile(&elementwise(), &Default::default()).unwrap();

    let mut out = vec![0.0f32; 4];
    let mut args = vec![std::ptr::null_mut(), std::ptr::null_mut(), out.as_mut_ptr() as *mut c_void];
    assert!(matches!(unsafe { kernel.invoke_raw(&mut args) }, Err(CCompileError::NullArgument { index: 0, .. })));

    let mut a = vec![1.0f32; 4];
    let pointer = a.as_mut_ptr() as *mut c_void;
    let mut args = vec![pointer, pointer, out.as_mut_ptr() as *mut c_void];
    assert!(matches!(unsafe { kernel.invoke_raw(&mut args) }, Err(CCompileError::AliasedArguments { first: 0, second: 1 })));
}

#[test]
fn zero_sized_buffers_are_allowed() {
    require_cc!();
    let a = te::placeholder(vec![0], DataType::Float32, "A").unwrap();
    let c = te::compute(vec![0], "C", |axes| a.at([&axes[0]]) + 1.0f32).unwrap();
    let kernel = CompiledKernel::compile(&te::lower(&c).unwrap(), &Default::default()).unwrap();

    let mut args = vec![std::ptr::null_mut(), std::ptr::null_mut()];
    unsafe { kernel.invoke_raw(&mut args).unwrap() };
}

#[test]
fn multiple_outputs_follow_param_order() {
    require_cc!();
    let mut builder = FunctionBuilder::new("main");
    let a = builder.param("A", [4], DataType::Float32);
    let c = builder.output_param("C", [4], DataType::Float32);
    let d = builder.output_param("D", [4], DataType::Float32);
    let body = grid([("i", 4)], |[i]| seq([c.store([i], a.load([i]) + 1.0f32), d.store([i], a.load([i]) * 2.0f32)]));
    let kernel = CompiledKernel::compile(&builder.finish(body), &Default::default()).unwrap();

    let mut a = vec![1.0f32, 2.0, 3.0, 4.0];
    let mut c = vec![0.0f32; 4];
    let mut d = vec![0.0f32; 4];
    let mut args = vec![a.as_mut_ptr() as *mut c_void, c.as_mut_ptr() as *mut c_void, d.as_mut_ptr() as *mut c_void];
    unsafe { kernel.invoke_raw(&mut args).unwrap() };
    assert_eq!(c, vec![2.0, 3.0, 4.0, 5.0]);
    assert_eq!(d, vec![2.0, 4.0, 6.0, 8.0]);
}

#[test]
fn scalar_params_are_passed_through_invoke_raw() {
    require_cc!();
    let mut builder = FunctionBuilder::new("main");
    let a = builder.output_param("A", [4], DataType::Float32);
    let n = builder.scalar_param("n", DataType::Index);
    let body = grid([("i", 4)], |[i]| a.store([i], n.expr()));
    let kernel = CompiledKernel::compile(&builder.finish(body), &Default::default()).unwrap();

    let mut out = vec![0.0f32; 4];
    let mut n = 7i64;
    let mut args = vec![out.as_mut_ptr() as *mut c_void, &mut n as *mut i64 as *mut c_void];
    unsafe { kernel.invoke_raw(&mut args).unwrap() };
    assert_eq!(out, vec![7.0; 4]);
}
