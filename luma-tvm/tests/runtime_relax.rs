mod common;

use luma_cpu::{Cpu, CpuFloatStorage};
use luma_tensor::{DynTensor, Float, Shape, Tensor};
use luma_tvm::ir::TensorType;
use luma_tvm::ir::relax::{FunctionBuilder as RelaxFunctionBuilder, ValueType};
use luma_tvm::ir::te;
use luma_tvm::ir::tir::stmt::seq;
use luma_tvm::ir::tir::{DType, Function, FunctionBuilder as TirFunctionBuilder, grid};
use luma_tvm::module::Module;
use luma_tvm::runtime::c::CCompiledKernel;
use luma_tvm::runtime::{ModuleRuntime, VirtualMachine};

fn f32_tensor(values: Vec<f32>, shape: Vec<usize>, cpu: &Cpu) -> DynTensor<Cpu> {
    DynTensor::Float(Tensor::<Cpu, Float>::from_vec_f32(values, Shape::new(shape), cpu).unwrap())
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

fn add_tir() -> Function {
    let a = te::placeholder(vec![4], DType::F32, "A").unwrap();
    let b = te::placeholder(vec![4], DType::F32, "B").unwrap();
    let c = te::compute(vec![4], "C", |axes| a.at([&axes[0]]) + b.at([&axes[0]])).unwrap();
    te::lower_named("add", &c).unwrap()
}

fn add_module() -> Module {
    let out = TensorType::new([4], DType::F32);
    let mut module = Module::new();
    module.add_tir(add_tir()).unwrap();

    let mut builder = RelaxFunctionBuilder::new("main", ValueType::Tensor(out.clone()));
    let x = builder.param_typed("x", ValueType::Tensor(out.clone()));
    let y = builder.param_typed("y", ValueType::Tensor(out.clone()));
    let z = builder.call_tir("z", "add", [x, y], vec![out]).unwrap();
    builder.ret(z);

    module.add_relax(builder.build().unwrap()).unwrap();
    module.set_entry("main").unwrap();
    module
}

#[test]
fn executes_relax_call_tir() {
    require_cc!();
    let cpu = Cpu::default();
    let executor = ModuleRuntime::<CCompiledKernel>::compile(&add_module(), &Default::default()).unwrap();

    let a = f32_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![4], &cpu);
    let b = f32_tensor(vec![10.0, 20.0, 30.0, 40.0], vec![4], &cpu);
    let outputs = executor.run(&[a, b], &cpu).unwrap();

    assert_eq!(outputs.len(), 1);
    assert_eq!(f32_values(&outputs[0]), vec![11.0, 22.0, 33.0, 44.0]);
}

fn nested_call_module() -> Module {
    let ty = ValueType::tensor([4], DType::F32);
    let out = TensorType::new([4], DType::F32);
    let mut module = Module::new();
    module.add_tir(add_tir()).unwrap();

    let mut helper = RelaxFunctionBuilder::new("helper", ty.clone());
    let x = helper.param_typed("x", ty.clone());
    let y = helper.param_typed("y", ty.clone());
    let sum = helper.call_tir("sum", "add", [x, y], vec![out.clone()]).unwrap();
    helper.ret(sum);
    module.add_relax(helper.build().unwrap()).unwrap();

    let mut main = RelaxFunctionBuilder::new("main", ty.clone());
    let x = main.param_typed("x", ty.clone());
    let y = main.param_typed("y", ty.clone());
    let first = main.call("first", "helper", [x, y.clone()], ty.clone());
    let second = main.call("second", "helper", [first, y], ty.clone());
    main.ret(second);
    module.add_relax(main.build().unwrap()).unwrap();
    module.set_entry("main").unwrap();
    module
}

#[test]
fn compile_borrows_module_and_can_run_again() {
    require_cc!();
    let cpu = Cpu::default();
    let module = add_module();

    let executable = module.compile::<CCompiledKernel>(&Default::default()).unwrap();
    assert_eq!(executable.entry(), "main");
    assert!(executable.function_names().any(|name| name == "main"));
    assert!(executable.kernel_names().any(|name| name == "add"));

    let a = f32_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![4], &cpu);
    let b = f32_tensor(vec![10.0, 20.0, 30.0, 40.0], vec![4], &cpu);
    let outputs = VirtualMachine::new(&executable, &cpu).run(&[a, b]).unwrap();
    assert_eq!(f32_values(&outputs[0]), vec![11.0, 22.0, 33.0, 44.0]);

    // Compilation borrowed the module: it is still usable afterwards.
    assert!(module.get("main").is_some());
    let second = module.compile::<CCompiledKernel>(&Default::default()).unwrap();
    assert_eq!(second.entry(), "main");
}

#[test]
fn executes_relax_call() {
    require_cc!();
    let cpu = Cpu::default();
    let executor = ModuleRuntime::<CCompiledKernel>::compile(&nested_call_module(), &Default::default()).unwrap();

    let a = f32_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![4], &cpu);
    let b = f32_tensor(vec![10.0, 20.0, 30.0, 40.0], vec![4], &cpu);
    let outputs = executor.run(&[a, b], &cpu).unwrap();

    assert_eq!(outputs.len(), 1);
    assert_eq!(f32_values(&outputs[0]), vec![21.0, 42.0, 63.0, 84.0]);
}

#[test]
fn executes_tir_entry() {
    require_cc!();
    let cpu = Cpu::default();
    let mut module = Module::new();
    module.add_tir(add_tir()).unwrap();
    module.set_entry("add").unwrap();

    let executor = ModuleRuntime::<CCompiledKernel>::compile(&module, &Default::default()).unwrap();
    let a = f32_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![4], &cpu);
    let b = f32_tensor(vec![10.0, 20.0, 30.0, 40.0], vec![4], &cpu);
    let outputs = executor.run(&[a, b], &cpu).unwrap();

    assert_eq!(f32_values(&outputs[0]), vec![11.0, 22.0, 33.0, 44.0]);
}

fn two_output_tir() -> Function {
    let mut builder = TirFunctionBuilder::new("two");
    let a = builder.param_tensor("A", [4], DType::F32);
    let c = builder.param_output("C", [4], DType::F32);
    let d = builder.param_output("D", [4], DType::F32);
    let body = grid([("i", 4)], |[i]| seq([c.store([i], a.load([i]) + 1.0f32), d.store([i], a.load([i]) - 1.0f32)]));
    builder.build(body)
}

fn multi_output_module() -> Module {
    let out = TensorType::new([4], DType::F32);
    let mut module = Module::new();
    module.add_tir(two_output_tir()).unwrap();

    let mut builder =
        RelaxFunctionBuilder::new("main", ValueType::Tuple(vec![ValueType::Tensor(out.clone()), ValueType::Tensor(out.clone())]));
    let x = builder.param_typed("x", ValueType::Tensor(out.clone()));
    let pair = builder.call_tir("pair", "two", [x], vec![out.clone(), out]).unwrap();
    builder.ret(pair);

    module.add_relax(builder.build().unwrap()).unwrap();
    module.set_entry("main").unwrap();
    module
}

#[test]
fn executes_multi_output_call_tir() {
    require_cc!();
    let cpu = Cpu::default();
    let executor = ModuleRuntime::<CCompiledKernel>::compile(&multi_output_module(), &Default::default()).unwrap();

    let x = f32_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![4], &cpu);
    let outputs = executor.run(&[x], &cpu).unwrap();

    assert_eq!(outputs.len(), 2);
    assert_eq!(f32_values(&outputs[0]), vec![2.0, 3.0, 4.0, 5.0]);
    assert_eq!(f32_values(&outputs[1]), vec![0.0, 1.0, 2.0, 3.0]);
}
