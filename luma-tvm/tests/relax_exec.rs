use luma_cpu::{Cpu, CpuFloatStorage};
use luma_tensor::{DynTensor, Float, Shape, Tensor};
use luma_tvm::ir::TensorType;
use luma_tvm::ir::relax::{FuncBuilder, ValueType};
use luma_tvm::ir::te;
use luma_tvm::ir::tir::stmt::seq;
use luma_tvm::ir::tir::{DataType, Function, FunctionBuilder, grid};
use luma_tvm::module::Module;
use luma_tvm::runtime::compile::ModuleExecutor;
use luma_tvm::runtime::compile::c::CpuBackend;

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
    let a = te::placeholder(vec![4], DataType::Float32, "A").unwrap();
    let b = te::placeholder(vec![4], DataType::Float32, "B").unwrap();
    let c = te::compute(vec![4], "C", |axes| a.at([&axes[0]]) + b.at([&axes[0]])).unwrap();
    te::lower(&c).unwrap()
}

fn add_module() -> Module {
    let out = TensorType::new([4], DataType::Float32);
    let mut module = Module::new();
    let add_id = module.add_tir("add", add_tir()).unwrap();

    let mut builder = FuncBuilder::new("main", ValueType::Tensor(out.clone()));
    let x = builder.param("x", ValueType::Tensor(out.clone()));
    let y = builder.param("y", ValueType::Tensor(out.clone()));
    let z = builder.call_tir("z", add_id, [x, y], vec![out]).unwrap();
    builder.ret(z);

    let main = module.add_relax("main", builder.build().unwrap()).unwrap();
    module.set_entry(main).unwrap();
    module
}

#[test]
fn executes_relax_call_tir() {
    require_cc!();
    let cpu = Cpu::default();
    let executor = ModuleExecutor::<CpuBackend>::compile(add_module(), &cpu, &Default::default()).unwrap();

    let a = f32_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![4], &cpu);
    let b = f32_tensor(vec![10.0, 20.0, 30.0, 40.0], vec![4], &cpu);
    let outputs = executor.run(&[a, b]).unwrap();

    assert_eq!(outputs.len(), 1);
    assert_eq!(f32_values(&outputs[0]), vec![11.0, 22.0, 33.0, 44.0]);
}

#[test]
fn executes_tir_entry() {
    require_cc!();
    let cpu = Cpu::default();
    let mut module = Module::new();
    let id = module.add_tir("main", add_tir()).unwrap();
    module.set_entry(id).unwrap();

    let executor = ModuleExecutor::<CpuBackend>::compile(module, &cpu, &Default::default()).unwrap();
    let a = f32_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![4], &cpu);
    let b = f32_tensor(vec![10.0, 20.0, 30.0, 40.0], vec![4], &cpu);
    let outputs = executor.run(&[a, b]).unwrap();

    assert_eq!(f32_values(&outputs[0]), vec![11.0, 22.0, 33.0, 44.0]);
}

fn two_output_tir() -> Function {
    let mut builder = FunctionBuilder::new("two");
    let a = builder.param("A", [4], DataType::Float32);
    let c = builder.output_param("C", [4], DataType::Float32);
    let d = builder.output_param("D", [4], DataType::Float32);
    let body = grid([("i", 4)], |[i]| seq([c.store([i], a.load([i]) + 1.0f32), d.store([i], a.load([i]) - 1.0f32)]));
    builder.finish(body)
}

fn multi_output_module() -> Module {
    let out = TensorType::new([4], DataType::Float32);
    let mut module = Module::new();
    let two_id = module.add_tir("two", two_output_tir()).unwrap();

    let mut builder = FuncBuilder::new("main", ValueType::Tuple(vec![ValueType::Tensor(out.clone()), ValueType::Tensor(out.clone())]));
    let x = builder.param("x", ValueType::Tensor(out.clone()));
    let pair = builder.call_tir("pair", two_id, [x], vec![out.clone(), out]).unwrap();
    builder.ret(pair);

    let main = module.add_relax("main", builder.build().unwrap()).unwrap();
    module.set_entry(main).unwrap();
    module
}

#[test]
fn executes_multi_output_call_tir() {
    require_cc!();
    let cpu = Cpu::default();
    let executor = ModuleExecutor::<CpuBackend>::compile(multi_output_module(), &cpu, &Default::default()).unwrap();

    let x = f32_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![4], &cpu);
    let outputs = executor.run(&[x]).unwrap();

    assert_eq!(outputs.len(), 2);
    assert_eq!(f32_values(&outputs[0]), vec![2.0, 3.0, 4.0, 5.0]);
    assert_eq!(f32_values(&outputs[1]), vec![0.0, 1.0, 2.0, 3.0]);
}
