use luma_tvm::{
    Module,
    ir::{DType, Shape, TensorType, relax, tirx},
    runtime::c::CCompiledKernel,
    runtime::target::{Cpu, CpuFloatStorage},
    runtime::{DynTensor, Float, Tensor, VirtualMachine},
};

fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
    }
}

fn run() -> anyhow::Result<()> {
    let (m, n, k) = (4, 4, 4);
    let module = build_module(m, n, k)?;
    let names = module.functions().map(|func| func.name.as_str()).collect::<Vec<_>>();
    println!("module functions: {names:?}");

    let cpu = Cpu::default();
    let exe = module.compile::<CCompiledKernel>(&Default::default())?;
    let vm = VirtualMachine::new(&exe, &cpu);

    let x = f32_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![1, m], &cpu)?;
    let w0 = f32_tensor(identity(n), vec![n, m], &cpu)?;
    let b0 = f32_tensor(vec![0.5; n], vec![n], &cpu)?;
    let w1 = f32_tensor(identity(k), vec![k, n], &cpu)?;
    let b1 = f32_tensor(vec![0.0; k], vec![k], &cpu)?;

    let outputs = vm.run(&[x, w0, b0, w1, b1])?;
    println!("result: {:?}", f32_values(&outputs[0])?);
    Ok(())
}

/// Build the Relax entry first and register the TIR callees afterwards.
/// References are names, so construction order does not matter.
fn build_module(m: usize, n: usize, k: usize) -> anyhow::Result<Module> {
    let mut module = Module::new();
    module.add_relax(relax_main(m, n, k)?)?;

    module.add_tir(tir_linear("linear0", m, n)?)?;
    module.add_tir(tir_relu("relu0", n)?)?;
    module.add_tir(tir_linear("linear1", n, k)?)?;

    module.set_entry("main")?;
    module.validate()?;
    Ok(module)
}

fn relax_main(m: usize, n: usize, k: usize) -> anyhow::Result<relax::Function> {
    let hidden = TensorType::new([1, n], DType::F32);
    let out = TensorType::new([1, k], DType::F32);

    let mut builder = relax::FunctionBuilder::new("main", relax::ValueType::Tensor(out.clone()));
    let x = builder.param_tensor("x", [1, m], DType::F32);
    let w0 = builder.param_tensor("W0", [n, m], DType::F32);
    let b0 = builder.param_tensor("b0", [n], DType::F32);
    let w1 = builder.param_tensor("W1", [k, n], DType::F32);
    let b1 = builder.param_tensor("b1", [k], DType::F32);

    let lv0 = builder.call_tir("lv0", "linear0", [x, w0, b0], vec![hidden.clone()])?;
    let lv1 = builder.call_tir("lv1", "relu0", [lv0], vec![hidden])?;
    let out = builder.call_tir("out", "linear1", [lv1, w1, b1], vec![out])?;
    builder.ret(out);

    Ok(builder.build()?)
}

fn tir_relu(name: &str, n: usize) -> anyhow::Result<tirx::Function> {
    let mut builder = tirx::FunctionBuilder::new(name);
    let x = builder.param_tensor("X", [1, n], DType::F32);
    let y = builder.param_output("Y", [1, n], DType::F32);

    let body = tirx::grid([("i", 1), ("j", n)], |[i, j]| {
        let mut block = tirx::BlockBuilder::new("Y");
        let vi = block.axis_spatial("vi", 1, i);
        let vj = block.axis_spatial("vj", n, j);
        block.body(y.store([&vi, &vj], tirx::max(0.0f32, x.load([&vi, &vj]))));
        block.build().unwrap()
    });

    Ok(builder.build(body))
}

fn tir_linear(name: &str, m: usize, n: usize) -> anyhow::Result<tirx::Function> {
    let mut builder = tirx::FunctionBuilder::new(name);
    let x = builder.param_tensor("X", [1, m], DType::F32);
    let w = builder.param_tensor("W", [n, m], DType::F32);
    let b = builder.param_tensor("b", [n], DType::F32);
    let y = builder.param_output("Y", [1, n], DType::F32);
    let t = builder.alloc_buffer("T", [1, n], DType::F32);

    let mm = tirx::grid([("i", 1), ("j", n), ("kk", m)], |[i, j, kk]| {
        let mut block = tirx::BlockBuilder::new("T");
        let vi = block.axis_spatial("vi", 1, i);
        let vj = block.axis_spatial("vj", n, j);
        let vk = block.axis_reduce("vk", m, kk);
        block.init(t.store([&vi, &vj], 0.0f32));
        block.body(t.store([&vi, &vj], x.load([&vi, &vk]) * w.load([&vj, &vk]) + t.load([&vi, &vj])));
        block.build().unwrap()
    });

    let add = tirx::grid([("i", 1), ("j", n)], |[i, j]| {
        let mut block = tirx::BlockBuilder::new("Y");
        let vi = block.axis_spatial("vi", 1, i);
        let vj = block.axis_spatial("vj", n, j);
        block.body(y.store([&vi, &vj], t.load([&vi, &vj]) + b.load([&vj])));
        block.build().unwrap()
    });

    Ok(builder.build(tirx::Stmt::Seq(vec![mm, add])))
}

fn identity(n: usize) -> Vec<f32> {
    let mut values = vec![0.0; n * n];
    for i in 0..n {
        values[i * n + i] = 1.0;
    }
    values
}

fn f32_tensor(values: Vec<f32>, shape: Vec<usize>, cpu: &Cpu) -> anyhow::Result<DynTensor<Cpu>> {
    Ok(DynTensor::Float(Tensor::<Cpu, Float>::from_vec_f32(values, Shape::new(shape), cpu)?))
}

fn f32_values(tensor: &DynTensor<Cpu>) -> anyhow::Result<Vec<f32>> {
    let DynTensor::Float(tensor) = tensor else { anyhow::bail!("expected a float tensor") };
    match &*tensor.storage_read()? {
        CpuFloatStorage::F32(values, _) => Ok(values.clone()),
        _ => anyhow::bail!("expected f32 storage"),
    }
}
