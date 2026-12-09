use luma_cpu::Cpu;
use luma_tensor::{DynTensor, Float, FloatDType, Tensor};
use luma_tvm::{
    ir::{DType, tirx},
    runtime::{CompiledKernel, c::CCompiledKernel},
};
use std::time::Instant;

fn main() {
    println!("{}", tir_matmul_relu().unwrap());
    if let Err(err) = compile_and_run() {
        eprintln!("{}", err);
    }
}

fn compile_and_run() -> anyhow::Result<()> {
    let cpu = Cpu::default();
    let a = Tensor::<Cpu>::randn(0.0, 1.0, (128, 128), (&cpu, FloatDType::F32))?;
    let b = Tensor::<Cpu>::randn(0.0, 1.0, (128, 128), (&cpu, FloatDType::F32))?;

    let dyn_a = &DynTensor::Float(a.clone());
    let dyn_b = &DynTensor::Float(b.clone());

    let out1 = DynTensor::Float(Tensor::<Cpu, Float>::zeros((128, 128), &cpu)?);
    let out2 = DynTensor::Float(Tensor::<Cpu, Float>::zeros((128, 128), &cpu)?);

    // Origin function
    let origin_func = tir_matmul_relu()?;
    let origin_exec = origin_func.compile::<CCompiledKernel>(&Default::default())?;
    eval_time("origin", || {
        origin_exec.run(&[dyn_a.clone(), dyn_b.clone(), out1.clone()]).unwrap();
    });
    println!("");

    // Schedule
    for jfactor in [4, 8, 16, 32, 64] {
        let func = tir_schedule(jfactor)?;
        let exe = func.compile::<CCompiledKernel>(&Default::default())?;
        exe.run(&[dyn_a.clone(), dyn_b.clone(), out2.clone()])?;

        let c1 = out1.as_float().unwrap();
        let c2 = out2.as_float().unwrap();
        println!("{} 检查: {}", format!("jfactor {}", jfactor), c1.allclose(c2, 1e-2, 1e-2)?);

        eval_time(format!("jfactor {}", jfactor), || {
            exe.run(&[dyn_a.clone(), dyn_b.clone(), out2.clone()]).unwrap();
        });
        println!("");
    }

    Ok(())
}

fn eval_time<F: FnMut() -> ()>(name: impl Into<String>, mut f: F) {
    let start = Instant::now();

    for _ in 0..50 {
        f();
    }

    let duration = start.elapsed();
    println!("{} 耗时: {:?}", name.into(), duration);
}

#[allow(unused)]
fn tir_schedule(jfactor: usize) -> anyhow::Result<tirx::Function> {
    let func = tir_matmul_relu()?;
    let mut sch = tirx::Schedule::new(func)?;
    let block_y = sch.get_block("Y")?;
    let loops = sch.get_loops(&block_y)?;
    let (i, j, k) = (&loops[0], &loops[1], &loops[2]);
    let (j0, j1) = sch.split(j, jfactor)?;
    sch.reorder(&block_y, &[i.clone(), j0, k.clone(), j1])?;
    let func = sch.function()?;
    // print!("{}", func);
    Ok(func)
}

#[allow(unused)]
fn tir_matmul() -> anyhow::Result<tirx::Function> {
    let mut builder = tirx::FunctionBuilder::new("matmul");

    // tir 函数参数
    let buf_a = builder.param_tensor("A", [128, 128], DType::F32);
    let buf_b = builder.param_tensor("B", [128, 128], DType::F32);
    let buf_c = builder.param_output("C", [128, 128], DType::F32);

    // body 部分
    let body = tirx::grid([("i", 128), ("j", 128), ("k", 128)], |[i, j, k]| {
        let mut block = tirx::BlockBuilder::new();
        let vi = block.spatial_axis("vi", 128, i);
        let vj = block.spatial_axis("vj", 128, j);
        let vk = block.reduce_axis("vk", 128, k);

        let init = buf_c.store([&vi, &vj], 0.0);
        block.init(init);

        let v = buf_a.load([&vi, &vk]) * buf_b.load([&vk, &vj]) + buf_c.load([&vi, &vj]);
        let body = buf_c.store([&vi, &vj], v);
        block.body(body);

        block.build("C").unwrap()
    });

    let function = builder.build(body);
    println!("{}", function);
    Ok(function)
}

#[allow(unused)]
fn tir_matmul_relu() -> anyhow::Result<tirx::Function> {
    let mut builder = tirx::FunctionBuilder::new("matmul");

    // tir 函数参数
    let buf_a = builder.param_tensor("A", [128, 128], DType::F32);
    let buf_b = builder.param_tensor("B", [128, 128], DType::F32);
    let buf_c = builder.param_output("C", [128, 128], DType::F32);

    // 临时 buffer
    let buf_y = builder.alloc_buffer("Y", [128, 128], DType::F32);

    // body 部分
    let mm_body = tirx::grid([("i", 128), ("j", 128), ("k", 128)], |[i, j, k]| {
        let mut block = tirx::BlockBuilder::new();
        let vi = block.spatial_axis("vi", 128, i);
        let vj = block.spatial_axis("vj", 128, j);
        let vk = block.reduce_axis("vk", 128, k);

        let init = buf_y.store([&vi, &vj], 0.0);
        block.init(init);

        let v = buf_a.load([&vi, &vk]) * buf_b.load([&vk, &vj]) + buf_y.load([&vi, &vj]);
        let body = buf_y.store([&vi, &vj], v);
        block.body(body);

        block.build("Y").unwrap()
    });

    let relu_body = tirx::grid([("i", 128), ("j", 128)], |[i, j]| {
        let mut block = tirx::BlockBuilder::new();
        let vi = block.spatial_axis("vi", 128, i);
        let vj = block.spatial_axis("vj", 128, j);

        let v = buf_y.load([&vi, &vj]);
        let v = tirx::max(0.0, v);
        let body = buf_c.store([&vi, &vj], v);
        block.body(body);

        block.build("C").unwrap()
    });

    let function = builder.build(tirx::Stmt::Seq(vec![mm_body, relu_body]));
    // println!("{}", function);
    Ok(function)
}
