use luma_tvm::{
    ir::{DType, FloatDType, tirx},
    runtime::{CompiledKernel, DynTensor, Float, Tensor, c::CCompiledKernel, target::Cpu},
};

fn main() -> anyhow::Result<()> {
    let func = tirx_transpose()?;
    let execute = func.compile::<CCompiledKernel>(&Default::default())?;

    let cpu = Cpu::default();
    let x = Tensor::randn(0.0, 1.0, (4, 4), (&cpu, FloatDType::F32))?;
    let y = Tensor::<Cpu, Float>::zeros((4, 4), &cpu)?;
    println!("input:\n{}", x);

    let dyn_x = DynTensor::Float(x.clone());
    let dyn_y = DynTensor::Float(y.clone());
    execute.run(&[dyn_x, dyn_y])?;
    println!("output:\n{}", y);

    Ok(())
}

fn tirx_transpose() -> anyhow::Result<tirx::Function> {
    let mut func = tirx::FunctionBuilder::new("transpose");

    let x = func.param_tensor("x", (4, 4), DType::F32);
    let y = func.param_output("y", (4, 4), DType::F32);
    let xt = x.transpose(0, 1)?;

    let body = tirx::grid([("i", 4), ("j", 4)], |[i, j]| {
        let mut block = tirx::BlockBuilder::new();
        let vi = block.spatial_axis("vi", 4, i);
        let vj = block.spatial_axis("vj", 4, j);

        block.body(y.store([&vi, &vj], xt.load([&vi, &vj])));

        block.build("Y").unwrap()
    });

    Ok(func.build(body))
}
