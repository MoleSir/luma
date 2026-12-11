use luma_tvm::ir::{DType, FloatDType, tirx};
use luma_tvm::runtime::{CompiledKernel, Tensor};
use luma_tvm::runtime::target::Cpu;
use luma_tvm::runtime::c::CCompiledKernel;

fn main() {
    if let Err(err) = result_main() {
        eprintln!("{}", err);
    }
}

fn result_main() -> anyhow::Result<()> {
    let cpu = Cpu::default();
    let a = Tensor::randn(0.0, 1.0, (1024, 1024), (&cpu, FloatDType::F32))?;
    let b = Tensor::randn(0.0, 1.0, (1024, 1024), (&cpu, FloatDType::F32))?;
    let c = Tensor::randn(0.0, 1.0, (1024, 1024), (&cpu, FloatDType::F32))?;
    let ans = a.matmul(&b)?;

    let tests = [
        ("gemm", gemm()?),
        ("gemm_block", gemm_block()?),
        ("schedule1", schedule1()?),
        ("schedule2", schedule2()?),
    ];

    for (name, func) in tests {
        let exe = func.compile::<CCompiledKernel>(&Default::default())?;
        exe.run(&[a.dynamic(), b.dynamic(), c.dynamic()])?;
    
        println!("{}: {}", name, c.allclose(&ans, 1e-3, 1e-3)?);
    }

    Ok(())
}

#[allow(unused)]
fn schedule1() -> anyhow::Result<tirx::Function> {
    let gemm = gemm_block()?;

    let mut sch = tirx::Schedule::new(gemm)?;
    let block_mm = sch.get_block("tmm-16x16")?;
    let ijk = sch.get_loops(&block_mm)?;
    let (i, j, k) = (&ijk[0], &ijk[1], &ijk[2]);
    let (i0, i1) = sch.split(i, 4)?;
    sch.reorder(&block_mm, &[i0, j.clone(), i1, k.clone()])?;

    let function = sch.function()?;
    Ok(function)
}

#[allow(unused)]
fn schedule2() -> anyhow::Result<tirx::Function> {
    let gemm = gemm()?;

    let mut sch = tirx::Schedule::new(gemm)?;
    let block = sch.get_block("C")?;
    let ijk = sch.get_loops(&block)?;
    let (i, j, k) = (&ijk[0], &ijk[1], &ijk[2]);
    let (i0, i1) = sch.split(i, 16)?;
    let (j0, j1) = sch.split(j, 16)?;
    let (k0, k1) = sch.split(k, 16)?;

    sch.reorder(&block, &[i0, j0, k0, i1, j1, k1])?;

    let function = sch.function()?;
    Ok(function)
}

#[allow(unused)]
fn gemm_block() -> anyhow::Result<tirx::Function> {
    let mut func_builder = tirx::FunctionBuilder::new("gemm_block");
    let a = func_builder.param_tensor("A", [1024, 1024], DType::F32);
    let b = func_builder.param_tensor("B", [1024, 1024], DType::F32);
    let c = func_builder.param_output("C", [1024, 1024], DType::F32);

    let body = tirx::grid([("i0", 64), ("j0", 64), ("k0", 64)], |[i0, j0, k0]| {
        let mut block1 = tirx::BlockBuilder::new();
        let vi0 = block1.spatial_axis("vi0", 64, i0);
        let vj0 = block1.spatial_axis("vj0", 64, j0);
        let vk0 = block1.reduce_axis("vk0", 64, k0);

        let init = tirx::grid([("i1", 16), ("j1", 16)], |[i1, j1]| {
            let mut block2 = tirx::BlockBuilder::new();
            let vi1 = block2.spatial_axis("vi1", 16, i1);
            let vj1 = block2.spatial_axis("vj1", 16, j1);
            
            block2.body(c.store([&vi0*16 + vi1, &vj0*16 + vj1], 0.0));
            block2.build("tmm_init").unwrap()
        });
        block1.init(init);

        let body = tirx::grid([("i1", 16), ("j1", 16), ("k1", 16)], |[i1, j1, k1]| {
            let mut block2 = tirx::BlockBuilder::new();
            let vi1 = block2.spatial_axis("vi1", 16, i1);
            let vj1 = block2.spatial_axis("vj1", 16, j1);
            let vk1 = block2.reduce_axis("vk1", 16, k1);

            let va = a.load([&vi0*16+&vi1, &vk0*16+&vk1]);
            let vb = b.load([&vk0*16+&vk1, &vj0*16+&vj1]);
            let vc = c.load([&vi0*16+&vi1, &vj0*16+&vj1]);

            block2.body(c.store([&vi0*16+&vi1, &vj0*16+&vj1], va * vb + vc));
            block2.build("tmm").unwrap()
        });
        block1.body(body);

        block1.build("tmm-16x16").unwrap()

    });

    Ok(func_builder.build(body))
}

#[allow(unused)]
fn gemm() -> anyhow::Result<tirx::Function> {
    let mut func_builder = tirx::FunctionBuilder::new("main");
    let a = func_builder.param_tensor("A", [1024, 1024], DType::F32);
    let b = func_builder.param_tensor("B", [1024, 1024], DType::F32);
    let c = func_builder.param_output("C", [1024, 1024], DType::F32);

    let body = tirx::grid([("i", 1024), ("j", 1024), ("k", 1024)], |[i, j, k]| {
        let mut block = tirx::BlockBuilder::new();
        let vi = block.spatial_axis("vi", 1024, i);
        let vj = block.spatial_axis("vj", 1024, j);
        let vk = block.reduce_axis("vk", 1024, k);

        block.init(c.store([&vi, &vj], 0.0f32));

        let va = a.load([&vi, &vk]);
        let vb = b.load([&vk, &vj]);
        let vc = c.load([&vi, &vj]);
    
        block.body(c.store([&vi, &vj], va * vb + vc));

        block.build("C").expect("failed to build the GEMM block")
    });

    Ok(func_builder.build(body))
}
