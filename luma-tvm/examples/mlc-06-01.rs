use luma_tvm::ir::{DType, tirx};

fn main() {
    if let Err(err) = schedule() {
        eprintln!("{}", err);
    }
}

fn schedule() -> anyhow::Result<()> {
    println!("schedule1:\n{}\n\n", schedule1()?);
    println!("schedule2:\n{}\n\n", schedule2()?);
    Ok(())
}

fn schedule1() -> anyhow::Result<tirx::Function> {
    let func = gemm();
    let mut sch = tirx::Schedule::new(func)?;
    let block_c = sch.get_block("C")?;
    let loops = sch.get_loops(&block_c)?;
    let (i, j, k) = (&loops[0], &loops[1], &loops[2]);
    let [i0, i1] = sch.split(i, ((), 16))?;
    let [j0, j1] = sch.split(j, ((), 16))?;

    sch.reorder(&block_c, &[i0.clone(), j0.clone(), i1.clone(), j1.clone(), k.clone()])?;
    sch.bind(&i0, tirx::ForBind::BlockIdxY)?;
    sch.bind(&j0, tirx::ForBind::BlockIdxX)?;
    sch.bind(&i1, tirx::ForBind::ThreadIdxY)?;
    sch.bind(&j1, tirx::ForBind::ThreadIdxX)?;

    let func = sch.function()?;
    Ok(func)
}

fn schedule2() -> anyhow::Result<tirx::Function> {
    let func = gemm();
    let mut sch = tirx::Schedule::new(func)?;
    let block_c = sch.get_block("C")?;
    let loops = sch.get_loops(&block_c)?;
    let (i, j, k) = (&loops[0], &loops[1], &loops[2]);
    let [i0, i1] = sch.split(i, ((), 16))?;
    let [j0, j1] = sch.split(j, ((), 16))?;
    let [k0, k1] = sch.split(k, ((), 16))?;
    sch.reorder(&block_c, &[i0.clone(), j0.clone(), i1.clone(), j1.clone(), k0.clone(), k1.clone()])?;

    sch.bind(&i0, tirx::ForBind::BlockIdxY)?;
    sch.bind(&j0, tirx::ForBind::BlockIdxX)?;
    sch.bind(&i1, tirx::ForBind::ThreadIdxY)?;
    sch.bind(&j1, tirx::ForBind::ThreadIdxX)?;

    let a_shared = sch.cache_read(&block_c, 0, tirx::BufferKind::Shared)?;
    let b_shared = sch.cache_read(&block_c, 1, tirx::BufferKind::Shared)?;
    sch.compute_at(&a_shared, &k0)?;
    sch.compute_at(&b_shared, &k0)?;

    let loops = sch.get_loops(&a_shared)?;
    sch.bind(&loops[loops.len() - 2], tirx::ForBind::ThreadIdxY)?;
    sch.bind(&loops[loops.len() - 1], tirx::ForBind::ThreadIdxX)?;
    let loops = sch.get_loops(&b_shared)?;
    sch.bind(&loops[loops.len() - 2], tirx::ForBind::ThreadIdxY)?;
    sch.bind(&loops[loops.len() - 1], tirx::ForBind::ThreadIdxX)?;

    let func = sch.function()?;
    Ok(func)
}

fn gemm() -> tirx::Function {
    let mut func_builder = tirx::FunctionBuilder::new("main");
    let a = func_builder.param_tensor("A", [1024, 1024], DType::F32);
    let b = func_builder.param_tensor("B", [1024, 1024], DType::F32);
    let c = func_builder.param_output("C", [1024, 1024], DType::F32);

    let body = tirx::grid([("i", 1024), ("j", 1024), ("k", 1024)], |[i, j, k]| {
        let mut block = tirx::BlockBuilder::new("C");
        let vi = block.axis_spatial("vi", 1024, i);
        let vj = block.axis_spatial("vj", 1024, j);
        let vk = block.axis_reduce("vk", 1024, k);

        block.init(c.store([&vi, &vj], 0.0f32)).body(c.store([&vi, &vj], a.load([&vi, &vk]) * b.load([&vk, &vj])));

        block.build().expect("failed to build the GEMM block")
    });

    func_builder.build(body)
}
