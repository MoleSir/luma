use luma_tvm::ir::{DType, tir};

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

fn schedule1() -> anyhow::Result<tir::Function> {
    let func = gemm();
    let mut sch = tir::Schedule::new(func)?;
    let block_c = sch.get_block("C")?;
    let loops = sch.get_loops(&block_c)?;
    let (i, j, k) = (&loops[0], &loops[1], &loops[2]);
    let (i0, i1) = sch.split(i, 16)?;
    let (j0, j1) = sch.split(j, 16)?;

    sch.reorder(&block_c, &[i0.clone(), j0.clone(), i1.clone(), j1.clone(), k.clone()])?;
    sch.bind(&i0, tir::ForBind::BlockIdxY)?;
    sch.bind(&j0, tir::ForBind::BlockIdxX)?;
    sch.bind(&i1, tir::ForBind::ThreadIdxY)?;
    sch.bind(&j1, tir::ForBind::ThreadIdxX)?;

    let func = sch.function()?;
    Ok(func)
}

fn schedule2() -> anyhow::Result<tir::Function> {
    let func = gemm();
    let mut sch = tir::Schedule::new(func)?;
    let block_c = sch.get_block("C")?;
    let loops = sch.get_loops(&block_c)?;
    let (i, j, k) = (&loops[0], &loops[1], &loops[2]);
    let (i0, i1) = sch.split(i, 16)?;
    let (j0, j1) = sch.split(j, 16)?;
    let (k0, k1) = sch.split(k, 16)?;
    sch.reorder(&block_c, &[i0.clone(), j0.clone(), i1.clone(), j1.clone(), k0.clone(), k1.clone()])?;

    let a_shared = sch.cache_read(&block_c, 0, tir::BufferKind::Shared)?;
    let b_shared = sch.cache_read(&block_c, 1, tir::BufferKind::Shared)?;
    sch.compute_at(&a_shared, &k0)?;
    sch.compute_at(&b_shared, &k0)?;

    // NOTE: region inference is not implemented yet, so the copy loops still
    // cover the full buffer instead of the 64x64 tile.
    let loops = sch.get_loops(&a_shared)?;
    sch.bind(&loops[loops.len() - 2], tir::ForBind::ThreadIdxY)?;
    sch.bind(&loops[loops.len() - 1], tir::ForBind::ThreadIdxX)?;
    let loops = sch.get_loops(&b_shared)?;
    sch.bind(&loops[loops.len() - 2], tir::ForBind::ThreadIdxY)?;
    sch.bind(&loops[loops.len() - 1], tir::ForBind::ThreadIdxX)?;

    sch.bind(&i0, tir::ForBind::BlockIdxY)?;
    sch.bind(&j0, tir::ForBind::BlockIdxX)?;
    sch.bind(&i1, tir::ForBind::ThreadIdxY)?;
    sch.bind(&j1, tir::ForBind::ThreadIdxX)?;

    let func = sch.function()?;
    Ok(func)
}

fn gemm() -> tir::Function {
    let mut func_builder = tir::FunctionBuilder::new("main");
    let a = func_builder.param_tensor("A", [128, 128], DType::F32);
    let b = func_builder.param_tensor("B", [128, 128], DType::F32);
    let c = func_builder.param_output("C", [128, 128], DType::F32);

    let body = tir::grid([("i", 128), ("j", 128), ("k", 128)], |[i, j, k]| {
        let mut block = tir::BlockBuilder::new();
        let vi = block.spatial_axis("vi", 128, i);
        let vj = block.spatial_axis("vj", 128, j);
        let vk = block.reduce_axis("vk", 128, k);

        block.init(c.store([&vi, &vj], 0.0f32)).body(c.store([&vi, &vj], a.load([&vi, &vk]) * b.load([&vk, &vj])));

        block.build("C").expect("failed to build the GEMM block")
    });

    func_builder.build(body)
}
