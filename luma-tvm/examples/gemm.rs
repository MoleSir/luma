use luma_tvm::tir::*;

fn main() {
    let mut func_builder = PrimFuncBuilder::new("main");
    let a = func_builder.param("A", [128, 128], DataType::Float32);
    let b = func_builder.param("B", [128, 128], DataType::Float32);
    let c = func_builder.param("C", [128, 128], DataType::Float32);

    let body = grid([("i", 128), ("j", 128), ("k", 128)], |[i, j, k]| {
        let mut block = BlockBuilder::new();
        let vi = block.spatial_axis("vi", 128, i);
        let vj = block.spatial_axis("vj", 128, j);
        let vk = block.reduce_axis("vk", 128, k);

        block
            .init(c.store([&vi, &vj], 0.0f32))
            .body(c.store([&vi, &vj], a.load([&vi, &vk]) * b.load([&vk, &vj])));

        block.build("C").expect("failed to build the GEMM block")
    });

    let func = func_builder.finish(body);
    println!("{func}");
}
