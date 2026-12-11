use luma_tvm::ir::{DType, tirx};

fn main() {
    let mut func_builder = tirx::FunctionBuilder::new("main");
    let a = func_builder.param_tensor("A", [128, 128], DType::F32);
    let b = func_builder.param_tensor("B", [128, 128], DType::F32);
    let c = func_builder.param_output("C", [128, 128], DType::F32);

    let body = tirx::grid([("i", 128), ("j", 128), ("k", 128)], |[i, j, k]| {
        let mut block = tirx::BlockBuilder::new("C");
        let vi = block.axis_spatial("vi", 128, i);
        let vj = block.axis_spatial("vj", 128, j);
        let vk = block.axis_reduce("vk", 128, k);

        block.init(c.store([&vi, &vj], 0.0f32)).body(c.store([&vi, &vj], a.load([&vi, &vk]) * b.load([&vk, &vj])));

        block.build().expect("failed to build the GEMM block")
    });

    let func = func_builder.build(body);
    println!("{func}");
}
