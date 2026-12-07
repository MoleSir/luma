use luma_tvm::{Module, ir::{DataType, TensorType, relax, tir}};

fn main() {
    if let Err(err) = compile_and_run() {
        eprintln!("{}", err);
    }
}

fn compile_and_run() -> anyhow::Result<()> {
    let function = relax_main(128, 128, 128)?;
    println!("{:?}", function);
    Ok(())
}

fn relax_main(m: usize, n: usize, k: usize) -> anyhow::Result<relax::Function> {
    let mut module = Module::new();

    let mut builder = relax::FuncBuilder::new("", relax::ValueType::Tensor(TensorType::new([1, k], DataType::Float32)));

    let x = builder.param_tensor("x", [1, m], DataType::Float32);

    let w0 = builder.param_tensor("W0", [n, m], DataType::Float32);
    let b0 = builder.param_tensor("b0", [n,], DataType::Float32);

    let w1 = builder.param_tensor("W1", [k, n], DataType::Float32);
    let b1 = builder.param_tensor("b1", [k,], DataType::Float32);

    let linear0 = module.add_tir("linear0", tir_linear(m, n)?)?;
    let relu0 = module.add_tir("relu0", tir_relu(n)?)?;
    let linear1 = module.add_tir("linear1", tir_linear(n, k)?)?;

    let lv0 = builder.call_tir("lv0", linear0, [x.clone(), w0.clone(), b0.clone()], vec![TensorType::new([1, n], DataType::Float32)])?;
    let lv1 = builder.call_tir("lv1", relu0, [lv0], vec![TensorType::new([1, n], DataType::Float32)])?;
    let out = builder.call_tir("out", linear1, [lv1.clone(), w1.clone(), b1.clone()], vec![TensorType::new([1, k], DataType::Float32)])?;
    builder.ret(out);

    let function = builder.build()?;

    Ok(function)
}

fn tir_relu(n: usize) -> anyhow::Result<tir::Function> {
    let mut builder = tir::FunctionBuilder::new("matmul");

    // tir 函数参数
    let buf_x = builder.param("X", [n, n], DataType::Float32);
    let buf_y = builder.output_param("Y", [n, n], DataType::Float32);

    let body = tir::grid([("i", 128), ("j", 128)], |[i, j]| {
        let mut block = tir::BlockBuilder::new();
        let vi = block.spatial_axis("vi", 128, i);
        let vj = block.spatial_axis("vj", 128, j);

        let v = tir::max(0.0, buf_x.load([&vi, &vj]));
        let body = buf_y.store([&vi, &vj], v);
        block.body(body);

        block.build("Y").unwrap()
    });

    let function = builder.finish(body);
    Ok(function)
}

fn tir_linear(m: usize, n: usize) -> anyhow::Result<tir::Function> {
    let mut builder = tir::FunctionBuilder::new("matmul");

    // tir 函数参数
    let buf_x = builder.param("X", [1, m], DataType::Float32);
    let buf_w = builder.param("W", [n, m], DataType::Float32);
    let buf_b = builder.param("b", [n,], DataType::Float32);
    let buf_y = builder.output_param("Y", [1, n], DataType::Float32);

    // 临时 buffer
    let buf_t = builder.alloc_buffer("Y", [1, n], DataType::Float32);

    // mm body 部分
    let mm_body = tir::grid([("i", 1), ("j", n), ("k", m)], |[i, j, k]| {
        let mut block: tir::BlockBuilder = tir::BlockBuilder::new();
        let vi = block.spatial_axis("vi", 128, i);
        let vj = block.spatial_axis("vj", 128, j);
        let vk = block.reduce_axis("vk", 128, k);

        let init = buf_t.store([&vi, &vj], 0.0);
        block.init(init);

        let v = buf_x.load([&vi, &vk]) * buf_w.load([&vj, &vk]) + buf_t.load([&vi, &vj]);
        let body = buf_t.store([&vi, &vj], v);
        block.body(body);

        block.build("T").unwrap()
    });

    // add body 部分
    let add_body = tir::grid([("i", 1), ("j", n)], |[i, j]| {
        let mut block = tir::BlockBuilder::new();
        let vi = block.spatial_axis("vi", 128, i);
        let vj = block.spatial_axis("vj", 128, j);

        let v = buf_t.load([&vi, &vj]) + buf_b.load([&vj]);
        let body = buf_y.store([&vi, &vj], v);
        block.body(body);

        block.build("Y").unwrap()
    });

    let function = builder.finish(tir::Stmt::Seq(vec![mm_body, add_body]));
    Ok(function)
}
