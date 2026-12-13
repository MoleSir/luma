//! M1 MLIR backend demo: `(x + k) * k`, then a transpose view.
//!
//! Run with:
//!
//! ```sh
//! MLIR_BIN_DIR=/path/to/llvm-build/bin \
//! LUMA_MLIR_DUMP=/tmp/luma-mlir \
//! cargo run -p luma-compile --example mlir_m1
//! ```
//!
//! The generated `kernel.mlir`, `kernel.ll`, `kernel.o`, and `wrapper.c` stay
//! under `LUMA_MLIR_DUMP/run-*` for inspection.

use luma_compile::backend::GraphBackend;
use luma_compile::backend::mlir::{MlirConfig, MlirGraphBackend};
use luma_compile::{Graph, NodeOp, Scalar};
use luma_cpu::Cpu;
use luma_tensor::{BinaryOp, DType, Shape, Tensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Cpu::default();
    let mut graph = Graph::default();

    let x = graph.add_value(DType::F32, Shape::from((2, 3)));
    graph.mark_input(x);

    let k_data = Tensor::<Cpu>::from_vec_f32(vec![2.0; 6], (2, 3), &device)?.to_bytes()?;
    let k = graph.add_constant(DType::F32, Shape::from((2, 3)), k_data);

    let scaled = graph.add_node(NodeOp::BinaryScalarRhs(Scalar::F64(1.0), BinaryOp::Add), vec![x], DType::F32, Shape::from((2, 3)));
    let add = graph.add_node(NodeOp::Binary(BinaryOp::Add), vec![scaled, k], DType::F32, Shape::from((2, 3)));
    let mul = graph.add_node(NodeOp::Binary(BinaryOp::Mul), vec![add, k], DType::F32, Shape::from((2, 3)));
    let t = graph.add_node(NodeOp::Transpose(0, 1), vec![mul], DType::F32, Shape::from((3, 2)));
    graph.mark_output(t);

    let config = MlirConfig::from_env();
    let mut backend = MlirGraphBackend::compile_with(&graph, &device, &config)?;
    println!("MLIR workdir: {}", backend.workdir().display());

    let input: luma_tensor::DynTensor<Cpu> = Tensor::<Cpu>::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3), &device)?.into();
    let outputs = backend.run(&[input], &device)?;
    println!("input:\n  [[1, 2, 3], [4, 5, 6]]");
    println!("output (transposed (x + 1 + 2) * 2):\n{}", outputs[0]);
    Ok(())
}
