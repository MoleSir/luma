use super::{MlirConfig, MlirGraphBackend};
use crate::backend::GraphBackend;
use crate::{Graph, NativeGraphBackend, NodeOp, Scalar};
use luma_cpu::Cpu;
use luma_tensor::{BinaryOp, CmpOp, DType, DynTensor, FloatUnaryOp, Shape, Tensor};
use std::process::Command;

fn config() -> Option<MlirConfig> {
    let cfg = MlirConfig::from_env();
    let out = Command::new(&cfg.mlir_opt).arg("--version").output().ok()?;
    if out.status.success() { Some(cfg) } else { None }
}

fn f32_input(device: &Cpu, data: &[f32], shape: impl Into<Shape>) -> DynTensor<Cpu> {
    Tensor::<Cpu>::from_vec_f32(data.to_vec(), shape, device).unwrap().into()
}

fn compare(got: &[DynTensor<Cpu>], expected: &[DynTensor<Cpu>]) {
    assert_eq!(got.len(), expected.len());
    for (i, (a, b)) in got.iter().zip(expected).enumerate() {
        assert_eq!(a.dtype(), b.dtype(), "output {i} dtype");
        assert_eq!(a.dims(), b.dims(), "output {i} shape");
        match (a, b) {
            (DynTensor::Float(a), DynTensor::Float(b)) => {
                let a = a.to_vec().unwrap();
                let b = b.to_vec().unwrap();
                assert_eq!(a.len(), b.len());
                for (j, (x, y)) in a.iter().zip(&b).enumerate() {
                    assert!((x - y).abs() <= 1e-5, "output {i}[{j}]: {x} vs {y}");
                }
            }
            (DynTensor::Int(a), DynTensor::Int(b)) => assert_eq!(a.to_vec().unwrap(), b.to_vec().unwrap(), "output {i}"),
            (DynTensor::Bool(a), DynTensor::Bool(b)) => assert_eq!(a.to_vec().unwrap(), b.to_vec().unwrap(), "output {i}"),
            _ => panic!("output {i}: kind mismatch"),
        }
    }
}

fn run_both(graph: &Graph, inputs: &[DynTensor<Cpu>], cfg: &MlirConfig) -> (Vec<DynTensor<Cpu>>, Vec<DynTensor<Cpu>>) {
    let device = Cpu::default();
    let mut mlir = MlirGraphBackend::compile_with(graph, &device, cfg).unwrap();
    let got = mlir.run(inputs, &device).unwrap();

    let mut native = NativeGraphBackend::compile(graph, &device).unwrap();
    let expected = native.run(inputs).unwrap();
    (got, expected)
}

/// Elementwise chain + transpose + narrow + cast + compare. Exercises direct
/// output buffers, view aliases, and f32/i32/bool outputs in one graph.
#[test]
fn mlir_elementwise_views_and_dtypes() {
    let Some(cfg) = config() else {
        eprintln!("skip: mlir tools not found (set MLIR_BIN_DIR)");
        return;
    };
    let device = Cpu::default();
    let mut g = Graph::default();

    let x = g.add_value(DType::F32, Shape::from((2, 3)));
    let y = g.add_value(DType::F32, Shape::from((2, 3)));
    g.mark_input(x);
    g.mark_input(y);

    let k_data = Tensor::<Cpu>::from_vec_f32(vec![2.0; 6], (2, 3), &device).unwrap().to_bytes().unwrap();
    let k = g.add_constant(DType::F32, Shape::from((2, 3)), k_data);

    let sum = g.add_node(NodeOp::Binary(BinaryOp::Add), vec![x, y], DType::F32, Shape::from((2, 3)));
    let prod = g.add_node(NodeOp::Binary(BinaryOp::Mul), vec![sum, k], DType::F32, Shape::from((2, 3)));
    let transposed = g.add_node(NodeOp::Transpose(0, 1), vec![prod], DType::F32, Shape::from((3, 2)));
    let narrowed = g.add_node(NodeOp::Narrow(0, 1, 1), vec![transposed], DType::F32, Shape::from((1, 2)));
    let cast = g.add_node(NodeOp::Cast(DType::I32), vec![narrowed], DType::I32, Shape::from((1, 2)));
    let cmp = g.add_node(NodeOp::CmpScalar(Scalar::F64(0.0), CmpOp::Gt), vec![narrowed], DType::Bool, Shape::from((1, 2)));

    for out in [prod, transposed, narrowed, cast, cmp] {
        g.mark_output(out);
    }

    let inputs = vec![
        f32_input(&device, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3)),
        f32_input(&device, &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], (2, 3)),
    ];
    let (got, expected) = run_both(&g, &inputs, &cfg);
    compare(&got, &expected);

    // The narrowed view is row 1 of the transposed product: [[44, 110]].
    let narrowed = got[2].as_float().unwrap().to_vec().unwrap();
    assert_eq!(narrowed, vec![44.0, 110.0]);
    assert_eq!(got[3].as_int().unwrap().to_vec().unwrap(), vec![44, 110]);
    assert_eq!(got[4].as_bool().unwrap().to_vec().unwrap(), vec![true, true]);
}

/// reshape/permute/slice/squeeze/unsqueeze all become memref views or
/// reinterpret casts.
#[test]
fn mlir_shape_views() {
    let Some(cfg) = config() else {
        eprintln!("skip: mlir tools not found (set MLIR_BIN_DIR)");
        return;
    };
    let device = Cpu::default();
    let mut g = Graph::default();

    let a = g.add_value(DType::F32, Shape::from((2, 3)));
    let b = g.add_value(DType::F32, Shape::from((1, 3)));
    let c = g.add_value(DType::F32, Shape::from((3,)));
    g.mark_input(a);
    g.mark_input(b);
    g.mark_input(c);

    let reshape = g.add_node(NodeOp::Reshape, vec![a], DType::F32, Shape::from((3, 2)));
    let permute = g.add_node(NodeOp::Permute(vec![1, 0]), vec![a], DType::F32, Shape::from((3, 2)));
    let slice = g.add_node(NodeOp::Slice(1, 0, 3, 2), vec![a], DType::F32, Shape::from((2, 2)));
    let squeeze = g.add_node(NodeOp::Squeeze(0), vec![b], DType::F32, Shape::from((3,)));
    let unsqueeze = g.add_node(NodeOp::Unsqueeze(0), vec![c], DType::F32, Shape::from((1, 3)));
    let reshaped_transpose = g.add_node(NodeOp::Reshape, vec![permute], DType::F32, Shape::from((2, 3)));

    for out in [reshape, permute, slice, squeeze, unsqueeze, reshaped_transpose] {
        g.mark_output(out);
    }

    let inputs = vec![
        f32_input(&device, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3)),
        f32_input(&device, &[7.0, 8.0, 9.0], (1, 3)),
        f32_input(&device, &[10.0, 11.0, 12.0], (3,)),
    ];
    let (got, expected) = run_both(&g, &inputs, &cfg);
    compare(&got, &expected);

    assert_eq!(got[0].as_float().unwrap().to_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(got[2].as_float().unwrap().to_vec().unwrap(), vec![1.0, 3.0, 4.0, 6.0]);
    assert_eq!(got[5].as_float().unwrap().to_vec().unwrap(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

/// Views on views: a narrowed view has a non-zero offset; transpose/squeeze/
/// unsqueeze must preserve it through `reinterpret_cast`.
#[test]
fn mlir_nested_views_with_offset() {
    let Some(cfg) = config() else {
        eprintln!("skip: mlir tools not found (set MLIR_BIN_DIR)");
        return;
    };
    let device = Cpu::default();
    let mut g = Graph::default();

    let a = g.add_value(DType::F32, Shape::from((2, 4)));
    g.mark_input(a);
    let narrow = g.add_node(NodeOp::Narrow(0, 1, 1), vec![a], DType::F32, Shape::from((1, 4)));
    let transposed = g.add_node(NodeOp::Transpose(0, 1), vec![narrow], DType::F32, Shape::from((4, 1)));
    let squeezed = g.add_node(NodeOp::Squeeze(1), vec![transposed], DType::F32, Shape::from((4,)));
    let unsqueezed = g.add_node(NodeOp::Unsqueeze(0), vec![squeezed], DType::F32, Shape::from((1, 4)));
    for out in [transposed, squeezed, unsqueezed] {
        g.mark_output(out);
    }

    let inputs = vec![f32_input(&device, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], (2, 4))];
    let (got, expected) = run_both(&g, &inputs, &cfg);
    compare(&got, &expected);
    assert_eq!(got[1].as_float().unwrap().to_vec().unwrap(), vec![5.0, 6.0, 7.0, 8.0]);
}

/// Scalar RHS, float unary, and integer unary.
#[test]
fn mlir_elementwise_math() {
    let Some(cfg) = config() else {
        eprintln!("skip: mlir tools not found (set MLIR_BIN_DIR)");
        return;
    };
    let device = Cpu::default();
    let mut g = Graph::default();

    let x = g.add_value(DType::F32, Shape::from((2, 2)));
    g.mark_input(x);
    let add = g.add_node(NodeOp::BinaryScalarRhs(Scalar::F64(2.0), BinaryOp::Add), vec![x], DType::F32, Shape::from((2, 2)));
    let relu = g.add_node(NodeOp::FloatUnary(FloatUnaryOp::Relu), vec![add], DType::F32, Shape::from((2, 2)));
    let sqrt = g.add_node(NodeOp::FloatUnary(FloatUnaryOp::Sqrt), vec![relu], DType::F32, Shape::from((2, 2)));
    let sigmoid = g.add_node(NodeOp::FloatUnary(FloatUnaryOp::Sigmoid), vec![sqrt], DType::F32, Shape::from((2, 2)));
    g.mark_output(sigmoid);

    let xi = g.add_value(DType::I32, Shape::from((4,)));
    g.mark_input(xi);
    let abs = g.add_node(NodeOp::UnaryI(luma_tensor::UnaryOp::Abs), vec![xi], DType::I32, Shape::from((4,)));
    let cast = g.add_node(NodeOp::Cast(DType::F32), vec![abs], DType::F32, Shape::from((4,)));
    g.mark_output(cast);

    let inputs = vec![
        f32_input(&device, &[-4.0, -1.0, 0.0, 3.0], (2, 2)),
        Tensor::<Cpu, luma_tensor::Int>::from_slice(&[-3, -1, 2, 5], (4,), luma_tensor::dtype::IntDType::I32).unwrap().into(),
    ];
    let (got, expected) = run_both(&g, &inputs, &cfg);
    compare(&got, &expected);
}

/// Binary, scalar-lhs/rhs, and all comparison predicates.
#[test]
fn mlir_binary_and_cmp_ops() {
    let Some(cfg) = config() else {
        eprintln!("skip: mlir tools not found (set MLIR_BIN_DIR)");
        return;
    };
    let device = Cpu::default();
    let mut g = Graph::default();
    let x = g.add_value(DType::F32, Shape::from((2, 2)));
    let y = g.add_value(DType::F32, Shape::from((2, 2)));
    g.mark_input(x);
    g.mark_input(y);

    for op in [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div, BinaryOp::Maximum, BinaryOp::Minimum] {
        let out = g.add_node(NodeOp::Binary(op), vec![x, y], DType::F32, Shape::from((2, 2)));
        g.mark_output(out);
    }
    for op in [CmpOp::Eq, CmpOp::Ne, CmpOp::Le, CmpOp::Ge, CmpOp::Lt, CmpOp::Gt] {
        let out = g.add_node(NodeOp::Cmp(op), vec![x, y], DType::Bool, Shape::from((2, 2)));
        g.mark_output(out);
    }
    let lhs = g.add_node(NodeOp::BinaryScalarLhs(Scalar::F64(2.0), BinaryOp::Sub), vec![x], DType::F32, Shape::from((2, 2)));
    let rhs = g.add_node(NodeOp::BinaryScalarRhs(Scalar::F64(2.0), BinaryOp::Div), vec![x], DType::F32, Shape::from((2, 2)));
    g.mark_output(lhs);
    g.mark_output(rhs);

    let inputs = vec![f32_input(&device, &[1.0, 2.0, 3.0, 4.0], (2, 2)), f32_input(&device, &[4.0, 2.0, 1.0, 3.0], (2, 2))];
    let (got, expected) = run_both(&g, &inputs, &cfg);
    compare(&got, &expected);
}

/// Neg/abs/sign/affine/pow/clamp for both float and int.
#[test]
fn mlir_unary_ops() {
    let Some(cfg) = config() else {
        eprintln!("skip: mlir tools not found (set MLIR_BIN_DIR)");
        return;
    };
    use luma_tensor::dtype::IntDType;
    use luma_tensor::{Int, UnaryOp};

    let device = Cpu::default();
    let mut g = Graph::default();
    let f = g.add_value(DType::F32, Shape::from((2, 2)));
    let i = g.add_value(DType::I32, Shape::from((2, 2)));
    g.mark_input(f);
    g.mark_input(i);

    for op in [
        UnaryOp::Neg,
        UnaryOp::Abs,
        UnaryOp::Sign,
        UnaryOp::Affine(2.0, 1.0),
        UnaryOp::Pow(2.0),
        UnaryOp::Clamp(Some(-1.0), Some(1.0)),
    ] {
        let out = g.add_node(NodeOp::Unary(op), vec![f], DType::F32, Shape::from((2, 2)));
        g.mark_output(out);
    }
    for op in [UnaryOp::Neg, UnaryOp::Abs, UnaryOp::Sign, UnaryOp::Affine(2, 1), UnaryOp::Pow(2), UnaryOp::Clamp(Some(-2), Some(1))] {
        let out = g.add_node(NodeOp::UnaryI(op), vec![i], DType::I32, Shape::from((2, 2)));
        g.mark_output(out);
    }

    let inputs = vec![
        f32_input(&device, &[-3.0, -0.5, 0.0, 2.0], (2, 2)),
        Tensor::<Cpu, Int>::from_slice(&[-3, -1, 0, 2], (2, 2), IntDType::I32).unwrap().into(),
    ];
    let (got, expected) = run_both(&g, &inputs, &cfg);
    compare(&got, &expected);
}

/// Signed and unsigned integer binary ops share `arith.addi/muli/divui/...`.
#[test]
fn mlir_int_binary_ops() {
    let Some(cfg) = config() else {
        eprintln!("skip: mlir tools not found (set MLIR_BIN_DIR)");
        return;
    };
    use luma_tensor::Int;
    use luma_tensor::dtype::IntDType;

    let mut g = Graph::default();
    let si = g.add_value(DType::I32, Shape::from((2, 2)));
    let sj = g.add_value(DType::I32, Shape::from((2, 2)));
    let ui = g.add_value(DType::U8, Shape::from((2, 2)));
    let uj = g.add_value(DType::U8, Shape::from((2, 2)));
    for id in [si, sj, ui, uj] {
        g.mark_input(id);
    }
    for op in [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div, BinaryOp::Maximum, BinaryOp::Minimum] {
        let a = g.add_node(NodeOp::Binary(op), vec![si, sj], DType::I32, Shape::from((2, 2)));
        let b = g.add_node(NodeOp::Binary(op), vec![ui, uj], DType::U8, Shape::from((2, 2)));
        g.mark_output(a);
        g.mark_output(b);
    }
    let cmp = g.add_node(NodeOp::Cmp(CmpOp::Lt), vec![ui, uj], DType::Bool, Shape::from((2, 2)));
    g.mark_output(cmp);

    let inputs = vec![
        Tensor::<Cpu, Int>::from_slice(&[6, -4, 8, 2], (2, 2), IntDType::I32).unwrap().into(),
        Tensor::<Cpu, Int>::from_slice(&[3, 2, -2, 4], (2, 2), IntDType::I32).unwrap().into(),
        Tensor::<Cpu, Int>::from_slice(&[6, 4, 8, 2], (2, 2), IntDType::U8).unwrap().into(),
        Tensor::<Cpu, Int>::from_slice(&[3, 2, 2, 1], (2, 2), IntDType::U8).unwrap().into(),
    ];
    let (got, expected) = run_both(&g, &inputs, &cfg);
    compare(&got, &expected);
}

/// Logical bool ops and the four representative cast families.
#[test]
fn mlir_logical_and_cast() {
    let Some(cfg) = config() else {
        eprintln!("skip: mlir tools not found (set MLIR_BIN_DIR)");
        return;
    };
    use luma_tensor::dtype::{BoolDType, IntDType};
    use luma_tensor::{Bool, Int};

    let device = Cpu::default();
    let mut g = Graph::default();
    let a = g.add_value(DType::Bool, Shape::from((2, 2)));
    let b = g.add_value(DType::Bool, Shape::from((2, 2)));
    let i = g.add_value(DType::I32, Shape::from((2, 2)));
    let f = g.add_value(DType::F32, Shape::from((2, 2)));
    for id in [a, b, i, f] {
        g.mark_input(id);
    }

    let and = g.add_node(NodeOp::And, vec![a, b], DType::Bool, Shape::from((2, 2)));
    let or = g.add_node(NodeOp::Or, vec![a, b], DType::Bool, Shape::from((2, 2)));
    let xor = g.add_node(NodeOp::Xor, vec![a, b], DType::Bool, Shape::from((2, 2)));
    let not = g.add_node(NodeOp::Not, vec![a], DType::Bool, Shape::from((2, 2)));
    let b2f = g.add_node(NodeOp::Cast(DType::F32), vec![a], DType::F32, Shape::from((2, 2)));
    let b2i = g.add_node(NodeOp::Cast(DType::I32), vec![a], DType::I32, Shape::from((2, 2)));
    let i2b = g.add_node(NodeOp::Cast(DType::Bool), vec![i], DType::Bool, Shape::from((2, 2)));
    let f2b = g.add_node(NodeOp::Cast(DType::Bool), vec![f], DType::Bool, Shape::from((2, 2)));
    for out in [and, or, xor, not, b2f, b2i, i2b, f2b] {
        g.mark_output(out);
    }

    let inputs = vec![
        Tensor::<Cpu, Bool>::from_slice(&[true, false, true, false], (2, 2), BoolDType::Bool).unwrap().into(),
        Tensor::<Cpu, Bool>::from_slice(&[true, true, false, false], (2, 2), BoolDType::Bool).unwrap().into(),
        Tensor::<Cpu, Int>::from_slice(&[0, 1, -2, 0], (2, 2), IntDType::I32).unwrap().into(),
        f32_input(&device, &[0.0, 0.5, -1.0, 0.0], (2, 2)),
    ];
    let (got, expected) = run_both(&g, &inputs, &cfg);
    compare(&got, &expected);
}

/// All M1 float-unary forms lower through `math`/`arith`.
#[test]
fn mlir_all_float_unary() {
    let Some(cfg) = config() else {
        eprintln!("skip: mlir tools not found (set MLIR_BIN_DIR)");
        return;
    };
    let device = Cpu::default();
    let mut g = Graph::default();
    let x = g.add_value(DType::F32, Shape::from((2, 2)));
    g.mark_input(x);

    let ops = [
        FloatUnaryOp::Exp,
        FloatUnaryOp::Ln,
        FloatUnaryOp::Sin,
        FloatUnaryOp::Cos,
        FloatUnaryOp::Tanh,
        FloatUnaryOp::Sqr,
        FloatUnaryOp::Sqrt,
        FloatUnaryOp::Recip,
        FloatUnaryOp::Gelu,
        FloatUnaryOp::GeluErf,
        FloatUnaryOp::Erf,
        FloatUnaryOp::Relu,
        FloatUnaryOp::LeakyRelu(0.1),
        FloatUnaryOp::Silu,
        FloatUnaryOp::Sigmoid,
        FloatUnaryOp::Floor,
        FloatUnaryOp::Ceil,
        FloatUnaryOp::Round,
    ];
    for op in ops {
        let out = g.add_node(NodeOp::FloatUnary(op), vec![x], DType::F32, Shape::from((2, 2)));
        g.mark_output(out);
    }

    let inputs = vec![f32_input(&device, &[0.5, 1.5, 2.5, 3.5], (2, 2))];
    let (got, expected) = run_both(&g, &inputs, &cfg);
    compare(&got, &expected);
}

/// The same public path a user takes: trace a small function, compile the
/// recorded graph with MLIR, and compare against the native backend.
#[test]
fn mlir_traced_graph() {
    let Some(cfg) = config() else {
        eprintln!("skip: mlir tools not found (set MLIR_BIN_DIR)");
        return;
    };
    use crate::{Trace, Traced};
    use luma_tensor::dtype::FloatDType;
    use luma_tensor::{Float, Tensor};

    let device = Cpu::default();
    let trace = Trace::new();
    let x = Tensor::<Trace, Float>::full((2, 3), 0.0, (&trace, FloatDType::F32)).unwrap();
    let y = x.exp().unwrap();
    let z = y.transpose(0usize, 1usize).unwrap();
    let graph = trace.graph();
    {
        let mut g = graph.lock().unwrap();
        g.mark_input(x.trace_id());
        g.mark_output(z.trace_id());
    }

    let mut mlir = {
        let g = graph.lock().unwrap();
        MlirGraphBackend::compile_with(&g, &device, &cfg).unwrap()
    };
    let input = f32_input(&device, &[-1.0, 0.0, 1.0, 2.0, 3.0, 4.0], (2, 3));
    let got = mlir.run(std::slice::from_ref(&input), &device).unwrap();

    let mut native = {
        let g = graph.lock().unwrap();
        NativeGraphBackend::compile(&g, &device).unwrap()
    };
    let expected = native.run(&[input]).unwrap();
    compare(&got, &expected);
}

/// F64 uses the same paths with `f64` constants and libm calls.
#[test]
fn mlir_f64_elementwise() {
    let Some(cfg) = config() else {
        eprintln!("skip: mlir tools not found (set MLIR_BIN_DIR)");
        return;
    };
    use luma_tensor::Float;
    use luma_tensor::dtype::FloatDType;

    let device = Cpu::default();
    let mut g = Graph::default();
    let x = g.add_value(DType::F64, Shape::from((2, 2)));
    let y = g.add_value(DType::F64, Shape::from((2, 2)));
    g.mark_input(x);
    g.mark_input(y);
    let add = g.add_node(NodeOp::Binary(BinaryOp::Add), vec![x, y], DType::F64, Shape::from((2, 2)));
    let exp = g.add_node(NodeOp::FloatUnary(FloatUnaryOp::Exp), vec![add], DType::F64, Shape::from((2, 2)));
    g.mark_output(exp);

    let x = Tensor::<Cpu, Float>::from_slice(&[0.0, 1.0, -1.0, 0.5], (2, 2), (device.clone(), FloatDType::F64)).unwrap();
    let y = Tensor::<Cpu, Float>::from_slice(&[0.0, 0.0, 0.5, -0.5], (2, 2), (device.clone(), FloatDType::F64)).unwrap();
    let (got, expected) = run_both(&g, &[x.into(), y.into()], &cfg);
    compare(&got, &expected);
}

/// Inputs/constants returned directly, including a duplicated output, are
/// copied into their own output buffers.
#[test]
fn mlir_output_alias_and_duplicate() {
    let Some(cfg) = config() else {
        eprintln!("skip: mlir tools not found (set MLIR_BIN_DIR)");
        return;
    };
    let device = Cpu::default();
    let mut g = Graph::default();
    let x = g.add_value(DType::F32, Shape::from((2, 2)));
    g.mark_input(x);
    let k_data = Tensor::<Cpu>::from_vec_f32(vec![5.0; 4], (2, 2), &device).unwrap().to_bytes().unwrap();
    let k = g.add_constant(DType::F32, Shape::from((2, 2)), k_data);
    g.mark_output(x);
    g.mark_output(k);
    g.mark_output(x);

    let inputs = vec![f32_input(&device, &[1.0, 2.0, 3.0, 4.0], (2, 2))];
    let (got, expected) = run_both(&g, &inputs, &cfg);
    compare(&got, &expected);
    assert_eq!(got[0].as_float().unwrap().to_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(got[1].as_float().unwrap().to_vec().unwrap(), vec![5.0, 5.0, 5.0, 5.0]);
    assert_eq!(got[2].as_float().unwrap().to_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
}

/// A value that is both consumed and returned without an intermediate copy.
#[test]
fn mlir_direct_output_reuse() {
    let Some(cfg) = config() else {
        eprintln!("skip: mlir tools not found (set MLIR_BIN_DIR)");
        return;
    };
    let device = Cpu::default();
    let mut g = Graph::default();

    let x = g.add_value(DType::F32, Shape::from((2, 2)));
    g.mark_input(x);
    let a = g.add_node(NodeOp::Binary(BinaryOp::Mul), vec![x, x], DType::F32, Shape::from((2, 2)));
    let b = g.add_node(NodeOp::BinaryScalarRhs(Scalar::F64(1.0), BinaryOp::Add), vec![a], DType::F32, Shape::from((2, 2)));
    g.mark_output(a);
    g.mark_output(b);

    let inputs = vec![f32_input(&device, &[1.0, 2.0, 3.0, 4.0], (2, 2))];
    let (got, expected) = run_both(&g, &inputs, &cfg);
    compare(&got, &expected);
    assert_eq!(got[0].as_float().unwrap().to_vec().unwrap(), vec![1.0, 4.0, 9.0, 16.0]);
}

#[test]
fn mlir_rejects_unknown_node_at_compile_time() {
    let Some(cfg) = config() else {
        eprintln!("skip: mlir tools not found (set MLIR_BIN_DIR)");
        return;
    };
    let device = Cpu::default();
    let mut g = Graph::default();
    let x = g.add_value(DType::F32, Shape::from((2, 2)));
    g.mark_input(x);
    let mm = g.add_node(NodeOp::Matmul, vec![x, x], DType::F32, Shape::from((2, 2)));
    g.mark_output(mm);
    let err = match MlirGraphBackend::compile_with(&g, &device, &cfg) {
        Ok(_) => panic!("matmul should be unsupported in M1"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("matmul"), "{err}");
}
