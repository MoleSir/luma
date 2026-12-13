use super::*;
use crate::{NodeOp, Scalar, backend::GraphBackend};
use luma_cpu::{Cpu, CpuBoolStorage, CpuFloatStorage, CpuIntStorage};
use luma_nn::{Linear, Module, ModuleForward, NnResult, Parameter};
use luma_tensor::{BinaryOp, CmpOp, DType, Device, Float, FloatDType, FloatUnaryOp, ReduceOp, Shape, Tensor};
use luma_tvm::runtime::c::CCompiledKernel;

fn cc_available() -> bool {
    let cc = std::env::var_os("LUMA_TVM_CC").unwrap_or_else(|| "cc".into());
    std::process::Command::new(cc).arg("--version").output().map(|output| output.status.success()).unwrap_or(false)
}

fn assert_close(expected: &[f64], got: &[f64]) {
    assert_eq!(expected.len(), got.len(), "output length mismatch");
    for (i, (e, g)) in expected.iter().zip(got).enumerate() {
        assert!((e - g).abs() < 1e-5, "mismatch at {i}: expected {e}, got {g}");
    }
}

fn native_float_unary(x: &Tensor<Cpu, Float>, op: FloatUnaryOp) -> Vec<f64> {
    let y = match op {
        FloatUnaryOp::Exp => x.exp(),
        FloatUnaryOp::Ln => x.ln(),
        FloatUnaryOp::Sin => x.sin(),
        FloatUnaryOp::Cos => x.cos(),
        FloatUnaryOp::Tanh => x.tanh(),
        FloatUnaryOp::Sqr => x.sqr(),
        FloatUnaryOp::Sqrt => x.sqrt(),
        FloatUnaryOp::Recip => x.recip(),
        FloatUnaryOp::Gelu => x.gelu(),
        FloatUnaryOp::GeluErf => x.gelu_erf(),
        FloatUnaryOp::Erf => x.erf(),
        FloatUnaryOp::Relu => x.relu(),
        FloatUnaryOp::LeakyRelu(slope) => x.leaky_relu(slope),
        FloatUnaryOp::Silu => x.silu(),
        FloatUnaryOp::Sigmoid => x.sigmoid(),
        FloatUnaryOp::Floor => x.floor(),
        FloatUnaryOp::Ceil => x.ceil(),
        FloatUnaryOp::Round => x.round(),
    };
    y.unwrap().to_vec().unwrap()
}

#[test]
fn binary_add_graph_runs() {
    if !cc_available() {
        eprintln!("skipping: no C compiler available");
        return;
    }

    let cpu = Cpu::default();
    let mut graph = Graph::default();
    let a = graph.add_value(DType::F32, Shape::new(vec![4]));
    let b = graph.add_value(DType::F32, Shape::new(vec![4]));
    graph.mark_input(a);
    graph.mark_input(b);

    let out = graph.add_node(NodeOp::Binary(BinaryOp::Add), vec![a, b], DType::F32, Shape::new(vec![4]));
    graph.mark_output(out);

    let mut executor = TvmGraphBackend::<CCompiledKernel>::compile(&graph, &cpu).unwrap();
    let a = DynTensor::Float(Tensor::<Cpu, Float>::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0], Shape::new(vec![4]), &cpu).unwrap());
    let b = DynTensor::Float(Tensor::<Cpu, Float>::from_vec_f32(vec![10.0, 20.0, 30.0, 40.0], Shape::new(vec![4]), &cpu).unwrap());

    let outputs = executor.run(&[a, b], &cpu).unwrap();
    let values = match &*outputs[0].as_float().unwrap().storage_read().unwrap() {
        CpuFloatStorage::F32(values, _) => values.clone(),
        _ => panic!("unexpected storage"),
    };
    assert_eq!(values, vec![11.0, 22.0, 33.0, 44.0]);
}

#[test]
fn scalar_cmp_cast_logical_graph_runs() {
    if !cc_available() {
        eprintln!("skipping: no C compiler available");
        return;
    }

    let cpu = Cpu::default();
    let mut graph = Graph::default();
    let a = graph.add_value(DType::F32, Shape::new(vec![4]));
    graph.mark_input(a);

    let shifted = graph.add_node(NodeOp::BinaryScalarRhs(Scalar::F64(2.0), BinaryOp::Add), vec![a], DType::F32, Shape::new(vec![4]));
    let gt = graph.add_node(NodeOp::CmpScalar(Scalar::F64(0.0), CmpOp::Gt), vec![shifted], DType::Bool, Shape::new(vec![4]));
    let lt = graph.add_node(NodeOp::CmpScalar(Scalar::F64(10.0), CmpOp::Lt), vec![shifted], DType::Bool, Shape::new(vec![4]));
    let and = graph.add_node(NodeOp::And, vec![gt, lt], DType::Bool, Shape::new(vec![4]));
    let or = graph.add_node(NodeOp::Or, vec![gt, lt], DType::Bool, Shape::new(vec![4]));
    let xor = graph.add_node(NodeOp::Xor, vec![gt, lt], DType::Bool, Shape::new(vec![4]));
    let not = graph.add_node(NodeOp::Not, vec![gt], DType::Bool, Shape::new(vec![4]));
    let cast = graph.add_node(NodeOp::Cast(DType::I32), vec![shifted], DType::I32, Shape::new(vec![4]));
    for out in [and, or, xor, not, cast] {
        graph.mark_output(out);
    }

    let mut executor = TvmGraphBackend::<CCompiledKernel>::compile(&graph, &cpu).unwrap();
    let input = DynTensor::Float(Tensor::<Cpu, Float>::from_vec_f32(vec![-1.0, 0.0, 5.0, 10.0], Shape::new(vec![4]), &cpu).unwrap());
    let outputs = executor.run(&[input], &cpu).unwrap();
    assert_eq!(outputs.len(), 5);

    let and_values = match &*outputs[0].as_bool().unwrap().storage_read().unwrap() {
        CpuBoolStorage(values, _) => values.clone(),
    };
    let or_values = match &*outputs[1].as_bool().unwrap().storage_read().unwrap() {
        CpuBoolStorage(values, _) => values.clone(),
    };
    let xor_values = match &*outputs[2].as_bool().unwrap().storage_read().unwrap() {
        CpuBoolStorage(values, _) => values.clone(),
    };
    let not_values = match &*outputs[3].as_bool().unwrap().storage_read().unwrap() {
        CpuBoolStorage(values, _) => values.clone(),
    };
    let cast_values = match &*outputs[4].as_int().unwrap().storage_read().unwrap() {
        CpuIntStorage::I32(values, _) => values.clone(),
        _ => panic!("unexpected int storage"),
    };

    assert_eq!(and_values, vec![true, true, true, false]);
    assert_eq!(or_values, vec![true, true, true, true]);
    assert_eq!(xor_values, vec![false, false, false, true]);
    assert_eq!(not_values, vec![false, false, false, false]);
    assert_eq!(cast_values, vec![1, 2, 7, 12]);
}

#[test]
fn matmul_graph_runs() {
    if !cc_available() {
        eprintln!("skipping: no C compiler available");
        return;
    }

    let cpu = Cpu::default();
    let mut graph = Graph::default();
    let a = graph.add_value(DType::F32, Shape::new(vec![2, 3]));
    let b = graph.add_value(DType::F32, Shape::new(vec![3, 2]));
    graph.mark_input(a);
    graph.mark_input(b);
    let out = graph.add_node(NodeOp::Matmul, vec![a, b], DType::F32, Shape::new(vec![2, 2]));
    graph.mark_output(out);

    let mut executor = TvmGraphBackend::<CCompiledKernel>::compile(&graph, &cpu).unwrap();
    let a = DynTensor::Float(Tensor::<Cpu, Float>::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], Shape::new(vec![2, 3]), &cpu).unwrap());
    let b = DynTensor::Float(Tensor::<Cpu, Float>::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], Shape::new(vec![3, 2]), &cpu).unwrap());
    let outputs = executor.run(&[a, b], &cpu).unwrap();

    let values = match &*outputs[0].as_float().unwrap().storage_read().unwrap() {
        CpuFloatStorage::F32(values, _) => values.clone(),
        _ => panic!("unexpected float storage"),
    };
    assert_eq!(values, vec![22.0, 28.0, 49.0, 64.0]);
}

#[test]
fn batched_matmul_graph_runs() {
    if !cc_available() {
        eprintln!("skipping: no C compiler available");
        return;
    }

    let cpu = Cpu::default();
    let mut graph = Graph::default();
    let a = graph.add_value(DType::F32, Shape::new(vec![2, 2, 3]));
    let b = graph.add_value(DType::F32, Shape::new(vec![2, 3, 2]));
    graph.mark_input(a);
    graph.mark_input(b);
    let out = graph.add_node(NodeOp::Matmul, vec![a, b], DType::F32, Shape::new(vec![2, 2, 2]));
    graph.mark_output(out);

    let mut executor = TvmGraphBackend::<CCompiledKernel>::compile(&graph, &cpu).unwrap();
    let a_values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b_values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let a = DynTensor::Float(Tensor::<Cpu, Float>::from_vec_f32(a_values, Shape::new(vec![2, 2, 3]), &cpu).unwrap());
    let b = DynTensor::Float(Tensor::<Cpu, Float>::from_vec_f32(b_values, Shape::new(vec![2, 3, 2]), &cpu).unwrap());
    let outputs = executor.run(&[a, b], &cpu).unwrap();

    let values = match &*outputs[0].as_float().unwrap().storage_read().unwrap() {
        CpuFloatStorage::F32(values, _) => values.clone(),
        _ => panic!("unexpected float storage"),
    };
    assert_eq!(values, vec![22.0, 28.0, 49.0, 64.0, 22.0, 28.0, 49.0, 64.0]);
}

#[test]
fn reduce_graph_runs() {
    if !cc_available() {
        eprintln!("skipping: no C compiler available");
        return;
    }

    let cpu = Cpu::default();
    let mut graph = Graph::default();
    let a = graph.add_value(DType::F32, Shape::new(vec![2, 3]));
    graph.mark_input(a);
    let out = graph.add_node(NodeOp::Reduce(ReduceOp::Sum, vec![1]), vec![a], DType::F32, Shape::new(vec![2]));
    graph.mark_output(out);

    let mut executor = TvmGraphBackend::<CCompiledKernel>::compile(&graph, &cpu).unwrap();
    let a = DynTensor::Float(Tensor::<Cpu, Float>::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], Shape::new(vec![2, 3]), &cpu).unwrap());
    let outputs = executor.run(&[a], &cpu).unwrap();

    let values = match &*outputs[0].as_float().unwrap().storage_read().unwrap() {
        CpuFloatStorage::F32(values, _) => values.clone(),
        _ => panic!("unexpected float storage"),
    };
    assert_eq!(values, vec![6.0, 15.0]);
}

#[test]
fn linear_like_graph_runs() {
    if !cc_available() {
        eprintln!("skipping: no C compiler available");
        return;
    }

    let cpu = Cpu::default();
    let mut graph = Graph::default();
    let x = graph.add_value(DType::F32, Shape::new(vec![6]));
    let w = graph.add_value(DType::F32, Shape::new(vec![4, 3]));
    let bias = graph.add_value(DType::F32, Shape::new(vec![4]));
    graph.mark_input(x);
    graph.mark_input(w);
    graph.mark_input(bias);

    let x = graph.add_node(NodeOp::Reshape, vec![x], DType::F32, Shape::new(vec![2, 3]));
    let wt = graph.add_node(NodeOp::Transpose(1, 0), vec![w], DType::F32, Shape::new(vec![3, 4]));
    let y = graph.add_node(NodeOp::Matmul, vec![x, wt], DType::F32, Shape::new(vec![2, 4]));
    let b = graph.add_node(NodeOp::Broadcast, vec![bias], DType::F32, Shape::new(vec![2, 4]));
    let out = graph.add_node(NodeOp::Binary(BinaryOp::Add), vec![y, b], DType::F32, Shape::new(vec![2, 4]));
    graph.mark_output(out);

    let mut executor = TvmGraphBackend::<CCompiledKernel>::compile(&graph, &cpu).unwrap();
    let x = DynTensor::Float(Tensor::<Cpu, Float>::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], Shape::new(vec![6]), &cpu).unwrap());
    let w = DynTensor::Float(
        Tensor::<Cpu, Float>::from_vec_f32(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], Shape::new(vec![4, 3]), &cpu)
            .unwrap(),
    );
    let bias = DynTensor::Float(Tensor::<Cpu, Float>::from_vec_f32(vec![10.0, 20.0, 30.0, 40.0], Shape::new(vec![4]), &cpu).unwrap());
    let outputs = executor.run(&[x, w, bias], &cpu).unwrap();

    let values = match &*outputs[0].as_float().unwrap().storage_read().unwrap() {
        CpuFloatStorage::F32(values, _) => values.clone(),
        _ => panic!("unexpected float storage"),
    };
    assert_eq!(values, vec![11.0, 22.0, 33.0, 46.0, 14.0, 25.0, 36.0, 55.0]);
}

#[derive(Module)]
struct SimpleNN<Dev: Device> {
    add_param: luma_nn::Parameter<Dev>,
    mul_param: luma_nn::Parameter<Dev>,
}

impl<Dev: Device> SimpleNN<Dev> {
    fn new(dev: &Dev) -> luma_nn::NnResult<Self> {
        Ok(Self {
            add_param: Parameter::new(Tensor::randn(0.0, 1.0, (5, 4), (dev, FloatDType::F32))?),
            mul_param: Parameter::new(Tensor::randn(0.0, 1.0, (5, 4), (dev, FloatDType::F32))?),
        })
    }
}

impl<Dev: Device> ModuleForward<Dev> for SimpleNN<Dev> {
    type Input = Tensor<Dev>;
    type Output = Tensor<Dev>;
    fn forward(&self, input: &Self::Input) -> luma_nn::NnResult<Self::Output> {
        let y = input.add(self.add_param.tensor())?;
        let y = y.mul(self.mul_param.tensor())?;
        Ok(y)
    }
}

#[test]
fn simple_nn_matches_forward() {
    if !cc_available() {
        eprintln!("skipping: no C compiler available");
        return;
    }

    let cpu = Cpu::default();
    let net = SimpleNN::new(&cpu).expect("new simple nn");
    let x = Tensor::randn(0.0, 1.0, (5, 4), (&cpu, FloatDType::F32)).expect("new x");
    let expected = net.forward(&x).expect("net forward").to_vec().unwrap();

    let graph = crate::trace(&net, &x).expect("trace model");
    let mut exe = TvmGraphBackend::<CCompiledKernel>::compile(&graph.lock().expect("read graph"), &cpu).expect("compile graph");
    let outputs = exe.run(&[DynTensor::Float(x)], &cpu).expect("run");
    assert_eq!(outputs.len(), 1);
    assert_close(&expected, &outputs[0].as_float().expect("as float").to_vec().unwrap());
}

#[test]
fn linear_model_matches_forward() {
    if !cc_available() {
        eprintln!("skipping: no C compiler available");
        return;
    }

    let cpu = Cpu::default();
    let linear = Linear::<Cpu>::new(3, 4, true, &cpu).unwrap();
    let x = Tensor::<Cpu, Float>::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], Shape::new(vec![2, 3]), &cpu).unwrap();
    let expected = linear.forward(&x).unwrap().to_vec().unwrap();

    let graph = crate::trace(&linear, &x).unwrap();
    let mut exe = TvmGraphBackend::<CCompiledKernel>::compile(&graph.lock().unwrap(), &cpu).unwrap();
    let outputs = exe.run(&[DynTensor::Float(x)], &cpu).unwrap();

    assert_eq!(outputs.len(), 1);
    assert_close(&expected, &outputs[0].as_float().unwrap().to_vec().unwrap());
}

#[test]
fn batched_linear_model_matches_forward() {
    if !cc_available() {
        eprintln!("skipping: no C compiler available");
        return;
    }

    let cpu = Cpu::default();
    let linear = Linear::<Cpu>::new(3, 4, true, &cpu).unwrap();
    let x = Tensor::<Cpu, Float>::from_vec_f32(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        Shape::new(vec![2, 2, 3]),
        &cpu,
    )
    .unwrap();
    let expected = linear.forward(&x).unwrap().to_vec().unwrap();

    let graph = crate::trace(&linear, &x).unwrap();
    let mut exe = TvmGraphBackend::<CCompiledKernel>::compile(&graph.lock().unwrap(), &cpu).unwrap();
    let outputs = exe.run(&[DynTensor::Float(x)], &cpu).unwrap();

    assert_eq!(outputs.len(), 1);
    assert_close(&expected, &outputs[0].as_float().unwrap().to_vec().unwrap());
}

#[test]
fn float_unary_graphs_run() {
    if !cc_available() {
        eprintln!("skipping: no C compiler available");
        return;
    }

    let cpu = Cpu::default();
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
        FloatUnaryOp::LeakyRelu(0.01),
        FloatUnaryOp::Silu,
        FloatUnaryOp::Sigmoid,
        FloatUnaryOp::Floor,
        FloatUnaryOp::Ceil,
        FloatUnaryOp::Round,
    ];

    let mut graph = Graph::default();
    let x = graph.add_value(DType::F32, Shape::new(vec![6]));
    graph.mark_input(x);
    for op in ops {
        let out = graph.add_node(NodeOp::FloatUnary(op), vec![x], DType::F32, Shape::new(vec![6]));
        graph.mark_output(out);
    }

    let mut executor = TvmGraphBackend::<CCompiledKernel>::compile(&graph, &cpu).unwrap();
    let x_tensor = Tensor::<Cpu, Float>::from_vec_f32(vec![0.1, 0.25, 0.5, 1.0, 2.0, 4.0], Shape::new(vec![6]), &cpu).unwrap();
    let expected: Vec<Vec<f64>> = ops.iter().map(|&op| native_float_unary(&x_tensor, op)).collect();
    let outputs = executor.run(&[DynTensor::Float(x_tensor)], &cpu).unwrap();

    assert_eq!(outputs.len(), ops.len());
    for (i, output) in outputs.iter().enumerate() {
        assert_close(&expected[i], &output.as_float().unwrap().to_vec().unwrap());
    }
}

#[derive(Module)]
struct ReluMlp<D: Device> {
    l1: Linear<D>,
    l2: Linear<D>,
}

impl<D: Device> ModuleForward<D> for ReluMlp<D> {
    type Input = Tensor<D, Float>;
    type Output = Tensor<D, Float>;

    fn forward(&self, input: &Self::Input) -> NnResult<Self::Output> {
        let hidden = self.l1.forward(input)?.relu()?;
        self.l2.forward(&hidden)
    }
}

#[test]
fn relu_mlp_matches_forward() {
    if !cc_available() {
        eprintln!("skipping: no C compiler available");
        return;
    }

    let cpu = Cpu::default();
    let mlp = ReluMlp { l1: Linear::new(3, 5, true, &cpu).unwrap(), l2: Linear::new(5, 2, true, &cpu).unwrap() };
    let x = Tensor::<Cpu, Float>::from_vec_f32(vec![-1.0, 2.0, -3.0, 4.0, -5.0, 6.0], Shape::new(vec![2, 3]), &cpu).unwrap();
    let expected = mlp.forward(&x).unwrap().to_vec().unwrap();

    let graph = crate::trace(&mlp, &x).unwrap();
    let mut exe = TvmGraphBackend::<CCompiledKernel>::compile(&graph.lock().unwrap(), &cpu).unwrap();
    let outputs = exe.run(&[DynTensor::Float(x)], &cpu).unwrap();

    assert_eq!(outputs.len(), 1);
    assert_close(&expected, &outputs[0].as_float().unwrap().to_vec().unwrap());
}

#[derive(Module)]
struct TwoLayerMlp<D: Device> {
    l1: Linear<D>,
    l2: Linear<D>,
}

impl<D: Device> ModuleForward<D> for TwoLayerMlp<D> {
    type Input = Tensor<D, Float>;
    type Output = Tensor<D, Float>;

    fn forward(&self, input: &Self::Input) -> NnResult<Self::Output> {
        let hidden = self.l1.forward(input)?;
        self.l2.forward(&hidden)
    }
}

#[test]
fn two_layer_mlp_matches_forward() {
    if !cc_available() {
        eprintln!("skipping: no C compiler available");
        return;
    }

    let cpu = Cpu::default();
    let mlp = TwoLayerMlp { l1: Linear::new(3, 5, true, &cpu).unwrap(), l2: Linear::new(5, 2, false, &cpu).unwrap() };
    let x1 = Tensor::<Cpu, Float>::from_vec_f32(vec![1.0, -2.0, 3.0, 4.0, 5.0, -6.0], Shape::new(vec![2, 3]), &cpu).unwrap();
    let x2 = Tensor::<Cpu, Float>::from_vec_f32(vec![-1.0, 0.5, 2.0, 3.0, -4.0, 0.0], Shape::new(vec![2, 3]), &cpu).unwrap();

    let graph = crate::trace(&mlp, &x1).unwrap();
    let mut exe = TvmGraphBackend::<CCompiledKernel>::compile(&graph.lock().unwrap(), &cpu).unwrap();

    for x in [x1, x2] {
        let expected = mlp.forward(&x).unwrap().to_vec().unwrap();
        let outputs = exe.run(&[DynTensor::Float(x)], &cpu).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_close(&expected, &outputs[0].as_float().unwrap().to_vec().unwrap());
    }
}

#[derive(Module)]
struct LinearReduce<D: Device> {
    fc: Linear<D>,
}

impl<D: Device> ModuleForward<D> for LinearReduce<D> {
    type Input = Tensor<D, Float>;
    type Output = Tensor<D, Float>;

    fn forward(&self, input: &Self::Input) -> NnResult<Self::Output> {
        Ok(self.fc.forward(input)?.sum(1usize)?)
    }
}

#[test]
fn linear_reduce_model_matches_forward() {
    if !cc_available() {
        eprintln!("skipping: no C compiler available");
        return;
    }

    let cpu = Cpu::default();
    let model = LinearReduce { fc: Linear::new(3, 4, true, &cpu).unwrap() };
    let x = Tensor::<Cpu, Float>::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], Shape::new(vec![2, 3]), &cpu).unwrap();
    let expected = model.forward(&x).unwrap().to_vec().unwrap();

    let graph = crate::trace(&model, &x).unwrap();
    let mut exe = TvmGraphBackend::<CCompiledKernel>::compile(&graph.lock().unwrap(), &cpu).unwrap();
    let outputs = exe.run(&[DynTensor::Float(x)], &cpu).unwrap();

    assert_eq!(outputs.len(), 1);
    assert_close(&expected, &outputs[0].as_float().unwrap().to_vec().unwrap());
}
