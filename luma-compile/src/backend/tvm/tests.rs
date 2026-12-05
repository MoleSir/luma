use super::*;
use crate::{NodeOp, backend::GraphBackend};
use luma_cpu::{Cpu, CpuFloatStorage};
use luma_nn::{Module, ModuleForward, Parameter};
use luma_tensor::{BinaryOp, Device, Float, FloatDType, Tensor};
use luma_tvm::runtime::compile::c::CKernelBackend;

fn cc_available() -> bool {
    let cc = std::env::var_os("LUMA_TVM_CC").unwrap_or_else(|| "cc".into());
    std::process::Command::new(cc).arg("--version").output().map(|output| output.status.success()).unwrap_or(false)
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

    let mut executor = TvmGraphBackend::<CKernelBackend>::compile(&graph, &cpu).unwrap();
    let a = DynTensor::Float(Tensor::<Cpu, Float>::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0], Shape::new(vec![4]), &cpu).unwrap());
    let b = DynTensor::Float(Tensor::<Cpu, Float>::from_vec_f32(vec![10.0, 20.0, 30.0, 40.0], Shape::new(vec![4]), &cpu).unwrap());

    let outputs = executor.run(&[a, b]).unwrap();
    let values = match &*outputs[0].as_float().unwrap().storage_read().unwrap() {
        CpuFloatStorage::F32(values, _) => values.clone(),
        _ => panic!("unexpected storage"),
    };
    assert_eq!(values, vec![11.0, 22.0, 33.0, 44.0]);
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
fn binary_nn() {
    let cpu = Cpu::default();
    let net = SimpleNN::new(&cpu).expect("new simple nn");
    let x = Tensor::randn(0.0, 1.0, (5, 4), (&cpu, FloatDType::F32)).expect("new x");
    let y1 = net.forward(&x).expect("net forward");

    let graph = crate::trace(&net, &x).expect("trace model");
    let mut exe = TvmGraphBackend::<CKernelBackend>::compile(&graph.lock().expect("read graph"), &cpu).expect("compile graph");
    let dyn_x = DynTensor::Float(x);
    let y2 = exe.run(&[dyn_x]).expect("run").first().expect("get 0").as_float().expect("as float").clone();

    println!("{}", y1);
    println!("{}", y2);
}
