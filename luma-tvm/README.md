# luma-tvm

A tiny TVM-style tensor compiler for [luma](../README.md).

```
TE (placeholder / compute / reduce)
        │  lower
        ▼
tir::Function (ForStmt / BlockStmt / StoreStmt)
        │  Schedule: split / fuse / reorder / parallel / vectorize / unroll
        ▼
C source ──▶ cc ──▶ dlopen ──▶ compiled kernel
                                   │
                                   ▼
                        CompileBackend + DynTensor
```

- **TE**: describe each output element (`compute`, `compute_reduce`, `placeholder`, `reduce_axis`, `sum` / `max` / `min`, elementwise operators).
- **Lower**: turn a TE graph into one `tir::Function`. The output and placeholders are buffer parameters; every intermediate compute (and reduce temporary) becomes an `alloc_buffers` entry of the root block, so multi-stage graphs are materialized and emitted in topological order.
- **Schedule**: transform the TIR loop plan without changing the math (`split`, `fuse`, `reorder`, `parallel`, `vectorize`, `unroll`, `compute_at`).
- **Run**: generate C, compile it with the system `cc`, load it with `libloading`, and execute it through `CompileBackend` on luma tensors. The C backend uses `Cpu`, so inputs and outputs are `DynTensor<Cpu>` — no bespoke host-tensor type.

## Example

```rust
use luma_cpu::Cpu;
use luma_tensor::{DynTensor, Float, Shape, Tensor};
use luma_tvm::runtime::{CompileBackend, CpuBackend};
use luma_tvm::te;
use luma_tvm::tir::{DataType, Schedule};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n = 1024;
    let a = te::placeholder(vec![n], DataType::Float32, "A")?;
    let b = te::placeholder(vec![n], DataType::Float32, "B")?;
    let c = te::compute(vec![n], "C", |axes| a.at([&axes[0]]) + b.at([&axes[0]]))?;
    let func = te::lower(&c)?;

    let mut schedule = Schedule::new(func)?;
    let block = schedule.get_block("C")?;
    let i = schedule.get_loops(&block)?[0].clone();
    let (outer, inner) = schedule.split(i, 32)?;
    schedule.parallel(outer)?;
    schedule.vectorize(inner)?;
    let func = schedule.function()?;

    let cpu = Cpu::default();
    let backend = CpuBackend::compile(&func, &cpu)?;

    let lhs = Tensor::<Cpu, Float>::from_vec_f32(vec![1.0; n], Shape::new(vec![n]), &cpu)?;
    let rhs = Tensor::<Cpu, Float>::from_vec_f32(vec![2.0; n], Shape::new(vec![n]), &cpu)?;
    let outputs = backend.execute(&[DynTensor::Float(lhs), DynTensor::Float(rhs)])?;
    println!("{}", outputs[0]);
    Ok(())
}
```
