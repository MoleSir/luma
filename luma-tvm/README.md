# luma-tvm

A tiny TVM-style tensor compiler for [luma](../README.md).

```
TE (placeholder / compute / reduce)
        │  lower
        ▼
PrimFunc (TIR: For / BlockRealize / BufferStore)
        │  Schedule: split / fuse / reorder / parallel / vectorize / unroll
        ▼
C source ──▶ cc ──▶ dlopen ──▶ compiled kernel
                                   │
                                   ▼
                        CompileBackend + DynTensor
```

- **TE**: describe each output element (`compute`, `compute_reduce`, `placeholder`,
  `reduce_axis`, `sum` / `max` / `min`, elementwise operators).
- **Lower**: turn a TE graph into one `PrimFunc`. The output and placeholders are
  buffer parameters; every intermediate compute (and reduce temporary) becomes
  an `alloc_buffers` entry of the root block, so multi-stage graphs are
  materialized and emitted in topological order.
- **Schedule**: transform the TIR loop plan without changing the math
  (`split`, `fuse`, `reorder`, `parallel`, `vectorize`, `unroll`,
  `compute_at`).
- **Run**: generate C, compile it with the system `cc`, load it with
  `libloading`, and execute it through `CompileBackend` on luma tensors. The
  C backend uses `Cpu`, so inputs and outputs are `DynTensor<Cpu>` — no
  bespoke host-tensor type.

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
    let func = schedule.prim_func()?;

    let cpu = Cpu::default();
    let backend = CpuBackend::compile(&func, &cpu)?; // feature "cpu"

    let lhs = Tensor::<Cpu, Float>::from_vec_f32(vec![1.0; n], Shape::new(vec![n]), &cpu)?;
    let rhs = Tensor::<Cpu, Float>::from_vec_f32(vec![2.0; n], Shape::new(vec![n]), &cpu)?;
    let outputs = backend.execute(&[DynTensor::Float(lhs), DynTensor::Float(rhs)])?;
    println!("{}", outputs[0]);
    Ok(())
}
```

`CpuBackend::compile` is the `CompileBackend` trait method; `execute` accepts
inputs in the order of the non-output buffer parameters and returns outputs in
the order of the written parameters.

## Features

`cpu` is optional (it pulls in `luma-cpu`); without it luma-tvm is still a pure
IR/schedule/codegen crate plus the raw JIT API:

```toml
luma-tvm = { path = "../luma-tvm", features = ["cpu"] }
```

```sh
cargo run -p luma-tvm --features cpu --example jit_matmul
cargo run -p luma-tvm --example gemm          # print a hand-built TIR function
```

## How the C backend works

- `PrimFunc` parameters are either buffer parameters (`buffer_map`) or scalar
  parameters. The runtime classifies buffer parameters as inputs (never
  written) or outputs (written by a `BufferStore`).
- Generated functions have the ABI `void kernel(void** args)`, with `args[i]`
  corresponding to `PrimFunc::params[i]`. Input buffers are `const` pointers;
  outputs are writable pointers.
- Intermediate buffers (`BlockRealize::alloc_buffers`) are allocated with
  `calloc` when the block is entered and released with `free` when it exits.
  A partially predicated tile or a reduce temporary therefore starts zeroed and
  is deterministic.
- `parallel` / `vectorized` loops emit `#pragma omp` guarded by `#ifdef _OPENMP`.
  `CompileOptions::openmp` can disable OpenMP or force it; the default (`Auto`)
  retries without `-fopenmp` if the compiler rejects it.
- `CpuBackend` makes every input contiguous (`contiguous()` is an Arc clone
  when it already is), holds the storage read guards for the duration of the
  call, and constructs outputs with `Tensor::from_vec_*` (zero-copy from the
  kernel's output `Vec`). luma's Bool storage is bit-packed, so Bool
  inputs/outputs are converted to/from one byte per element at the boundary;
  internal Bool buffers stay native.

## v1 scope and limitations

- Static shapes, contiguous kernel layout. Non-contiguous luma inputs are
  materialized before the call.
- Boundary dtypes: F32, I32, Bool. The IR also has I64 (indices/scalars) and
  rejects F16 in C codegen. F64 / U8 / U32 need additional `DataType` variants
  in luma-tvm and are not wired yet.
- Scalar parameters are only reachable through `CompiledKernel::invoke_raw`;
  `CpuBackend::execute` takes `DynTensor`s and rejects them.
- TE lowering produces a single output. The runtime/ABI already supports
  multiple written parameters in a hand-built TIR function.
- Unix-like platforms only; uses the system `cc` (`$LUMA_TVM_CC` overrides it).
  Each compiled kernel intentionally leaks its shared-library mapping for the
  process lifetime (unloading a libgomp-backed DSO can crash).
- Out-of-memory inside a generated kernel calls `abort()`; the raw ABI has no
  status channel.
- The TIR interpreter is not implemented yet (`runtime/interpret` is empty).

## Tests

```sh
cargo test -p luma-tvm
cargo test -p luma-tvm --features cpu
LUMA_TVM_REQUIRE_CC=1 cargo test -p luma-tvm --features cpu
```

The C-compiler-dependent tests skip with a message when `cc` is unavailable;
`LUMA_TVM_REQUIRE_CC=1` turns that skip into a failure.

## License

MIT — see [LICENSE](LICENSE).
