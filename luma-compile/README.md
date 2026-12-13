# luma-compile

Trace, compile, and execute `luma-nn` modules as portable, device/kind-erased graphs (the Rust analogue of `torch.jit.trace`).

## Usage

```rust
use luma_compile::trace;
use luma_nn::Linear;
use luma_tensor::dtype::FloatDType;
use luma_tensor::{Cpu, Tensor};

let linear = Linear::new(3, 4, true, Cpu).unwrap();
let x = Tensor::<Cpu>::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3), FloatDType::F32).unwrap();

// capture the forward pass as a graph, then compile and run it
let graph = trace(&linear, &x).unwrap();
let mut exec = graph.lock().unwrap().compile(&Cpu).unwrap();
let out = exec.run(&[x.clone().into()]).unwrap();
println!("{}", out[0].as_float().unwrap());
```

## Low-level tracing

```rust
use luma_compile::{Trace, Traced};
use luma_tensor::dtype::FloatDType;
use luma_tensor::{Float, Tensor};

let trace = Trace::new();
let a = Tensor::<Trace, Float>::full(&[2, 3], 1.0, (&trace, FloatDType::F32)).unwrap();
let b = a.relu().unwrap();
println!("{}", trace.graph().lock().unwrap());
```

## MLIR backend (M1)

```sh
MLIR_BIN_DIR=/path/to/llvm-build/bin \
LUMA_MLIR_DUMP=/tmp/luma-mlir \
cargo run -p luma-compile --example mlir_m1
```

`MlirGraphBackend` builds the graph with `mlirs`, lowers it to one `func.func`
over `memref`s, runs `mlir-opt`/`mlir-translate`/`llc`, links a shared library,
and calls the exported `luma_run(void **args)` through `libloading`.

M1 covers:

- elementwise: binary, scalar LHS/RHS, compare, cast, bool logic, unary int/float;
- views: reshape, transpose, permute, narrow, slice, squeeze, unsqueeze
  (materialized by `linalg.generic` copies for now);
- `F32`/`F64`/`I32`/`U8`/`U32`/`Bool`.

Not yet: matmul, reduce, softmax, broadcast, gather/scatter/cat, and fusion.
Those return a compile-time `UnsupportedNode` error.

Generated `kernel.mlir`, `kernel.llvm.mlir`, `kernel.ll`, `kernel.o`, and
`wrapper.c` stay under `LUMA_MLIR_DUMP/run-*` for inspection.

## License

MIT — see [LICENSE](LICENSE).
