# luma-tvm

A tiny TVM-style tensor compiler for [luma](../README.md).

```
TensorExpr (TE) ──▶ Schedule ──▶ PrimFunc (TIR) ──▶ Interpreter
                                                    └─▶ C codegen + cc + dlopen
```

- **TE**: describe each output element (`compute` / `compute_reduce`, plus
  broadcast elementwise, multi-axis reductions and batched matmul helpers).
- **Schedule**: transform the loop plan (`split`, `fuse`, `reorder`,
  `vectorize`, `parallel`, `unroll`, `tile`) without changing the math.
- **Lower**: turn a scheduled TE stage into an explicit loop-nest IR.
- **Run**: interpret the IR (correctness baseline), or generate C, compile it
  with the system `cc`, and load it with `libloading` (performance).

Status: milestones M0–M3 are complete (IR + interpreter, TE/Schedule/lowering,
C codegen/JIT). M4 provides runnable examples and a matmul schedule benchmark.
M5 is the design note for bridging `luma-compile` graphs; see
[docs/luma-compile-bridge.md](docs/luma-compile-bridge.md).

## Example

```rust
use luma_tvm::prelude::*;

let n = 1024;
let mut te = TensorExpr::new();
let a = te.placeholder("A", DType::F32, &[n])?;
let b = te.placeholder("B", DType::F32, &[n])?;
let i = te.axis("i", n);
let c = te.compute("C", &[i], |v| load(a, &[v[0].clone()]) + load(b, &[v[0].clone()]))?;

let mut schedule = te.schedule(c)?;
let i = schedule.stage(c)?.loops[0].var;
let (outer, inner) = schedule.split(c, i, 32)?;
schedule.vectorize(c, inner)?;
schedule.parallel(c, outer)?;

let func = schedule.lower()?;
println!("{func}");

let inputs = [HostTensor::from_f32(vec![1.0; n], &[n])?, HostTensor::from_f32(vec![2.0; n], &[n])?];
let out = CompiledKernel::interpreter(func.clone()).run(&inputs)?;
let jit = CompiledKernel::compile_c(func, &CCompiler::default())?;
let out2 = jit.run(&inputs)?;
assert_eq!(out[0].as_f32()?, out2[0].as_f32()?);
```

## Examples

```sh
cargo run -p luma-tvm --example vector_add
cargo run --release -p luma-tvm --example matmul_bench
```

`matmul_bench` compares three schedules for 256×256 f32 matmul (median of 11
runs, greedy `OMP_NUM_THREADS=4`, `-O3` without `-march=native`; numbers are
machine-dependent):

| schedule | time (ms) | GFLOPS |
| --- | ---: | ---: |
| naive `b,i,j,k` | 12.37 | 2.7 |
| `b,i,k,j` + SIMD | 0.74 | 45.4 |
| 3D blocking + fused parallel + SIMD | 0.57 | 59.2 |

The blocked kernel splits `i/j/k` by 32, fuses the two output blocks (64
OpenMP tasks), then reorders to `[ij, ko, ii, ki, ji]` and vectorizes `ji`.

## v1 scope

- Static shapes only; contiguous buffers.
- Dtypes: F32, F64, I32, U32, U8 (F16/BF16/Bool are rejected).
- Single-stage lowering: a compute reads placeholders directly.
  `compute → compute` returns `MultiStageUnsupported`; there is no
  `inline`/`compute_at` yet.
- Interpreter is serial; `parallel` only affects generated C.
- C kernels keep their shared-library mapping alive for the process lifetime
  (unloading a libgomp-backed library can crash); temporary source files are
  removed after compilation unless `LUMA_TVM_KEEP_SOURCE` is set.
- `CompileOptions` defaults: `$LUMA_TVM_CC` or `cc`, `-O3`, no
  `-march=native`; OpenMP is used when the kernel has parallel/vectorized
  loops and falls back to a serial build if compilation fails.

## Tests

```sh
cargo test -p luma-tvm
```

75 tests cover the IR, interpreter, TE operators, schedule transformations,
randomized comparisons against `luma_cpu::Cpu`, and the C backend.

## License

MIT — see [LICENSE](LICENSE).
