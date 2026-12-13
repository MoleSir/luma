//! Graph → mlirs module.
//!
//! The whole graph becomes one `func.func` over identity-layout memrefs.
//! Elementwise nodes become `linalg.generic`; shape ops are materialized by a
//! `linalg.generic` copy (the mlirs floor we build on has no memref layout
//! views yet). The textual MLIR is produced by mlirs' printer.
mod types;
mod expr;
use expr::build_expr;
use types::{memref_type, mlir_type, row_major};
use super::{MlirError, MlirResult};
use crate::{Graph, NodeOp, ValueId};
use luma_tensor::{DType, Shape};
use mlirs::Ref;
use mlirs::dialects::linalg::{self, IteratorType};
use mlirs::dialects::{arith, func, math, memref};
use mlirs::ir::{AffineExpr, AffineMap, Context, FunctionType, InsertionPoint, Module, Type, Value};
use std::collections::HashMap;

/// 编译产物：MLIR 文本、C wrapper，以及函数参数表。
pub(crate) struct KernelSource {
    pub(crate) mlir: String,
    pub(crate) wrapper_c: String,
    pub(crate) signature: Signature,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArgKind {
    Input,
    Constant,
    Output,
}

/// 函数的一个参数。顺序固定为：图输入 → 常量（按 value id） → 图输出。
pub(crate) struct Arg {
    pub(crate) id: ValueId,
    pub(crate) dtype: DType,
    pub(crate) shape: Shape,
    kind: ArgKind,
}

impl Arg {
    fn new(graph: &Graph, id: ValueId, kind: ArgKind) -> Self {
        let value = graph.value(id);
        Self { id, dtype: value.dtype, shape: value.shape.clone(), kind }
    }
}

/// 函数签名。`args` 的顺序就是 `func.func` 参数和 `luma_run` 的参数顺序。
pub(crate) struct Signature {
    args: Vec<Arg>,
    input_count: usize,
    constant_count: usize,
    output_count: usize,
    /// graph value id → 它是第几个图输出（重复输出取第一次出现）。
    output_index: HashMap<ValueId, usize>,
}

impl Signature {
    fn new(graph: &Graph) -> Self {
        // 参数顺序固定为：图输入 → 常量（按 id 排序） → 图输出。
        let mut args =
            Vec::with_capacity(graph.inputs.len() + graph.values.iter().filter(|value| value.data.is_some()).count() + graph.outputs.len());
        for &id in &graph.inputs {
            args.push(Arg::new(graph, id, ArgKind::Input));
        }

        // 常量是带 data 的 leaf。排序是为了让每次编译的参数顺序稳定。
        let mut constant_ids: Vec<ValueId> = graph.values.iter().filter(|value| value.data.is_some()).map(|value| value.id).collect();
        constant_ids.sort_unstable();
        for &id in &constant_ids {
            args.push(Arg::new(graph, id, ArgKind::Constant));
        }

        // 输出参数单独追加；它可能和某个输入/常量是同一个 value。
        for &id in &graph.outputs {
            args.push(Arg::new(graph, id, ArgKind::Output));
        }

        let mut output_index = HashMap::new();
        for (index, &id) in graph.outputs.iter().enumerate() {
            output_index.entry(id).or_insert(index);
        }

        let input_count = graph.inputs.len();
        let constant_count = constant_ids.len();
        let output_count = graph.outputs.len();
        Self { args, input_count, constant_count, output_count, output_index }
    }

    pub(crate) fn inputs(&self) -> &[Arg] {
        &self.args[..self.input_count]
    }

    pub(crate) fn constants(&self) -> &[Arg] {
        &self.args[self.input_count..self.input_count + self.constant_count]
    }

    pub(crate) fn outputs(&self) -> &[Arg] {
        let start = self.input_count + self.constant_count;
        &self.args[start..start + self.output_count]
    }

    fn arg_types(&self, context: &mut Context) -> MlirResult<Vec<Ref<Type>>> {
        self.args.iter().map(|arg| memref_type(context, arg.shape.dims(), arg.dtype)).collect()
    }
}

/// 把一个 graph 的值映射到函数里的 memref。
#[derive(Clone)]
struct Buffer {
    value: Ref<Value>,
    shape: Shape,
    dtype: DType,
}

/// 负责构造一个 module、一个 `func.func`。
pub(crate) struct ModuleBuilder<'a> {
    graph: &'a Graph,
    context: Context,
    module: Module,
    signature: Signature,

    /// graph value id → 函数里的 buffer（输入、常量、临时 alloc）。
    buffers: Vec<Option<Buffer>>,
    /// 图输出对应的函数参数，顺序和 `graph.outputs` 一致。
    outputs: Vec<Buffer>,
    /// 本函数 alloc 出来的临时 buffer，return 前统一释放。
    temporaries: Vec<Ref<Value>>,
}

impl<'a> ModuleBuilder<'a> {
    pub(crate) fn new(graph: &'a Graph) -> MlirResult<Self> {
        // 先检查图结构，后面的 lowering 就可以假定 SSA、单输出这些成立。
        crate::frontend::verify::verify(graph).map_err(|error| MlirError::Unsupported(format!("invalid graph: {error}")))?;

        // 创建 context，注册这次会用到的 dialect。
        let mut context = Context::new();
        context.register_dialect(arith::ArithDialect);
        context.register_dialect(func::FuncDialect);
        context.register_dialect(linalg::LinalgDialect);
        context.register_dialect(memref::MemRefDialect);
        context.register_dialect(math::MathDialect);

        // 一个 graph 对应一个 module、一个函数。
        let module = Module::create(&mut context);

        // 参数顺序固定为：图输入 → 常量（按 id） → 图输出。
        // Signature 是这份顺序的唯一来源。
        let signature = Signature::new(graph);

        Ok(Self {
            graph,
            context,
            module,
            signature,
            buffers: vec![None; graph.values.len()],
            outputs: Vec::with_capacity(graph.outputs.len()),
            temporaries: Vec::new(),
        })
    }

    pub(crate) fn build(mut self) -> MlirResult<KernelSource> {
        // 1. 建 func.func，并把函数参数绑定到 buffers / outputs。
        self.build_function()?;

        // 2. 按 node 顺序生成函数体。
        self.build_nodes()?;

        // 3. 把图输出复制到输出参数；直接写输出参数的 node 不用复制。
        self.copy_outputs()?;

        // 4. 释放临时 buffer，然后 return。
        self.free_temporaries()?;
        func::return_(&mut self.context, Vec::<Ref<Value>>::new())?;

        // 5. 生成最终文本。
        let mlir = self.module.to_string();
        let wrapper_c = self.wrapper_c();
        Ok(KernelSource { mlir, wrapper_c, signature: self.signature })
    }

    fn build_function(&mut self) -> MlirResult<()> {
        // 函数参数类型直接从 signature 来。
        let arg_types = self.signature.arg_types(&mut self.context)?;
        let function_type = FunctionType::get(&mut self.context, arg_types, Vec::<Ref<Type>>::new());

        // 在 module 的 body 里插入函数。
        let function = {
            let mut context = InsertionPoint::new(&mut self.context, self.module.body.clone());
            func::func_op(&mut context, "luma_run_impl", function_type)?
        };

        // signature 的第 i 个 Arg 就是函数的第 i 个参数。
        for (index, arg) in self.signature.args.iter().enumerate() {
            let value = function.argument(index)?;
            let buffer = Buffer { value, shape: arg.shape.clone(), dtype: arg.dtype };

            // 输入和常量参与计算，放进 buffers；输出参数只用来接收结果。
            match arg.kind {
                ArgKind::Input | ArgKind::Constant => self.buffers[arg.id] = Some(buffer),
                ArgKind::Output => self.outputs.push(buffer),
            }
        }

        // 后续 node 都写进函数体。
        self.context.set_insertion_point(function.body.clone());
        Ok(())
    }

    fn build_nodes(&mut self) -> MlirResult<()> {
        // 图里的 node 已经按 SSA 顺序排列，直接顺序生成。
        for (index, node) in self.graph.nodes.iter().enumerate() {
            // verify 保证每个 node 只有一个输出，且输出没有被前面的 node 生产过。
            let out_id = node.outputs[0];
            let out_value = self.graph.value(out_id);

            // 找到这个 node 的输入 buffer。
            let inputs = node
                .inputs
                .iter()
                .map(|&id| self.buffers[id].clone().ok_or(MlirError::MissingValue(id)))
                .collect::<MlirResult<Vec<_>>>()?;

            // 如果这个值本身就是图输出，就直接写输出参数；否则 alloc 一个临时 buffer。
            let dest = self.destination(out_id, out_value)?;

            // view 和 elementwise 分开生成；其他 op 在 build_elementwise 里报 unsupported。
            match &node.op {
                NodeOp::Reshape
                | NodeOp::Transpose(_, _)
                | NodeOp::Permute(_)
                | NodeOp::Narrow(_, _, _)
                | NodeOp::Slice(_, _, _, _)
                | NodeOp::Squeeze(_)
                | NodeOp::Unsqueeze(_) => self.build_view(index, out_value, &node.op, &inputs, &dest)?,
                _ => self.build_elementwise(index, out_value, &node.op, &inputs, &dest)?,
            }

            self.buffers[out_id] = Some(dest);
        }
        Ok(())
    }

    fn destination(&mut self, out_id: ValueId, out_value: &crate::Value) -> MlirResult<Buffer> {
        // 图输出已经有调用方给的 buffer，直接返回它。
        if let Some(&index) = self.signature.output_index.get(&out_id) {
            return Ok(self.outputs[index].clone());
        }

        // 中间值需要一块临时 memref；记下来，函数返回前释放。
        let element = mlir_type(&mut self.context, out_value.dtype)?;
        let value = memref::alloc(&mut self.context, out_value.shape.dims().to_vec(), element)?;
        self.temporaries.push(value.clone());
        Ok(Buffer { value, shape: out_value.shape.clone(), dtype: out_value.dtype })
    }

    fn build_elementwise(
        &mut self,
        node_idx: usize,
        out_value: &crate::Value,
        op: &NodeOp,
        inputs: &[Buffer],
        dest: &Buffer,
    ) -> MlirResult<()> {
        // 先确定这个 op 需要几个输入；不是 elementwise 的 op 在这里报错。
        let arity = match op {
            NodeOp::Binary(_) | NodeOp::Cmp(_) | NodeOp::And | NodeOp::Or | NodeOp::Xor => 2,
            NodeOp::BinaryScalarRhs(_, _)
            | NodeOp::BinaryScalarLhs(_, _)
            | NodeOp::Unary(_)
            | NodeOp::UnaryI(_)
            | NodeOp::FloatUnary(_)
            | NodeOp::CmpScalar(_, _)
            | NodeOp::Cast(_)
            | NodeOp::Not => 1,
            NodeOp::Broadcast => {
                return Err(MlirError::UnsupportedNode { node: node_idx, op: "broadcast (M2)".into() });
            }
            _ => return Err(MlirError::UnsupportedNode { node: node_idx, op: op.to_string() }),
        };

        if inputs.len() != arity {
            return Err(MlirError::UnsupportedNode { node: node_idx, op: format!("{op} with {} inputs, expected {arity}", inputs.len()) });
        }

        // 元素级 op 的输入和输出 shape 必须一致。
        for (index, input) in inputs.iter().enumerate() {
            if input.shape != out_value.shape {
                return Err(MlirError::UnsupportedNode {
                    node: node_idx,
                    op: format!("{op} input {index} shape {:?} != output shape {:?}", input.shape.dims(), out_value.shape.dims()),
                });
            }
        }

        let input_dtypes = inputs.iter().map(|input| input.dtype).collect::<Vec<_>>();
        check_dtypes(op, &input_dtypes, out_value.dtype)
            .map_err(|message| MlirError::UnsupportedNode { node: node_idx, op: format!("{op}: {message}") })?;

        // 每个输入和输出都是同一个 iteration space 上的 identity map。
        let rank = out_value.shape.rank();
        let maps = vec![AffineMap::identity(rank as u32); inputs.len() + 1];
        let iterators = vec![IteratorType::Parallel; rank];
        let values = inputs.iter().map(|input| input.value.clone()).collect::<Vec<_>>();
        let generic = linalg::generic_buffer(&mut self.context, values, [dest.value.clone()], maps, iterators)?;

        // 在 generic 的 body 里生成表达式，然后 yield。
        let block_args = generic.body.read().arguments.clone();
        {
            let mut context = InsertionPoint::new(&mut self.context, generic.body.clone());
            let result = build_expr(&mut context, op, &block_args[..inputs.len()], &input_dtypes, out_value.dtype)?;
            linalg::yield_(&mut context, [result])?;
        }
        Ok(())
    }

    fn build_view(&mut self, node_idx: usize, out_value: &crate::Value, op: &NodeOp, inputs: &[Buffer], dest: &Buffer) -> MlirResult<()> {
        if inputs.len() != 1 {
            return Err(MlirError::UnsupportedNode { node: node_idx, op: format!("{op} with {} inputs, expected 1", inputs.len()) });
        }

        let src = &inputs[0];
        let out_shape = out_value.shape.dims().to_vec();
        let input_map = view_map(src.shape.dims(), &out_shape, op)
            .map_err(|message| MlirError::UnsupportedNode { node: node_idx, op: format!("{op}: {message}") })?;
        let out_rank = out_shape.len();
        if out_rank == 0 {
            return Err(MlirError::UnsupportedNode { node: node_idx, op: format!("{op}: rank-0 view (M1)") });
        }

        // 输入 map 把输出坐标映射回输入坐标；输出 map 是 identity。
        let maps = [input_map, AffineMap::identity(out_rank as u32)];
        let iterators = vec![IteratorType::Parallel; out_rank];
        let generic = linalg::generic_buffer(&mut self.context, [src.value.clone()], [dest.value.clone()], maps, iterators)?;

        // view 只是复制，body 直接 yield 输入元素。
        let block_args = generic.body.read().arguments.clone();
        {
            let mut context = InsertionPoint::new(&mut self.context, generic.body.clone());
            linalg::yield_(&mut context, [block_args[0].clone()])?;
        }
        Ok(())
    }

    fn copy_outputs(&mut self) -> MlirResult<()> {
        // 图输出必须落在调用方给的输出 buffer 里；直接写输出参数的 node 跳过。
        for (index, &id) in self.graph.outputs.iter().enumerate() {
            let src = self.buffers[id].clone().ok_or(MlirError::MissingValue(id))?;
            let dst = &self.outputs[index];
            if src.value == dst.value {
                continue;
            }
            if src.shape != dst.shape {
                return Err(MlirError::Unsupported(format!(
                    "output {index}: source shape {:?} != destination shape {:?}",
                    src.shape.dims(),
                    dst.shape.dims()
                )));
            }
            memref::copy(&mut self.context, src.value, dst.value.clone())?;
        }
        Ok(())
    }

    fn free_temporaries(&mut self) -> MlirResult<()> {
        // 临时 buffer 逆序释放。
        for value in self.temporaries.iter().rev() {
            memref::dealloc(&mut self.context, value.clone())?;
        }
        Ok(())
    }

    fn wrapper_c(&self) -> String {
        // C wrapper 把 void **args 摊开，转调 luma_run_impl。
        let count = self.signature.args.len();
        let args = (0..count).map(|index| format!("args[{index}]")).collect::<Vec<_>>().join(", ");
        let mut out = String::new();
        out.push_str(&format!("extern void luma_run_impl({});\n\n", (0..count).map(|_| "void *").collect::<Vec<_>>().join(", ")));
        out.push_str("void luma_run(void **args) {\n");
        out.push_str(&format!("    luma_run_impl({args});\n"));
        out.push_str("}\n");
        out
    }
}

// 检查 elementwise op 的 dtype 规则。返回 Err(String)，由调用方补上 node 编号。
fn check_dtypes(op: &NodeOp, input_dtypes: &[DType], out: DType) -> Result<(), String> {
    match op {
        NodeOp::Binary(_) => {
            if input_dtypes.iter().any(|dtype| *dtype != out) {
                return Err(format!("binary inputs must have dtype {out:?}, got {input_dtypes:?}"));
            }
        }
        NodeOp::BinaryScalarRhs(_, _) | NodeOp::BinaryScalarLhs(_, _) => {
            if input_dtypes[0] != out {
                return Err(format!("input dtype {:?} != output dtype {out:?}", input_dtypes[0]));
            }
        }
        NodeOp::Cmp(_) => {
            if out != DType::Bool {
                return Err(format!("comparison output must be Bool, got {out:?}"));
            }
            if input_dtypes[0] != input_dtypes[1] {
                return Err(format!("comparison operands differ: {:?} vs {:?}", input_dtypes[0], input_dtypes[1]));
            }
        }
        NodeOp::CmpScalar(_, _) => {
            if out != DType::Bool {
                return Err(format!("comparison output must be Bool, got {out:?}"));
            }
        }
        NodeOp::Cast(dst) => {
            if *dst != out {
                return Err(format!("cast target {dst:?} != output dtype {out:?}"));
            }
        }
        NodeOp::And | NodeOp::Or | NodeOp::Xor | NodeOp::Not => {
            if out != DType::Bool || input_dtypes.iter().any(|dtype| *dtype != DType::Bool) {
                return Err("logical op must be Bool".into());
            }
        }
        NodeOp::Unary(_) | NodeOp::FloatUnary(_) => {
            if !input_dtypes[0].is_float() || input_dtypes[0] != out {
                return Err(format!("float unary input {:?}, output {out:?}", input_dtypes[0]));
            }
        }
        NodeOp::UnaryI(_) if !input_dtypes[0].is_int() || input_dtypes[0] != out => {
            return Err(format!("int unary input {:?}, output {out:?}", input_dtypes[0]));
        }
        _ => {}
    }
    Ok(())
}

// view op 的输入 affine map：把输出坐标映射回输入坐标。
fn view_map(src_shape: &[usize], out_shape: &[usize], op: &NodeOp) -> Result<AffineMap, String> {
    match op {
        NodeOp::Transpose(d1, d2) => {
            let rank = src_shape.len();
            if *d1 >= rank || *d2 >= rank {
                return Err(format!("transpose({d1}, {d2}) on rank {rank}"));
            }
            let mut perm: Vec<usize> = (0..rank).collect();
            perm.swap(*d1, *d2);
            let expected = perm.iter().map(|&dim| src_shape[dim]).collect::<Vec<_>>();
            if expected != out_shape {
                return Err(format!("transposed shape {expected:?} != output shape {out_shape:?}"));
            }
            Ok(permutation_map(&perm))
        }
        NodeOp::Permute(dims) => {
            let rank = src_shape.len();
            let mut sorted = dims.clone();
            sorted.sort_unstable();
            if dims.len() != rank || sorted != (0..rank).collect::<Vec<_>>() {
                return Err(format!("permute({dims:?}) is not a permutation"));
            }
            let expected = dims.iter().map(|&dim| src_shape[dim]).collect::<Vec<_>>();
            if expected != out_shape {
                return Err(format!("permuted shape {expected:?} != output shape {out_shape:?}"));
            }
            Ok(permutation_map(dims))
        }
        NodeOp::Narrow(dim, start, len) => {
            let end = start.checked_add(*len).ok_or_else(|| "narrow overflow".to_string())?;
            slice_map(src_shape, out_shape, *dim, *start, end, 1)
        }
        NodeOp::Slice(dim, start, end, step) => slice_map(src_shape, out_shape, *dim, *start, *end, *step),
        NodeOp::Squeeze(dim) => squeeze_map(src_shape, out_shape, *dim),
        NodeOp::Unsqueeze(dim) => unsqueeze_map(src_shape, out_shape, *dim),
        NodeOp::Reshape => reshape_map(src_shape, out_shape),
        _ => Err(format!("unsupported view {op}")),
    }
}

// linalg 的输入 map 是“输出坐标 → 输入坐标”，所以这里用 perm 的逆置换。
fn permutation_map(perm: &[usize]) -> AffineMap {
    let rank = perm.len();
    let mut inverse = vec![0usize; rank];
    for (out_dim, &src_dim) in perm.iter().enumerate() {
        inverse[src_dim] = out_dim;
    }
    AffineMap::permutation(&inverse)
}

// narrow 固定 step=1；slice 允许 step。输出坐标 d 对应输入 start + d*step。
fn slice_map(src_shape: &[usize], out_shape: &[usize], dim: usize, start: usize, end: usize, step: usize) -> Result<AffineMap, String> {
    let rank = src_shape.len();
    if dim >= rank {
        return Err(format!("slice on dim {dim} of rank {rank}"));
    }
    if step == 0 || start > end || end > src_shape[dim] {
        return Err(format!("invalid slice {start}..{end}:{step} for dim {dim}"));
    }
    let len = if start == end { 0 } else { (start..end).step_by(step).len() };
    let mut expected = src_shape.to_vec();
    expected[dim] = len;
    if expected != out_shape {
        return Err(format!("slice shape {expected:?} != output shape {out_shape:?}"));
    }

    let results = (0..rank)
        .map(|source_dim| {
            let dim_expr = AffineExpr::dim(source_dim as u32);
            if source_dim == dim {
                dim_expr * AffineExpr::constant(step as i64) + AffineExpr::constant(start as i64)
            } else {
                dim_expr
            }
        })
        .collect();
    Ok(AffineMap::from_results(rank as u32, results))
}

// squeeze：输入坐标在 dim 上固定为 0，其余维度前移/后移。
fn squeeze_map(src_shape: &[usize], out_shape: &[usize], dim: usize) -> Result<AffineMap, String> {
    if dim >= src_shape.len() || src_shape[dim] != 1 {
        return Err(format!("squeeze({dim}) on shape {src_shape:?}"));
    }
    let mut expected = src_shape.to_vec();
    expected.remove(dim);
    if expected != out_shape {
        return Err(format!("squeezed shape {expected:?} != output shape {out_shape:?}"));
    }

    let results = (0..src_shape.len())
        .map(|source_dim| {
            if source_dim < dim {
                AffineExpr::dim(source_dim as u32)
            } else if source_dim == dim {
                AffineExpr::constant(0)
            } else {
                AffineExpr::dim((source_dim - 1) as u32)
            }
        })
        .collect();
    Ok(AffineMap::from_results(out_shape.len() as u32, results))
}

// unsqueeze：输出在 dim 上多一维，映射时跳过它。
fn unsqueeze_map(src_shape: &[usize], out_shape: &[usize], dim: usize) -> Result<AffineMap, String> {
    if dim > src_shape.len() {
        return Err(format!("unsqueeze({dim}) on rank {}", src_shape.len()));
    }
    let mut expected = src_shape.to_vec();
    expected.insert(dim, 1);
    if expected != out_shape {
        return Err(format!("unsqueezed shape {expected:?} != output shape {out_shape:?}"));
    }

    let results = (0..src_shape.len())
        .map(
            |source_dim| {
                if source_dim < dim { AffineExpr::dim(source_dim as u32) } else { AffineExpr::dim((source_dim + 1) as u32) }
            },
        )
        .collect();
    Ok(AffineMap::from_results(out_shape.len() as u32, results))
}

// reshape：输出按 row-major 算 flat index，再用 floordiv/mod 反推输入坐标。
fn reshape_map(src_shape: &[usize], out_shape: &[usize]) -> Result<AffineMap, String> {
    if src_shape.is_empty() || out_shape.is_empty() {
        return Err("rank-0 reshape (M1)".into());
    }
    if src_shape.iter().product::<usize>() != out_shape.iter().product::<usize>() {
        return Err(format!("element count mismatch: {src_shape:?} -> {out_shape:?}"));
    }
    if src_shape.contains(&0) || out_shape.contains(&0) {
        return Err("empty tensor reshape".into());
    }

    let out_strides = row_major(out_shape);
    let terms = out_strides
        .iter()
        .enumerate()
        .map(|(dim, &stride)| {
            let dim_expr = AffineExpr::dim(dim as u32);
            if stride == 1 { dim_expr } else { dim_expr * AffineExpr::constant(stride as i64) }
        })
        .collect::<Vec<_>>();
    let flat = terms.into_iter().reduce(|acc, term| acc + term).unwrap_or_else(|| AffineExpr::constant(0));

    let src_strides = row_major(src_shape);
    let results = (0..src_shape.len())
        .map(|dim| {
            let size = src_shape[dim];
            let stride = src_strides[dim];
            if size == 1 {
                AffineExpr::constant(0)
            } else if stride == 1 {
                flat.clone().modulo(AffineExpr::constant(size as i64))
            } else {
                flat.clone().floordiv(AffineExpr::constant(stride as i64)).modulo(AffineExpr::constant(size as i64))
            }
        })
        .collect();
    Ok(AffineMap::from_results(out_shape.len() as u32, results))
}
