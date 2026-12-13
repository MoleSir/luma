//! Graph → mlirs IR.
//!
//! The whole graph becomes one `func.func` over identity-layout memrefs.
//! Elementwise nodes become `linalg.generic`; shape ops are materialized by a
//! `linalg.generic` copy (the mlirs floor we build on has no memref layout
//! views yet). The textual MLIR is produced by mlirs' printer.

use super::expr::emit_expr;
use super::types::{memref_type, mlir_type, row_major};
use super::{MlirError, MlirResult};
use crate::{ConstData, Graph, NodeOp, ValueId};
use luma_tensor::{DType, Shape};
use mlirs::Ref;
use mlirs::dialects::linalg::{self, IteratorType};
use mlirs::dialects::{arith, func, math, memref};
use mlirs::ir::{AffineExpr, AffineMap, Block, Context, FunctionType, InsertionPoint, Module, Type, Value};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub(crate) struct ConstSpec {
    pub dtype: DType,
    pub shape: Shape,
    pub data: ConstData,
}

pub(crate) struct Emitted {
    pub module: String,
    pub wrapper: String,
    pub constants: Vec<ConstSpec>,
    pub input_specs: Vec<(DType, Shape)>,
    pub output_specs: Vec<(DType, Shape)>,
}

/// Emit MLIR for the subset supported by M1.
pub(crate) fn emit(graph: &Graph) -> MlirResult<Emitted> {
    crate::frontend::verify::verify(graph).map_err(|e| MlirError::Unsupported(format!("invalid graph: {e}")))?;

    let mut ctx = Context::new();
    ctx.register_dialect(arith::ArithDialect);
    ctx.register_dialect(func::FuncDialect);
    ctx.register_dialect(linalg::LinalgDialect);
    ctx.register_dialect(memref::MemRefDialect);
    ctx.register_dialect(math::MathDialect);

    let module = Module::create(&mut ctx);
    let signature = signature(&mut ctx, graph)?;
    // 一个函数，输入参数就是所有 arg 的类型，没有输出
    let function_type = FunctionType::get(&mut ctx, signature.arg_types, Vec::<Ref<Type>>::new());
    let function = {
        let mut ctx = InsertionPoint::new(&mut ctx, module.body.clone());
        func::func_op(&mut ctx, "luma_run_impl", function_type)?
    };

    let mut emitter = Emitter::new(graph, ctx, function.body.clone(), signature.input_specs, signature.constants, signature.output_specs);
    emitter.init_buffers(&function)?;
    emitter.emit_nodes()?;
    emitter.emit_output_copies()?;
    emitter.emit_deallocs()?;
    func::return_(&mut emitter.ctx, Vec::<Ref<Value>>::new())?;

    let module_text = module.to_string();
    let wrapper = render_wrapper(graph.inputs.len(), emitter.constants.len(), graph.outputs.len());
    Ok(Emitted {
        module: module_text,
        wrapper,
        constants: emitter.constants,
        input_specs: emitter.input_specs,
        output_specs: emitter.output_specs,
    })
}

struct Signature {
    arg_types: Vec<Ref<Type>>,
    input_specs: Vec<(DType, Shape)>,
    constants: Vec<ConstSpec>,
    output_specs: Vec<(DType, Shape)>,
}

fn sorted_constant_ids(graph: &Graph) -> Vec<ValueId> {
    let mut ids: Vec<ValueId> = graph.values.iter().filter(|v| v.data.is_some()).map(|v| v.id).collect();
    ids.sort_unstable();
    ids
}

fn signature(ctx: &mut Context, graph: &Graph) -> MlirResult<Signature> {
    // input、arg、out 都作为 arg 传入给函数对象
    let mut arg_types = Vec::new();
    let mut input_specs = Vec::new();
    // 收集输入类型和 spec
    for &id in &graph.inputs {
        let value = graph.value(id);
        arg_types.push(memref_type(ctx, value.shape.dims(), value.dtype)?);
        input_specs.push((value.dtype, value.shape.clone()));
    }

    // 收集 constant 的 Type 和 Spec
    let constant_ids = sorted_constant_ids(graph);
    let mut constants = Vec::with_capacity(constant_ids.len());
    for &id in &constant_ids {
        let value = graph.value(id);
        arg_types.push(memref_type(ctx, value.shape.dims(), value.dtype)?);
        constants.push(ConstSpec {
            dtype: value.dtype,
            shape: value.shape.clone(),
            data: value.data.as_ref().expect("filtered constant").clone(),
        });
    }

    let mut output_specs = Vec::new();
    for &id in &graph.outputs {
        let value = graph.value(id);
        arg_types.push(memref_type(ctx, value.shape.dims(), value.dtype)?);
        output_specs.push((value.dtype, value.shape.clone()));
    }

    Ok(Signature { arg_types, input_specs, constants, output_specs })
}

#[derive(Clone)]
struct ValueInfo {
    value: Ref<Value>,
    shape: Vec<usize>,
    dtype: DType,
}

struct Emitter<'a> {
    graph: &'a Graph,
    ctx: Context,
    // 所有的值，一步一步填充为 Some
    buffers: Vec<Option<ValueInfo>>,
    input_specs: Vec<(DType, Shape)>,
    output_specs: Vec<(DType, Shape)>,
    output_args: Vec<ValueInfo>,
    output_arg_for_value: HashMap<ValueId, usize>,
    constants: Vec<ConstSpec>,
    allocs: Vec<Ref<Value>>,
}

impl<'a> Emitter<'a> {
    fn new(
        graph: &'a Graph,
        mut ctx: Context,
        body: Ref<Block>,
        input_specs: Vec<(DType, Shape)>,
        constants: Vec<ConstSpec>,
        output_specs: Vec<(DType, Shape)>,
    ) -> Self {
        ctx.set_insertion_point(body.clone());
        Self {
            graph,
            ctx,
            buffers: vec![None; graph.values.len()],
            input_specs,
            output_specs,
            output_args: Vec::new(),
            output_arg_for_value: HashMap::new(),
            constants,
            allocs: Vec::new(),
        }
    }

    fn init_buffers(&mut self, function: &func::FuncOp) -> MlirResult<()> {
        let mut arg_index = 0;
        // 计算图输入
        for &id in &self.graph.inputs {
            if self.buffers[id].is_some() {
                return Err(MlirError::Unsupported(format!("value %{id} is listed as an input more than once")));
            }
            // 获取输入 value 和 arg value 对象
            let value = self.graph.value(id);
            let arg = function.argument(arg_index)?;
            arg_index += 1;
            // 记录这个 buffer：mlirValue 对象、shape、和 dtype
            self.buffers[id] = Some(ValueInfo { value: arg, shape: value.shape.dims().to_vec(), dtype: value.dtype });
        }

        let constant_ids = sorted_constant_ids(self.graph);
        // 对常量同理
        for (&id, spec) in constant_ids.iter().zip(&self.constants) {
            if self.buffers[id].is_some() {
                return Err(MlirError::Unsupported(format!("value %{id} is both an input and a constant")));
            }
            let arg = function.argument(arg_index)?;
            arg_index += 1;
            self.buffers[id] = Some(ValueInfo { value: arg, shape: spec.shape.dims().to_vec(), dtype: spec.dtype });
        }

        // 对输出同理
        for (i, (dtype, shape)) in self.output_specs.iter().enumerate() {
            let arg = function.argument(arg_index)?;
            arg_index += 1;
            let info = ValueInfo { value: arg, shape: shape.dims().to_vec(), dtype: *dtype };
            // 额外记录输出 args 的信息，output_arg_for_value 是 value id 到第几个 output 的映射（可以判断某个 node 的结果是不是最后的计算图输出）
            self.output_args.push(info);
            let id = self.graph.outputs[i];
            self.output_arg_for_value.entry(id).or_insert(i);
        }
        Ok(())
    }

    fn emit_nodes(&mut self) -> MlirResult<()> {
        for (node_idx, node) in self.graph.nodes.iter().enumerate() {
            if node.outputs.len() != 1 {
                return Err(MlirError::UnsupportedNode {
                    node: node_idx,
                    op: format!("{} outputs (M1 supports exactly one)", node.outputs.len()),
                });
            }
            let out_id = node.outputs[0];
            if self.buffers[out_id].is_some() {
                return Err(MlirError::UnsupportedNode { node: node_idx, op: "value is produced more than once".into() });
            }
            let out_value = self.graph.value(out_id);
            // 将 node 的输入 id 到 buffers 里面找，得到输入的 ValueInfo
            let inputs = node
                .inputs
                .iter()
                .map(|&id| self.buffers[id].clone().ok_or(MlirError::MissingValue(id)))
                .collect::<MlirResult<Vec<_>>>()?;
            let dest = self.destination(out_id, out_value)?;

            match &node.op {
                NodeOp::Binary(_)
                | NodeOp::BinaryScalarRhs(_, _)
                | NodeOp::BinaryScalarLhs(_, _)
                | NodeOp::Unary(_)
                | NodeOp::UnaryI(_)
                | NodeOp::FloatUnary(_)
                | NodeOp::Cmp(_)
                | NodeOp::CmpScalar(_, _)
                | NodeOp::Cast(_)
                | NodeOp::And
                | NodeOp::Or
                | NodeOp::Xor
                | NodeOp::Not => self.emit_elementwise(node_idx, out_value, &node.op, &inputs, &dest)?,
                NodeOp::Reshape
                | NodeOp::Transpose(_, _)
                | NodeOp::Permute(_)
                | NodeOp::Narrow(_, _, _)
                | NodeOp::Slice(_, _, _, _)
                | NodeOp::Squeeze(_)
                | NodeOp::Unsqueeze(_) => self.emit_view(node_idx, out_value, &node.op, &inputs, &dest)?,
                NodeOp::Broadcast => {
                    return Err(MlirError::UnsupportedNode { node: node_idx, op: "broadcast (M2)".into() });
                }
                other => return Err(MlirError::UnsupportedNode { node: node_idx, op: other.to_string() }),
            }
            self.buffers[out_id] = Some(dest);
        }
        Ok(())
    }

    fn destination(&mut self, out_id: ValueId, out_value: &crate::Value) -> MlirResult<ValueInfo> {
        // 如果 out_id 是整个计算图的输出，返回 self.output_args[i]
        if let Some(&i) = self.output_arg_for_value.get(&out_id) {
            return Ok(self.output_args[i].clone());
        }
        // 否则需要构造一个临时 mlir Value
        let element = mlir_type(&mut self.ctx, out_value.dtype)?;
        let value = memref::alloc(&mut self.ctx, out_value.shape.dims().to_vec(), element)?;
        // 记录到 allocs 中
        self.allocs.push(value.clone());
        Ok(ValueInfo { value, shape: out_value.shape.dims().to_vec(), dtype: out_value.dtype })
    }

    fn emit_elementwise(
        &mut self,
        node_idx: usize,
        out_value: &crate::Value,
        op: &NodeOp,
        inputs: &[ValueInfo],
        dest: &ValueInfo,
    ) -> MlirResult<()> {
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
            _ => return Err(MlirError::UnsupportedNode { node: node_idx, op: op.to_string() }),
        };
        if inputs.len() != arity {
            return Err(MlirError::UnsupportedNode { node: node_idx, op: format!("{op} with {} inputs, expected {arity}", inputs.len()) });
        }
        for (i, input) in inputs.iter().enumerate() {
            if input.shape != out_value.shape.dims() {
                return Err(MlirError::UnsupportedNode {
                    node: node_idx,
                    op: format!("{op} input {i} shape {:?} != output shape {:?}", input.shape, out_value.shape.dims()),
                });
            }
        }
        validate_elementwise_dtypes(node_idx, op, inputs, out_value.dtype)?;

        let rank = out_value.shape.rank();
        let maps = (0..=inputs.len()).map(|_| AffineMap::identity(rank as u32)).collect::<Vec<_>>();
        let iterators = vec![IteratorType::Parallel; rank];
        let values = inputs.iter().map(|input| input.value.clone()).collect::<Vec<_>>();
        let generic = linalg::generic_buffer(&mut self.ctx, values, [dest.value.clone()], maps, iterators)?;
        let block_args = generic.body.read().arguments.clone();
        {
            let mut ctx = InsertionPoint::new(&mut self.ctx, generic.body.clone());
            let input_dtypes = inputs.iter().map(|input| input.dtype).collect::<Vec<_>>();
            let result = emit_expr(&mut ctx, op, &block_args[..inputs.len()], &input_dtypes, out_value.dtype)?;
            linalg::yield_(&mut ctx, [result])?;
        }
        Ok(())
    }

    fn emit_view(
        &mut self,
        node_idx: usize,
        out_value: &crate::Value,
        op: &NodeOp,
        inputs: &[ValueInfo],
        dest: &ValueInfo,
    ) -> MlirResult<()> {
        if inputs.len() != 1 {
            return Err(MlirError::UnsupportedNode { node: node_idx, op: format!("{op} with {} inputs, expected 1", inputs.len()) });
        }
        let src = &inputs[0];
        let out_shape = out_value.shape.dims().to_vec();
        let input_map = view_input_map(src.shape.as_slice(), out_shape.as_slice(), op)
            .map_err(|message| MlirError::UnsupportedNode { node: node_idx, op: format!("{op}: {message}") })?;
        let out_rank = out_shape.len();
        if out_rank == 0 {
            return Err(MlirError::UnsupportedNode { node: node_idx, op: format!("{op}: rank-0 view (M1)") });
        }
        let maps = [input_map, AffineMap::identity(out_rank as u32)];
        let iterators = vec![IteratorType::Parallel; out_rank];
        let generic = linalg::generic_buffer(&mut self.ctx, [src.value.clone()], [dest.value.clone()], maps, iterators)?;
        let block_args = generic.body.read().arguments.clone();
        {
            let mut ctx = InsertionPoint::new(&mut self.ctx, generic.body.clone());
            linalg::yield_(&mut ctx, [block_args[0].clone()])?;
        }
        Ok(())
    }

    fn emit_output_copies(&mut self) -> MlirResult<()> {
        for (i, &id) in self.graph.outputs.iter().enumerate() {
            let src = self.buffers[id].clone().ok_or(MlirError::MissingValue(id))?;
            let dst = self.output_args[i].clone();
            if src.value == dst.value {
                continue;
            }
            if src.shape != dst.shape {
                return Err(MlirError::Unsupported(format!(
                    "output {i}: source shape {:?} != destination shape {:?}",
                    src.shape, dst.shape
                )));
            }
            memref::copy(&mut self.ctx, src.value, dst.value)?;
        }
        Ok(())
    }

    fn emit_deallocs(&mut self) -> MlirResult<()> {
        for value in self.allocs.iter().rev() {
            memref::dealloc(&mut self.ctx, value.clone())?;
        }
        Ok(())
    }
}

fn validate_elementwise_dtypes(node: usize, op: &NodeOp, inputs: &[ValueInfo], out: DType) -> MlirResult<()> {
    let err = |msg: String| Err(MlirError::UnsupportedNode { node, op: format!("{op}: {msg}") });
    match op {
        NodeOp::Binary(_) => {
            if inputs.iter().any(|b| b.dtype != out) {
                return err(format!("binary inputs must have dtype {out:?}, got {:?}", inputs.iter().map(|b| b.dtype).collect::<Vec<_>>()));
            }
        }
        NodeOp::BinaryScalarRhs(_, _) | NodeOp::BinaryScalarLhs(_, _) => {
            if inputs[0].dtype != out {
                return err(format!("input dtype {:?} != output dtype {out:?}", inputs[0].dtype));
            }
        }
        NodeOp::Cmp(_) => {
            if out != DType::Bool {
                return err(format!("comparison output must be Bool, got {out:?}"));
            }
            if inputs[0].dtype != inputs[1].dtype {
                return err(format!("comparison operands differ: {:?} vs {:?}", inputs[0].dtype, inputs[1].dtype));
            }
        }
        NodeOp::CmpScalar(_, _) => {
            if out != DType::Bool {
                return err(format!("comparison output must be Bool, got {out:?}"));
            }
        }
        NodeOp::Cast(dst) => {
            if *dst != out {
                return err(format!("cast target {dst:?} != output dtype {out:?}"));
            }
        }
        NodeOp::And | NodeOp::Or | NodeOp::Xor | NodeOp::Not => {
            if out != DType::Bool || inputs.iter().any(|b| b.dtype != DType::Bool) {
                return err("logical op must be Bool".into());
            }
        }
        NodeOp::Unary(_) | NodeOp::FloatUnary(_) => {
            if !inputs[0].dtype.is_float() || inputs[0].dtype != out {
                return err(format!("float unary input {:?}, output {out:?}", inputs[0].dtype));
            }
        }
        NodeOp::UnaryI(_) if !inputs[0].dtype.is_int() || inputs[0].dtype != out => {
            return err(format!("int unary input {:?}, output {out:?}", inputs[0].dtype));
        }
        _ => {}
    }
    Ok(())
}

fn view_input_map(src_shape: &[usize], out_shape: &[usize], op: &NodeOp) -> Result<AffineMap, String> {
    match op {
        NodeOp::Transpose(d1, d2) => {
            let rank = src_shape.len();
            if *d1 >= rank || *d2 >= rank {
                return Err(format!("transpose({d1}, {d2}) on rank {rank}"));
            }
            let mut perm: Vec<usize> = (0..rank).collect();
            perm.swap(*d1, *d2);
            let expected = perm.iter().map(|&d| src_shape[d]).collect::<Vec<_>>();
            if expected != out_shape {
                return Err(format!("transposed shape {expected:?} != output shape {out_shape:?}"));
            }
            Ok(permutation_input_map(&perm))
        }
        NodeOp::Permute(dims) => {
            let rank = src_shape.len();
            let mut sorted = dims.clone();
            sorted.sort_unstable();
            if dims.len() != rank || sorted != (0..rank).collect::<Vec<_>>() {
                return Err(format!("permute({dims:?}) is not a permutation"));
            }
            let expected = dims.iter().map(|&d| src_shape[d]).collect::<Vec<_>>();
            if expected != out_shape {
                return Err(format!("permuted shape {expected:?} != output shape {out_shape:?}"));
            }
            Ok(permutation_input_map(dims))
        }
        NodeOp::Narrow(dim, start, len) => {
            let end = start.checked_add(*len).ok_or_else(|| "narrow overflow".to_string())?;
            slice_input_map(src_shape, out_shape, *dim, *start, end, 1)
        }
        NodeOp::Slice(dim, start, end, step) => slice_input_map(src_shape, out_shape, *dim, *start, *end, *step),
        NodeOp::Squeeze(dim) => squeeze_input_map(src_shape, out_shape, *dim),
        NodeOp::Unsqueeze(dim) => unsqueeze_input_map(src_shape, out_shape, *dim),
        NodeOp::Reshape => reshape_input_map(src_shape, out_shape),
        _ => Err(format!("unsupported view {op}")),
    }
}

fn permutation_input_map(perm: &[usize]) -> AffineMap {
    let rank = perm.len();
    let mut inverse = vec![0usize; rank];
    for (out_dim, &src_dim) in perm.iter().enumerate() {
        inverse[src_dim] = out_dim;
    }
    let results = (0..rank).map(|src_dim| AffineExpr::dim(inverse[src_dim] as u32)).collect();
    AffineMap::from_results(rank as u32, results)
}

fn slice_input_map(
    src_shape: &[usize],
    out_shape: &[usize],
    dim: usize,
    start: usize,
    end: usize,
    step: usize,
) -> Result<AffineMap, String> {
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

fn squeeze_input_map(src_shape: &[usize], out_shape: &[usize], dim: usize) -> Result<AffineMap, String> {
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

fn unsqueeze_input_map(src_shape: &[usize], out_shape: &[usize], dim: usize) -> Result<AffineMap, String> {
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

fn reshape_input_map(src_shape: &[usize], out_shape: &[usize]) -> Result<AffineMap, String> {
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

fn render_wrapper(input_count: usize, constant_count: usize, output_count: usize) -> String {
    let count = input_count + constant_count + output_count;
    let args = (0..count).map(|i| format!("args[{i}]")).collect::<Vec<_>>().join(", ");
    let mut out = String::new();
    out.push_str(&format!("extern void luma_run_impl({});\n\n", (0..count).map(|_| "void *").collect::<Vec<_>>().join(", ")));
    out.push_str("void luma_run(void **args) {\n");
    out.push_str(&format!("    luma_run_impl({args});\n"));
    out.push_str("}\n");
    out
}
