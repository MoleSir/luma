use super::{Error, Expr, ReduceKind, Result, Tensor, TensorId, TensorOp};
use crate::ir::tir::{
    BinaryOp, Block, BlockStmt, Buffer, DataType, Expr as TirExpr, FloatDType, ForKind, ForStmt, Function, FunctionBuilder, IntDType,
    IterType, IterVar, Stmt, Var,
};
use std::collections::{HashMap, HashSet};

/// 从单个 output Tensor 出发，lower 出一个 Function。
///
/// 规则：
/// - 所有可达 PlaceholderOp 作为输入参数；
/// - output Tensor 作为输出参数（Function 没有返回值）；
/// - 其余可达 ComputeOp 作为中间 buffer，放在 root block 的 alloc_buffers。
pub fn lower(output: &Tensor) -> Result<Function> {
    let mut lowering = Lowering::new(output);
    lowering.run()
}

/// 便利函数：lower 后直接包成 TIR Schedule。
pub fn create_schedule(output: &Tensor) -> Result<crate::ir::tir::Schedule> {
    Ok(crate::ir::tir::Schedule::new(lower(output)?)?)
}

struct Lowering<'a> {
    output: &'a Tensor,
    /// 拓扑序：placeholders 在前，computes 在后。
    order: Vec<Tensor>,
    visited: HashSet<TensorId>,
    buffers: HashMap<TensorId, Buffer>,
    /// root block 中声明的 buffer：中间 tensor 以及 Reduce 物化产生的临时 buffer。
    alloc_buffers: Vec<Buffer>,
    /// 已占用的 block/buffer 名称，给临时 buffer 生成不冲突的名字。
    used_names: HashSet<String>,
    temp_count: usize,
}

impl<'a> Lowering<'a> {
    fn new(output: &'a Tensor) -> Self {
        Self {
            output,
            order: Vec::new(),
            visited: HashSet::new(),
            buffers: HashMap::new(),
            alloc_buffers: Vec::new(),
            used_names: HashSet::new(),
            temp_count: 0,
        }
    }

    fn run(&mut self) -> Result<Function> {
        // 按照顺序递归收集 Tensor
        self.collect_order(self.output)?;

        // 输出不可以由 place holder 得到
        if matches!(self.output.op(), TensorOp::Placeholder(_)) {
            return Err(Error::Unsupported("cannot lower a placeholder tensor".to_string()));
        }

        // 遍历 tensor 拓扑排序，收集他们的 tensor 名称，不允许出现相同的名字
        let mut names = HashSet::new();
        for tensor in &self.order {
            if !names.insert(tensor.name().to_string()) {
                return Err(Error::DuplicateName(tensor.name().to_string()));
            }
        }
        self.used_names = names;

        // 利用 prim func build 创建 tensor
        let mut func_builder = FunctionBuilder::new("main");

        // 按照拓扑排序遍历 tensor，每个 tensor 会申请一个 Buffer 和 tensor 对应，得到 self.buffers 映射关系
        for tensor in &self.order {
            let dtype = tensor.dtype()?;
            // 根据 tensor 的类型获取 buffer 对象
            let buffer = if matches!(tensor.op(), TensorOp::Placeholder(_)) {
                func_builder.param(tensor.name(), tensor.shape().to_vec(), dtype)
            } else if tensor.id() == self.output.id() {
                func_builder.output_param(tensor.name(), tensor.shape().to_vec(), dtype)
            } else {
                // 中间 compute 在当前函数中临时申请 buffer。
                let buffer = func_builder.alloc_buffer(tensor.name(), tensor.shape().to_vec(), dtype);
                self.alloc_buffers.push(buffer.clone());
                buffer
            };
            self.buffers.insert(tensor.id(), buffer);
        }

        // 遍历所有需要计算得到的 tensor，对齐收集一个 stmt
        let order = self.order.clone();
        let mut stmts = Vec::new();
        for tensor in &order {
            if matches!(tensor.op(), TensorOp::Compute(_)) {
                stmts.push(self.emit_compute(tensor)?);
            }
        }

        let body = Stmt::Seq(stmts);
        let alloc_buffers = std::mem::take(&mut self.alloc_buffers);
        let body = if alloc_buffers.is_empty() {
            body
        } else {
            if self.used_names.contains("root") {
                return Err(Error::DuplicateName("root".to_string()));
            }
            let root = Block { name: "root".to_string(), iter_vars: Vec::new(), body: Box::new(body), init: None, alloc_buffers };
            Stmt::Block(BlockStmt { iter_values: Vec::new(), predicate: TirExpr::BoolImm(true), block: Box::new(root) })
        };

        Ok(func_builder.finish(body))
    }

    fn collect_order(&mut self, tensor: &Tensor) -> Result<()> {
        if !self.visited.insert(tensor.id()) {
            return Ok(());
        }

        match tensor.op() {
            TensorOp::Placeholder(_) => self.order.push(tensor.clone()),
            TensorOp::Compute(compute) => {
                for input in compute.body.collect_inputs() {
                    self.collect_order(&input)?;
                }
                self.order.push(tensor.clone());
            }
        }

        Ok(())
    }

    // tensor 必须是一个 compute，获取这个 tensor 的计算过程，封装为一个 tir::Stmt
    fn emit_compute(&mut self, tensor: &Tensor) -> Result<Stmt> {
        let compute = match tensor.op() {
            TensorOp::Compute(compute) => compute,
            TensorOp::Placeholder(_) => Err(Error::Unsupported("cannot emit a placeholder as a compute".to_string()))?,
        };

        // 找到 tensor 对应的 Buffer 队形
        let output = self.buffers.get(&tensor.id()).cloned().ok_or_else(|| Error::UnknownTensor(tensor.name().to_string()))?;

        // 根据 compute 的计算方法，获取 block 和它前面需要先执行的 stmt
        let (block, prelude) = match &compute.body {
            // Reduce 恰好是整个 compute 的根时，直接把它实现为输出 buffer 的 reduction block。
            Expr::Reduce { kind, value, axis } => {
                if axis.iter_type != IterType::Reduce {
                    return Err(Error::InvalidReduceAxis(axis.var.name.clone()));
                }
                if !value.collect_reduce_axes().is_empty() {
                    return Err(Error::Unsupported("nested reduction is not supported".to_string()));
                }

                let mut iter_vars = compute.spatial_axes.clone();
                iter_vars.push(axis.clone());
                let spatial_indices: Vec<TirExpr> = compute.spatial_axes.iter().map(|iter_var| TirExpr::Var(iter_var.var.id)).collect();

                let reduced = self.lower_expr(value, &compute.spatial_axes, tensor.name())?;
                let loaded = output.load(spatial_indices.clone());
                let combined = match kind {
                    ReduceKind::Sum => TirExpr::Binary { op: BinaryOp::Add, lhs: Box::new(loaded), rhs: Box::new(reduced.value) },
                    ReduceKind::Max => TirExpr::Binary { op: BinaryOp::Max, lhs: Box::new(loaded), rhs: Box::new(reduced.value) },
                    ReduceKind::Min => TirExpr::Binary { op: BinaryOp::Min, lhs: Box::new(loaded), rhs: Box::new(reduced.value) },
                };
                let identity = reduce_identity(*kind, output.dtype())?;
                let init = output.store(spatial_indices.clone(), identity);
                let block = Block {
                    name: tensor.name().to_string(),
                    iter_vars,
                    body: Box::new(output.store(spatial_indices, combined)),
                    init: Some(Box::new(init)),
                    alloc_buffers: Vec::new(),
                };
                (block, reduced.prelude)
            }
            // 其他情况是逐元素计算。body 内部如果出现 Reduce，lower_expr 会把它物化成临时 buffer 和独立的 block。
            body => {
                let lowered = self.lower_expr(body, &compute.spatial_axes, tensor.name())?;
                let indices: Vec<TirExpr> = compute.spatial_axes.iter().map(|iter_var| TirExpr::Var(iter_var.var.id)).collect();
                let block = Block {
                    name: tensor.name().to_string(),
                    iter_vars: compute.spatial_axes.clone(),
                    body: Box::new(output.store(indices, lowered.value)),
                    init: None,
                    alloc_buffers: Vec::new(),
                };
                (block, lowered.prelude)
            }
        };

        Ok(prepend(prelude, wrap_block(block)))
    }

    fn lower_expr(&mut self, expr: &Expr, spatial_axes: &[IterVar], stage_name: &str) -> Result<LoweredExpr> {
        match expr {
            Expr::IntImm { dtype, value } => Ok(LoweredExpr::new(TirExpr::IntImm { dtype: *dtype, value: *value })),
            Expr::FloatImm { dtype, value } => Ok(LoweredExpr::new(TirExpr::FloatImm { dtype: *dtype, value: *value })),
            Expr::Index(value) => Ok(LoweredExpr::new(TirExpr::Index(*value))),
            Expr::BoolImm(value) => Ok(LoweredExpr::new(TirExpr::BoolImm(*value))),
            Expr::Var { id, .. } => Ok(LoweredExpr::new(TirExpr::Var(*id))),
            Expr::Load { tensor, indices } => {
                let buffer = self.buffers.get(&tensor.id()).cloned().ok_or_else(|| Error::UnknownTensor(tensor.name().to_string()))?;
                if indices.len() != tensor.shape().len() {
                    return Err(Error::IndexCountMismatch {
                        tensor: tensor.name().to_string(),
                        expected: tensor.shape().len(),
                        got: indices.len(),
                    });
                }
                let mut prelude = Vec::new();
                let mut lowered_indices = Vec::with_capacity(indices.len());
                for index in indices {
                    let lowered = self.lower_expr(index, spatial_axes, stage_name)?;
                    prelude.extend(lowered.prelude);
                    lowered_indices.push(lowered.value);
                }
                Ok(LoweredExpr { value: TirExpr::BufferLoad { buffer: buffer.id, indices: lowered_indices }, prelude })
            }
            Expr::Binary { op, lhs, rhs } => {
                let lhs = self.lower_expr(lhs, spatial_axes, stage_name)?;
                let rhs = self.lower_expr(rhs, spatial_axes, stage_name)?;
                let mut prelude = lhs.prelude;
                prelude.extend(rhs.prelude);
                Ok(LoweredExpr { value: TirExpr::Binary { op: *op, lhs: Box::new(lhs.value), rhs: Box::new(rhs.value) }, prelude })
            }
            Expr::Unary { op, value } => {
                let value = self.lower_expr(value, spatial_axes, stage_name)?;
                Ok(LoweredExpr { value: TirExpr::Unary { op: *op, value: Box::new(value.value) }, prelude: value.prelude })
            }
            Expr::Cmp { op, lhs, rhs } => {
                let lhs = self.lower_expr(lhs, spatial_axes, stage_name)?;
                let rhs = self.lower_expr(rhs, spatial_axes, stage_name)?;
                let mut prelude = lhs.prelude;
                prelude.extend(rhs.prelude);
                Ok(LoweredExpr { value: TirExpr::Cmp { op: *op, lhs: Box::new(lhs.value), rhs: Box::new(rhs.value) }, prelude })
            }
            Expr::Select { cond, true_value, false_value } => {
                let cond = self.lower_expr(cond, spatial_axes, stage_name)?;
                let true_value = self.lower_expr(true_value, spatial_axes, stage_name)?;
                let false_value = self.lower_expr(false_value, spatial_axes, stage_name)?;
                let mut prelude = cond.prelude;
                prelude.extend(true_value.prelude);
                prelude.extend(false_value.prelude);
                Ok(LoweredExpr {
                    value: TirExpr::Select {
                        cond: Box::new(cond.value),
                        true_value: Box::new(true_value.value),
                        false_value: Box::new(false_value.value),
                    },
                    prelude,
                })
            }
            Expr::Cast { dtype, value } => {
                let value = self.lower_expr(value, spatial_axes, stage_name)?;
                Ok(LoweredExpr { value: TirExpr::Cast { dtype: *dtype, value: Box::new(value.value) }, prelude: value.prelude })
            }
            Expr::Reduce { kind, value, axis } => {
                if axis.iter_type != IterType::Reduce {
                    return Err(Error::InvalidReduceAxis(axis.var.name.clone()));
                }
                if spatial_axes.iter().any(|spatial| spatial.var.id == axis.var.id) {
                    return Err(Error::InvalidReduceAxis(axis.var.name.clone()));
                }
                if !value.collect_reduce_axes().is_empty() {
                    return Err(Error::Unsupported("nested reduction is not supported".to_string()));
                }

                let dtype = value.dtype()?;
                let name = self.unique_temp_name(stage_name);
                let shape: Vec<usize> = spatial_axes.iter().map(|axis| axis.len).collect();
                let temp = Buffer::new(name.clone(), shape, dtype);
                self.alloc_buffers.push(temp.clone());

                let reduced = self.lower_expr(value, spatial_axes, &name)?;
                let mut iter_vars = spatial_axes.to_vec();
                iter_vars.push(axis.clone());
                let indices: Vec<TirExpr> = spatial_axes.iter().map(|axis| TirExpr::Var(axis.var.id)).collect();

                let loaded = temp.load(indices.clone());
                let combined = match kind {
                    ReduceKind::Sum => TirExpr::Binary { op: BinaryOp::Add, lhs: Box::new(loaded), rhs: Box::new(reduced.value) },
                    ReduceKind::Max => TirExpr::Binary { op: BinaryOp::Max, lhs: Box::new(loaded), rhs: Box::new(reduced.value) },
                    ReduceKind::Min => TirExpr::Binary { op: BinaryOp::Min, lhs: Box::new(loaded), rhs: Box::new(reduced.value) },
                };
                let identity = reduce_identity(*kind, dtype)?;
                let init = temp.store(indices.clone(), identity);
                let block = Block {
                    name,
                    iter_vars,
                    body: Box::new(temp.store(indices, combined)),
                    init: Some(Box::new(init)),
                    alloc_buffers: Vec::new(),
                };

                let mut prelude = reduced.prelude;
                prelude.push(wrap_block(block));
                let value = temp.load(spatial_axes.iter().map(|axis| TirExpr::Var(axis.var.id)));
                Ok(LoweredExpr { value, prelude })
            }
        }
    }

    fn unique_temp_name(&mut self, base: &str) -> String {
        loop {
            let name = format!("{base}_reduce{}", self.temp_count);
            self.temp_count += 1;
            if self.used_names.insert(name.clone()) {
                return name;
            }
        }
    }
}

/// lower_expr 的结果。
///
/// `value` 可以直接嵌入上层的 TIR Expr；`prelude` 是必须先执行的语句。
/// Reduce 就是通过 prelude 物化成一个临时 buffer 和独立 block，再把 buffer load 作为 value 返回。
struct LoweredExpr {
    value: TirExpr,
    prelude: Vec<Stmt>,
}

impl LoweredExpr {
    fn new(value: TirExpr) -> Self {
        Self { value, prelude: Vec::new() }
    }
}

fn prepend(mut prelude: Vec<Stmt>, stmt: Stmt) -> Stmt {
    if prelude.is_empty() {
        stmt
    } else {
        prelude.push(stmt);
        Stmt::Seq(prelude)
    }
}

fn wrap_block(block: Block) -> Stmt {
    let loop_data: Vec<(Var, usize)> = block
        .iter_vars
        .iter()
        .map(|iter_var| {
            let var = Var::new(format!("{}_loop", iter_var.var.name), iter_var.var.dtype);
            (var, iter_var.len)
        })
        .collect();
    let iter_values: Vec<TirExpr> = loop_data.iter().map(|(var, _)| TirExpr::Var(var.id)).collect();

    let mut stmt = Stmt::Block(BlockStmt { iter_values, predicate: TirExpr::BoolImm(true), block: Box::new(block) });
    for (var, len) in loop_data.into_iter().rev() {
        stmt = Stmt::For(ForStmt { kind: ForKind::Serial, var, len, body: Box::new(stmt) });
    }
    stmt
}

fn reduce_identity(kind: ReduceKind, dtype: DataType) -> Result<TirExpr> {
    match kind {
        ReduceKind::Sum => match dtype {
            DataType::Int32 => Ok(TirExpr::IntImm { dtype: IntDType::I32, value: 0 }),
            DataType::Int64 => Ok(TirExpr::IntImm { dtype: IntDType::I64, value: 0 }),
            DataType::Index => Ok(TirExpr::Index(0)),
            DataType::Float32 => Ok(TirExpr::FloatImm { dtype: FloatDType::F32, value: 0.0 }),
            _ => Err(Error::Unsupported(format!("reduce sum identity for dtype {dtype}"))),
        },
        ReduceKind::Max => match dtype {
            DataType::Int32 => Ok(TirExpr::IntImm { dtype: IntDType::I32, value: i32::MIN as i64 }),
            DataType::Int64 => Ok(TirExpr::IntImm { dtype: IntDType::I64, value: i64::MIN }),
            DataType::Index => Ok(TirExpr::Index(0)),
            DataType::Float32 => Ok(TirExpr::FloatImm { dtype: FloatDType::F32, value: f64::NEG_INFINITY }),
            _ => Err(Error::Unsupported(format!("reduce max identity for dtype {dtype}"))),
        },
        ReduceKind::Min => match dtype {
            DataType::Int32 => Ok(TirExpr::IntImm { dtype: IntDType::I32, value: i32::MAX as i64 }),
            DataType::Int64 => Ok(TirExpr::IntImm { dtype: IntDType::I64, value: i64::MAX }),
            DataType::Index => Ok(TirExpr::Index(i64::MAX as usize)),
            DataType::Float32 => Ok(TirExpr::FloatImm { dtype: FloatDType::F32, value: f64::INFINITY }),
            _ => Err(Error::Unsupported(format!("reduce min identity for dtype {dtype}"))),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::te::{compute, max, placeholder, reduce_axis, sum};
    use crate::ir::tir::Schedule as TirSchedule;
    use crate::ir::{FloatUnaryOp, UnaryOp};

    fn gemm() -> (Tensor, Tensor, Tensor) {
        let a = placeholder(vec![4, 4], DataType::Float32, "A").unwrap();
        let b = placeholder(vec![4, 4], DataType::Float32, "B").unwrap();
        let k = reduce_axis("k", 4);
        let c = compute(vec![4, 4], "C", |axes| sum(a.at([&axes[0], &k.var]) * b.at([&k.var, &axes[1]]), k.clone())).unwrap();
        (a, b, c)
    }

    #[test]
    fn lowers_elementwise() {
        let a = placeholder(vec![4, 4], DataType::Float32, "A").unwrap();
        let b = placeholder(vec![4, 4], DataType::Float32, "B").unwrap();
        let c = compute(vec![4, 4], "C", |axes| a.at([&axes[0], &axes[1]]) + b.at([&axes[0], &axes[1]])).unwrap();

        let func = lower(&c).unwrap();
        assert_eq!(func.params.len(), 3);
        let text = func.to_string();
        assert!(text.contains("with T.block(\"C\")"), "{text}");
        assert!(text.contains("for i"), "{text}");
        assert!(TirSchedule::new(func).is_ok());
    }

    #[test]
    fn lowers_float_unary() {
        let a = placeholder(vec![4], DataType::Float32, "A").unwrap();
        let c = compute(vec![4], "C", |axes| Expr::Unary { op: UnaryOp::Float(FloatUnaryOp::Relu), value: Box::new(a.at([&axes[0]])) })
            .unwrap();

        let func = lower(&c).unwrap();
        let text = func.to_string();
        assert!(text.contains("T.relu("), "{text}");
        assert!(crate::runtime::compile::c::generate_c(&func).is_ok());
        assert!(crate::runtime::compile::rust::generate_rust(&func).is_ok());
    }

    #[test]
    fn lowers_gemm() {
        let (_, _, c) = gemm();
        let func = lower(&c).unwrap();
        assert_eq!(func.params.len(), 3);

        let schedule = TirSchedule::new(func.clone()).unwrap();
        let block = schedule.get_block("C").unwrap();
        let loops = schedule.get_loops(&block).unwrap();
        assert_eq!(loops.len(), 3);

        let text = func.to_string();
        assert!(text.contains("with T.init():"), "{text}");
        assert!(text.contains("T.axis.reduce"), "{text}");
        assert!(text.contains("C[iter0, iter1] ="), "{text}");
        assert!(!text.contains("C[iter0, iter1, k]"), "{text}");
        assert!(crate::runtime::compile::c::generate_c(&func).is_ok());
        assert!(crate::runtime::compile::rust::generate_rust(&func).is_ok());
    }

    #[test]
    fn lowers_intermediate_buffer() {
        let (_, _, c) = gemm();
        let d = compute(vec![4, 4], "D", |axes| c.at([&axes[0], &axes[1]]) * 2.0f32).unwrap();

        let func = lower(&d).unwrap();
        assert_eq!(func.params.len(), 3);
        let text = func.to_string();
        assert!(text.contains("with T.block(\"root\")"), "{text}");
        assert!(text.contains("with T.block(\"C\")"), "{text}");
        assert!(crate::runtime::compile::c::generate_c(&func).is_ok());
        assert!(crate::runtime::compile::rust::generate_rust(&func).is_ok());
        assert!(TirSchedule::new(func).is_ok());
    }

    #[test]
    fn rejects_placeholder_output() {
        let a = placeholder(vec![4, 4], DataType::Float32, "A").unwrap();
        assert!(matches!(lower(&a), Err(Error::Unsupported(_))));
    }

    #[test]
    fn rejects_wrong_index_count() {
        let a = placeholder(vec![4, 4], DataType::Float32, "A").unwrap();
        let c = compute(vec![4, 4], "C", |axes| a.at([&axes[0]]) + 1.0f32).unwrap();
        assert!(matches!(lower(&c), Err(Error::IndexCountMismatch { .. })));
    }

    #[test]
    fn lowers_reduce_inside_expression() {
        let a = placeholder(vec![4, 4], DataType::Float32, "A").unwrap();
        let k = reduce_axis("k", 4);
        let c = compute(vec![4], "C", |axes| sum(a.at([&axes[0], &k.var]), k.clone()) + 1.0f32).unwrap();

        let func = lower(&c).unwrap();
        assert_eq!(func.params.len(), 2);
        let text = func.to_string();
        assert!(text.contains("with T.block(\"root\")"), "{text}");
        assert!(text.contains("with T.block(\"C_reduce0\")"), "{text}");
        assert!(text.contains("with T.block(\"C\")"), "{text}");

        let schedule = TirSchedule::new(func.clone()).unwrap();
        let block = schedule.get_block("C").unwrap();
        assert_eq!(schedule.get_loops(&block).unwrap().len(), 1);
        let reduce_block = schedule.get_block("C_reduce0").unwrap();
        assert_eq!(schedule.get_loops(&reduce_block).unwrap().len(), 2);

        assert!(crate::runtime::compile::c::generate_c(&func).is_ok());
        assert!(crate::runtime::compile::rust::generate_rust(&func).is_ok());
    }

    #[test]
    fn lowers_multiple_reductions() {
        let a = placeholder(vec![4, 4], DataType::Float32, "A").unwrap();
        let k1 = reduce_axis("k1", 4);
        let k2 = reduce_axis("k2", 4);
        let c =
            compute(vec![4], "C", |axes| sum(a.at([&axes[0], &k1.var]), k1.clone()) + sum(a.at([&axes[0], &k2.var]), k2.clone())).unwrap();

        let func = lower(&c).unwrap();
        let text = func.to_string();
        assert!(text.contains("with T.block(\"C_reduce0\")"), "{text}");
        assert!(text.contains("with T.block(\"C_reduce1\")"), "{text}");
        assert!(crate::runtime::compile::c::generate_c(&func).is_ok());
        assert!(crate::runtime::compile::rust::generate_rust(&func).is_ok());
    }

    #[test]
    fn lowers_max_reduction_inside_expression() {
        let a = placeholder(vec![4, 4], DataType::Float32, "A").unwrap();
        let k = reduce_axis("k", 4);
        let c = compute(vec![4], "C", |axes| max(a.at([&axes[0], &k.var]), k.clone()) - 1.0f32).unwrap();

        let func = lower(&c).unwrap();
        let text = func.to_string();
        assert!(text.contains("with T.block(\"C_reduce0\")"), "{text}");
        assert!(crate::runtime::compile::c::generate_c(&func).is_ok());
        assert!(crate::runtime::compile::rust::generate_rust(&func).is_ok());
    }

    #[test]
    fn rejects_nested_reduction() {
        let a = placeholder(vec![4, 4], DataType::Float32, "A").unwrap();
        let k1 = reduce_axis("k1", 4);
        let k2 = reduce_axis("k2", 4);
        let c = compute(vec![4], "C", |axes| sum(sum(a.at([&axes[0], &k1.var]), k1.clone()), k2.clone())).unwrap();
        assert!(matches!(lower(&c), Err(Error::Unsupported(_))));
    }
}
