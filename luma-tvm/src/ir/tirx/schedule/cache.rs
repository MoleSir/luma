use super::arena::NodeId;
use super::{BlockRef, LoopRef, Schedule, arena};
use crate::ir::tirx::{Buffer, BufferKind, Error, Expr, ForBind, ForKind, IterType, IterVar, Result, Var};
use crate::ir::{BinaryOp, UnaryOp, VarType};
use std::collections::HashMap;

#[derive(Clone)]
pub(super) struct CacheInfo {
    cache: Buffer,
    source: Buffer,
    consumer: NodeId,
}

struct CachePlan {
    iter_values: Vec<Expr>,
    axes: Vec<(Var, usize)>,
}

#[derive(Clone, Copy)]
struct LoopScope {
    index: usize,
    len: usize,
    kind: ForKind,
}

#[derive(Default)]
struct Affine {
    constant: i64,
    coeffs: HashMap<Var, i64>,
}

impl Schedule {
    fn loop_chain(&self, block: NodeId) -> Result<(NodeId, Vec<NodeId>)> {
        let mut chain = Vec::new();
        let mut current = block;
        while let Some(parent) = self.graph.node(current).and_then(|node| node.parent()) {
            match self.graph.node(parent).map(|node| node.stmt()) {
                Some(arena::Stmt::For(_)) => {
                    chain.push(parent);
                    current = parent;
                }
                _ => break,
            }
        }
        chain.reverse();
        Ok((chain.first().copied().unwrap_or(block), chain))
    }

    fn insert_chain_before_loop_body(&mut self, chain_top: NodeId, lop: &LoopRef) -> Result<()> {
        let target_body = self.as_for(lop.id)?.body;

        if matches!(self.graph.node(target_body).map(|node| node.stmt()), Some(arena::Stmt::Seq(_))) {
            {
                let node =
                    self.graph.node_mut(target_body).ok_or_else(|| Error::MalformedIr(format!("target body {target_body} is missing")))?;
                let arena::Stmt::Seq(children) = &mut node.stmt else {
                    unreachable!("target body was checked to be a Seq");
                };
                children.insert(0, chain_top);
            }
            self.graph.set_parent(chain_top, Some(target_body))?;
        } else {
            let seq = self.graph.alloc_node(arena::Stmt::Seq(vec![chain_top, target_body]));
            self.graph.set_parent(chain_top, Some(seq))?;
            self.graph.set_parent(target_body, Some(seq))?;
            self.graph.set_parent(seq, Some(lop.id))?;

            let target = self.graph.node_mut(lop.id).ok_or_else(|| Error::MalformedIr(format!("loop {lop:?} is missing")))?;
            let arena::Stmt::For(for_) = &mut target.stmt else {
                return Err(Error::MalformedIr(format!("node {} is not a loop", lop.id)));
            };
            for_.body = seq;
        }
        Ok(())
    }

    fn infer_cache_plan(&self, lop: &LoopRef, info: &CacheInfo) -> Result<Option<CachePlan>> {
        let consumer_loops = self.graph.for_ancestors(info.consumer);
        let Some(target_index) = consumer_loops.iter().position(|loop_ref| loop_ref.id == lop.id) else {
            return Ok(None);
        };

        let consumer = self.as_block_stmt(info.consumer)?;
        let source = &info.source;
        let rank = source.shape().rank();

        let mut loads = Vec::new();
        collect_buffer_loads(&self.graph, consumer.block.body, &info.cache, &mut loads);
        if let Some(init) = consumer.block.init {
            collect_buffer_loads(&self.graph, init, &info.cache, &mut loads);
        }
        let Some(indices) = loads.first() else {
            return Ok(None);
        };
        if loads.len() != 1 || indices.len() != rank {
            return Ok(None);
        }

        let mut subst = HashMap::new();
        for (iter, value) in consumer.block.iter_vars.iter().zip(&consumer.iter_values) {
            subst.insert(iter.var.clone(), value.clone());
        }
        let indices: Vec<Expr> = indices.iter().map(|expr| expr.substitute(&subst)).collect();

        let mut scopes = HashMap::new();
        for (index, loop_ref) in consumer_loops.iter().enumerate() {
            let for_ = self.as_for(loop_ref.id)?;
            scopes.insert(for_.var.clone(), LoopScope { index, len: for_.len, kind: for_.kind });
        }

        let mut axis_vars: HashMap<Var, Var> = HashMap::new();
        let mut axis_dimension: HashMap<Var, usize> = HashMap::new();
        let mut axes: Vec<(Var, usize)> = Vec::new();
        let mut iter_values = Vec::with_capacity(rank);

        for (dim_index, index) in indices.iter().enumerate() {
            let Some(affine) = decompose_affine(index) else {
                return Ok(None);
            };

            let mut terms: Vec<(Var, i64)> = affine.coeffs.into_iter().filter(|(_, coeff)| *coeff != 0).collect();
            terms.sort_by_key(|(var, _)| scopes.get(var).map(|scope| scope.index).unwrap_or(usize::MAX));
            let mut dim_axis_count = 0;

            let mut expr_terms = Vec::new();
            if affine.constant != 0 {
                let Ok(constant) = i32::try_from(affine.constant) else {
                    return Ok(None);
                };
                expr_terms.push(Expr::int32(constant as i64));
            }

            for (var, coeff) in terms {
                let Some(scope) = scopes.get(&var) else {
                    return Ok(None);
                };
                let is_axis = scope.index > target_index
                    || (scope.index < target_index
                        && matches!(scope.kind, ForKind::Bind(ForBind::ThreadIdxX | ForBind::ThreadIdxY | ForBind::ThreadIdxZ)));
                let Ok(coeff) = i32::try_from(coeff) else {
                    return Ok(None);
                };

                let term = if is_axis {
                    dim_axis_count += 1;
                    if dim_axis_count > 1 || axis_dimension.insert(var.clone(), dim_index).is_some_and(|dim| dim != dim_index) {
                        return Ok(None);
                    }
                    let (axis, is_new) = match axis_vars.get(&var) {
                        Some(axis) => (axis.clone(), false),
                        None => {
                            let axis = Var::new(format!("ax{}", axis_vars.len()), VarType::Index);
                            axis_vars.insert(var, axis.clone());
                            (axis, true)
                        }
                    };
                    if is_new {
                        axes.push((axis.clone(), scope.len));
                    }
                    scaled_expr(axis.expr(), coeff)
                } else {
                    scaled_expr(Expr::Var(var), coeff)
                };
                let Some(term) = term else {
                    return Ok(None);
                };
                expr_terms.push(term);
            }

            iter_values.push(sum_exprs(expr_terms));
        }

        Ok(Some(CachePlan { iter_values, axes }))
    }

    fn apply_cache_plan(&mut self, block: &BlockRef, lop: &LoopRef, plan: CachePlan) -> Result<()> {
        let CachePlan { iter_values, axes } = plan;
        let (chain_top, old_loops) = self.loop_chain(block.id)?;
        if self.graph.is_strict_ancestor(chain_top, lop.id) {
            return Err(Error::InvalidComputeAt(block.name.to_string(), "target loop is inside the block".to_string()));
        }
        self.graph.detach(chain_top)?;
        for old_loop in old_loops {
            self.graph.tombstone(old_loop);
        }

        {
            let node = self.graph.node_mut(block.id).ok_or_else(|| Error::MalformedIr(format!("node {} is missing", block.id)))?;
            let arena::Stmt::Block(block_stmt) = &mut node.stmt else {
                return Err(Error::MalformedIr(format!("node {} is not a block statement", block.id)));
            };
            block_stmt.iter_values = iter_values;
        }

        let mut chain = block.id;
        for (var, len) in axes.iter().rev() {
            let for_ =
                self.graph
                    .alloc_node(arena::Stmt::For(arena::ForStmt { kind: ForKind::Serial, var: var.clone(), len: *len, body: chain }));
            self.graph.set_parent(chain, Some(for_))?;
            chain = for_;
        }

        self.insert_chain_before_loop_body(chain, lop)?;
        self.debug_verify();
        Ok(())
    }

    pub fn compute_at(&mut self, block: &BlockRef, lop: &LoopRef) -> Result<()> {
        let loops = self.get_loops(block)?;

        // The block is already inside the target loop: compute_at is a no-op.
        if loops.iter().any(|ancestor| ancestor.id == lop.id) {
            self.debug_verify();
            return Ok(());
        }

        // Cache blocks get a region-aware rewrite when the consumer is known.
        if let Some(info) = self.cache_info.get(&block.id).cloned()
            && let Some(plan) = self.infer_cache_plan(lop, &info)?
        {
            return self.apply_cache_plan(block, lop, plan);
        }

        let (chain_top, _) = self.loop_chain(block.id)?;
        if self.graph.is_strict_ancestor(chain_top, lop.id) {
            return Err(Error::InvalidComputeAt(block.name.to_string(), "target loop is inside the block".to_string()));
        }

        self.graph.detach(chain_top)?;
        self.insert_chain_before_loop_body(chain_top, lop)?;
        self.debug_verify();
        Ok(())
    }
}

impl Schedule {
    /// Cache the `read_index`-th buffer read by `block` into a new buffer.
    ///
    /// The copy block is created at the root scope; use [`Schedule::compute_at`]
    /// to move it under a specific loop. Loads of the source buffer in
    /// `block` are rewritten to read from the cache.
    pub fn cache_read(&mut self, block: &BlockRef, read_index: usize, kind: BufferKind) -> Result<BlockRef> {
        if kind == BufferKind::Param {
            return Err(Error::Unsupported("cache_read requires a Local or Shared cache".to_string()));
        }

        let reads = self.block_reads(block)?;
        let source = reads.get(read_index).cloned().ok_or_else(|| Error::CacheReadIndexOutOfRange {
            block: block.name.to_string(),
            index: read_index,
            reads: reads.len(),
        })?;
        if self.block_written_data(block)?.contains(&source.data_ptr()) {
            return Err(Error::Unsupported(format!(
                "cache_read source `{}` aliases storage written by block `{}`",
                source.name, block.name
            )));
        }
        let cache_name = format!("{}_{}", source.name, kind);
        if self.get_block(cache_name.as_str()).is_ok() {
            return Err(Error::DuplicateBlockName(cache_name));
        }

        let cache = Buffer::new(cache_name.clone(), source.shape().clone(), source.dtype(), kind);

        let dims = source.shape().dims().to_vec();
        let iter_vars: Vec<IterVar> = dims
            .iter()
            .enumerate()
            .map(|(index, &len)| IterVar { var: Var::new(format!("v{index}"), VarType::Index), len, iter_type: IterType::Spatial })
            .collect();
        let loop_vars: Vec<Var> = dims.iter().enumerate().map(|(index, _)| Var::new(format!("ax{index}"), VarType::Index)).collect();

        let indices: Vec<Expr> = iter_vars.iter().map(|iter| iter.var.expr()).collect();
        let value = Expr::BufferLoad { buffer: source.clone(), indices: indices.clone() };
        let store = self.graph.alloc_node(arena::Stmt::Store(arena::StoreStmt { buffer: cache.clone(), indices, value }));

        let cache_block = arena::Block { name: cache_name.clone(), iter_vars, body: store, init: None, alloc_buffers: vec![] };
        let block_stmt = arena::Stmt::Block(arena::BlockStmt {
            iter_values: loop_vars.iter().map(Var::expr).collect(),
            predicate: Expr::BoolImm(true),
            block: cache_block,
        });
        let block_node = self.graph.alloc_node(block_stmt);
        self.graph.set_parent(store, Some(block_node))?;

        // Build the copy loop nest from the innermost axis outwards.
        let mut chain = block_node;
        for (var, len) in loop_vars.iter().zip(dims.iter()).rev() {
            let for_ =
                self.graph
                    .alloc_node(arena::Stmt::For(arena::ForStmt { kind: ForKind::Serial, var: var.clone(), len: *len, body: chain }));
            self.graph.set_parent(chain, Some(for_))?;
            chain = for_;
        }

        // Insert the copy chain before the existing function body.
        let old_root = self.graph.root;
        let new_root = self.graph.alloc_node(arena::Stmt::Seq(vec![chain, old_root]));
        self.graph.set_parent(chain, Some(new_root))?;
        self.graph.set_parent(old_root, Some(new_root))?;
        self.graph.root = new_root;

        // The consumer now reads the cache instead of the original buffer.
        self.graph.replace_buffer_loads(block.id, &source, &cache)?;
        self.cache_info.insert(block_node, CacheInfo { cache, source, consumer: block.id });

        self.debug_verify();
        Ok(BlockRef::new(block_node, cache_name))
    }
}

fn collect_buffer_loads(graph: &arena::Graph, id: NodeId, buffer: &Buffer, loads: &mut Vec<Vec<Expr>>) {
    let Some(node) = graph.node(id) else {
        return;
    };
    match node.stmt() {
        arena::Stmt::Seq(children) => {
            for child in children {
                collect_buffer_loads(graph, *child, buffer, loads);
            }
        }
        arena::Stmt::For(for_) => collect_buffer_loads(graph, for_.body, buffer, loads),
        arena::Stmt::Block(block) => {
            for value in &block.iter_values {
                collect_expr_buffer_loads(value, buffer, loads);
            }
            collect_expr_buffer_loads(&block.predicate, buffer, loads);
            collect_buffer_loads(graph, block.block.body, buffer, loads);
            if let Some(init) = block.block.init {
                collect_buffer_loads(graph, init, buffer, loads);
            }
        }
        arena::Stmt::Store(store) => {
            for index in &store.indices {
                collect_expr_buffer_loads(index, buffer, loads);
            }
            collect_expr_buffer_loads(&store.value, buffer, loads);
        }
        arena::Stmt::Evaluate(expr) => collect_expr_buffer_loads(expr, buffer, loads),
    }
}

fn collect_expr_buffer_loads(expr: &Expr, buffer: &Buffer, loads: &mut Vec<Vec<Expr>>) {
    match expr {
        Expr::BufferLoad { buffer: loaded, indices } => {
            if loaded == buffer {
                loads.push(indices.clone());
            }
            for index in indices {
                collect_expr_buffer_loads(index, buffer, loads);
            }
        }
        Expr::Binary { lhs, rhs, .. } => {
            collect_expr_buffer_loads(lhs, buffer, loads);
            collect_expr_buffer_loads(rhs, buffer, loads);
        }
        Expr::Unary { value, .. } => collect_expr_buffer_loads(value, buffer, loads),
        Expr::Cmp { lhs, rhs, .. } => {
            collect_expr_buffer_loads(lhs, buffer, loads);
            collect_expr_buffer_loads(rhs, buffer, loads);
        }
        Expr::Select { cond, true_value, false_value } => {
            collect_expr_buffer_loads(cond, buffer, loads);
            collect_expr_buffer_loads(true_value, buffer, loads);
            collect_expr_buffer_loads(false_value, buffer, loads);
        }
        Expr::Cast { value, .. } => collect_expr_buffer_loads(value, buffer, loads),
        Expr::IntImm { .. } | Expr::FloatImm { .. } | Expr::Index(_) | Expr::BoolImm(_) | Expr::Var(_) => {}
    }
}

fn decompose_affine(expr: &Expr) -> Option<Affine> {
    match expr {
        Expr::IntImm { value, .. } => Some(Affine { constant: *value, coeffs: HashMap::new() }),
        Expr::Index(value) => Some(Affine { constant: i64::try_from(*value).ok()?, coeffs: HashMap::new() }),
        Expr::Var(id) => Some(Affine { constant: 0, coeffs: HashMap::from([(id.clone(), 1)]) }),
        Expr::Binary { op, lhs, rhs } => match op {
            BinaryOp::Add => affine_add(decompose_affine(lhs)?, decompose_affine(rhs)?, 1),
            BinaryOp::Sub => affine_add(decompose_affine(lhs)?, decompose_affine(rhs)?, -1),
            BinaryOp::Mul => {
                let lhs = decompose_affine(lhs)?;
                let rhs = decompose_affine(rhs)?;
                if lhs.coeffs.is_empty() {
                    affine_scale(rhs, lhs.constant)
                } else if rhs.coeffs.is_empty() {
                    affine_scale(lhs, rhs.constant)
                } else {
                    None
                }
            }
            _ => None,
        },
        Expr::Unary { op: UnaryOp::Neg, value } => affine_scale(decompose_affine(value)?, -1),
        Expr::Cast { value, .. } => decompose_affine(value),
        _ => None,
    }
}

fn affine_add(mut lhs: Affine, rhs: Affine, rhs_scale: i64) -> Option<Affine> {
    lhs.constant = lhs.constant.checked_add(rhs.constant.checked_mul(rhs_scale)?)?;
    for (var, coeff) in rhs.coeffs {
        let value = coeff.checked_mul(rhs_scale)?;
        let entry = lhs.coeffs.entry(var).or_insert(0);
        *entry = entry.checked_add(value)?;
    }
    lhs.coeffs.retain(|_, coeff| *coeff != 0);
    Some(lhs)
}

fn affine_scale(mut affine: Affine, scale: i64) -> Option<Affine> {
    affine.constant = affine.constant.checked_mul(scale)?;
    for coeff in affine.coeffs.values_mut() {
        *coeff = coeff.checked_mul(scale)?;
    }
    affine.coeffs.retain(|_, coeff| *coeff != 0);
    Some(affine)
}

fn scaled_expr(expr: Expr, coeff: i32) -> Option<Expr> {
    match coeff {
        1 => Some(expr),
        0 => None,
        coeff => Some(expr * coeff),
    }
}

fn sum_exprs(mut terms: Vec<Expr>) -> Expr {
    if terms.is_empty() {
        return Expr::int32(0);
    }
    let first = terms.remove(0);
    terms.into_iter().fold(first, |lhs, rhs| lhs + rhs)
}
