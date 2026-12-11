use std::collections::{HashMap, HashSet};
#[cfg(test)]
mod tests;
use crate::ir::tirx::{
    Buffer, BufferDataPtr, Error, ForKind, Function, Param, Result, Var,
    arena::{Node, NodeId},
};
use crate::ir::tirx::{BufferKind, Expr, ForBind, IterType, IterVar, expr};
use crate::ir::{AttrValue, BinaryOp, UnaryOp, VarType};
pub mod arena;
mod auto;
pub use auto::*;
mod handle;
pub use handle::*;
mod verify;

// =============================================================================
// Schedule
// =============================================================================

#[derive(Clone)]
struct CacheInfo {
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

pub struct Schedule {
    name: String,
    params: Vec<Param>,
    attrs: HashMap<String, AttrValue>,
    graph: arena::Graph,
    buffers: HashSet<Buffer>,
    cache_info: HashMap<NodeId, CacheInfo>,
}

impl Schedule {
    pub fn new(func: Function) -> Result<Self> {
        let Function { name, params, buffers, attrs, body } = func;

        // 将 tirx::Stmt 的 AST 转为 schdule 的图结构，方便修改
        let graph = arena::Graph::from_tirx(body)?;
        let schedule = Self { name, params, attrs, graph, buffers, cache_info: HashMap::new() };
        schedule.verify()?;
        Ok(schedule)
    }

    pub fn function(self) -> Result<Function> {
        self.verify()?;
        let body = self.graph.to_tirx()?;
        Ok(Function { name: self.name.clone(), params: self.params.clone(), attrs: self.attrs.clone(), buffers: self.buffers, body })
    }
}

impl Schedule {
    pub fn get_block(&self, name: impl Into<std::sync::Arc<str>>) -> Result<BlockRef> {
        // 根据 name 找到 node
        let name = name.into();
        let id = self.graph.find_block(name.as_ref())?;
        Ok(BlockRef::new(id, name))
    }

    /// All block statements in pre-order (the root block, then its children).
    pub fn blocks(&self) -> Vec<BlockRef> {
        let mut blocks = Vec::new();
        self.collect_blocks(self.graph.root, &mut blocks);
        blocks
    }

    fn collect_blocks(&self, id: NodeId, blocks: &mut Vec<BlockRef>) {
        let Some(node) = self.graph.node(id) else {
            return;
        };

        match node.stmt() {
            arena::Stmt::Block(block_stmt) => {
                blocks.push(BlockRef::new(id, block_stmt.block.name.clone()));
                self.collect_blocks(block_stmt.block.body, blocks);
                if let Some(init) = block_stmt.block.init {
                    self.collect_blocks(init, blocks);
                }
            }
            arena::Stmt::Seq(children) => {
                for child in children {
                    self.collect_blocks(*child, blocks);
                }
            }
            arena::Stmt::For(for_) => self.collect_blocks(for_.body, blocks),
            arena::Stmt::Store(_) | arena::Stmt::Evaluate(_) => {}
        }
    }

    pub fn get_loops(&self, block_ref: &BlockRef) -> Result<Vec<LoopRef>> {
        // 根据 ref 中的 id 找到 node
        let node = self.graph.node(block_ref.id).ok_or_else(|| Error::BlockNotFound(block_ref.name.to_string()))?;

        // node 类型必须是 BlockStmt
        if !matches!(node.stmt(), arena::Stmt::Block(_)) {
            Err(Error::MalformedIr(format!("node {} is not a block statement", block_ref.id)))?
        }

        // 取出这个 node 之前的所有 For 循环
        Ok(self.graph.for_ancestors(block_ref.id))
    }

    pub fn get_loops_n<const N: usize>(&self, block_ref: &BlockRef) -> Result<[LoopRef; N]> {
        let loops = self.get_loops(block_ref)?;
        loops.try_into().map_err(|loops: Vec<LoopRef>| {
            Error::MalformedIr(format!("expected {} loops, found {}", N, loops.len()))
        })
    }

    /// 输入 NodeId，取出对应的 ForStmt
    pub fn as_for(&self, id: arena::NodeId) -> Result<&arena::ForStmt> {
        match self.as_stmt(id)? {
            arena::Stmt::For(for_) => Ok(for_),
            _ => Err(Error::MalformedIr(format!("node {id} is not a loop"))),
        }
    }

    /// 输入 NodeId，取出 BlockStmt 里的 Block
    pub fn as_block(&self, id: arena::NodeId) -> Result<&arena::Block> {
        match self.as_stmt(id)? {
            arena::Stmt::Block(br) => Ok(&br.block),
            _ => Err(Error::MalformedIr(format!("node {id} is not a block statement"))),
        }
    }

    pub fn as_block_stmt(&self, id: arena::NodeId) -> Result<&arena::BlockStmt> {
        match self.as_stmt(id)? {
            arena::Stmt::Block(br) => Ok(br),
            _ => Err(Error::MalformedIr(format!("node {id} is not a block statement"))),
        }
    }

    pub fn as_store(&self, id: arena::NodeId) -> Result<&arena::StoreStmt> {
        match self.as_stmt(id)? {
            arena::Stmt::Store(store) => Ok(store),
            _ => Err(Error::MalformedIr(format!("node {id} is not a buffer store"))),
        }
    }

    fn as_stmt(&self, id: arena::NodeId) -> Result<&arena::Stmt> {
        self.graph.node(id).map(|node| node.stmt()).ok_or_else(|| Error::MalformedIr(format!("node {id} is missing")))
    }

    fn node(&self, id: arena::NodeId) -> Result<&Node> {
        self.graph.node(id).ok_or_else(|| Error::MalformedIr(format!("node {id} is missing")))
    }

    pub fn get_loop_extent(&self, lop: &LoopRef) -> Result<usize> {
        Ok(self.as_for(lop.id)?.len)
    }

    pub fn get_loop_kind(&self, lop: &LoopRef) -> Result<ForKind> {
        Ok(self.as_for(lop.id)?.kind)
    }

    pub fn get_loop_var(&self, lop: &LoopRef) -> Result<&Var> {
        Ok(&self.as_for(lop.id)?.var)
    }
}

impl Schedule {
    pub fn parallel(&mut self, lop: &LoopRef) -> Result<()> {
        self.set_loop_kind(lop, ForKind::Parallel)
    }

    pub fn vectorize(&mut self, lop: &LoopRef) -> Result<()> {
        self.set_loop_kind(lop, ForKind::Vectorized)
    }

    pub fn unroll(&mut self, lop: &LoopRef) -> Result<()> {
        self.set_loop_kind(lop, ForKind::Unrolled)
    }

    pub fn serial(&mut self, lop: &LoopRef) -> Result<()> {
        self.set_loop_kind(lop, ForKind::Serial)
    }

    pub fn bind(&mut self, lop: &LoopRef, kind: ForBind) -> Result<()> {
        self.set_loop_kind(lop, ForKind::Bind(kind))
    }

    fn set_loop_kind(&mut self, lop: &LoopRef, kind: ForKind) -> Result<()> {
        let node = self.graph.node_mut(lop.id).ok_or_else(|| Error::LoopNotFound(lop.var.name.to_string()))?;
        match &mut node.stmt {
            arena::Stmt::For(for_) => for_.kind = kind,
            _ => return Err(Error::MalformedIr(format!("node {} is not a loop", lop.id))),
        }
        self.debug_verify();
        Ok(())
    }
}

pub trait FactorsWithHolder<const N: usize> {
    fn into_factors(self, len: usize) -> Result<[usize; N]>;
}

impl Schedule {
    pub fn split<const N: usize, F: FactorsWithHolder<N>>(&mut self, loop_ref: &LoopRef, f: F) -> Result<[LoopRef; N]> {
        assert!(N > 1, "split_n requires N > 1, got {N}");
        let len = self.as_for(loop_ref.id)?.len;
        let factors = f.into_factors(len)?;

        let mut current = loop_ref.clone();
        let mut loops = Vec::with_capacity(N);

        for &factor in factors[1..].iter().rev() {
            let (outer, inner) = self.split_impl(&current, factor)?;
            loops.push(inner);
            current = outer;
        }

        loops.push(current);
        loops.reverse();

        Ok(loops.try_into().unwrap())
    }

    fn split_impl(&mut self, lop_ref: &LoopRef, factor: usize) -> Result<(LoopRef, LoopRef)> {
        if factor == 0 {
            return Err(Error::InvalidFactor(factor));
        }

        // 获取目标 lop 所使用的变量、迭代长度、之前的 body node 以及父 node
        let (var, len, old_body, parent) = {
            let lop = self.as_for(lop_ref.id)?;
            (lop.var.clone(), lop.len, lop.body, self.node(lop_ref.id)?.parent())
        };
        // 必须要求可以整除
        let divisible = len % factor == 0;
        if !divisible && !self.is_predicable(old_body)? {
            return Err(Error::Unsupported("split predication requires the loop body to consist of blocks".to_string()));
        }
        let outer_len = len.div_ceil(factor);

        // 生成 outer/inner 变量、替换后的新索引表达式
        let var0 = Var::new(format!("{}_0", var.name), var.vtype); // outer
        let var1 = Var::new(format!("{}_1", var.name), var.vtype); // inner
        // 用新的表达式替换原来的
        let index = &var0 * factor + &var1;
        let condition = expr::lt(index.clone(), len);

        // 替换 lop node 的后续结点的 var 变量
        self.graph.substitute(lop_ref.id, &HashMap::from([(var, index)]))?;
        if !divisible {
            self.add_predicate(old_body, &condition)?;
        }

        // 新树：outer(var0, div_ceil) -> inner(var1, factor) -> 旧 body
        let inner = self.graph.alloc_node(arena::Stmt::For(arena::ForStmt {
            kind: ForKind::Serial,
            var: var1.clone(),
            len: factor,
            body: old_body,
        }));
        let outer = self.graph.alloc_node(arena::Stmt::For(arena::ForStmt {
            kind: ForKind::Serial,
            var: var0.clone(),
            len: outer_len,
            body: inner,
        }));

        // 维护 parent：旧 body -> inner -> outer -> 原 parent/root
        /*
            Origin: parent -> lop_ref -> old_body
            Now:    parent -> outer -> inner -> old_body
        */
        self.graph.set_parent(old_body, Some(inner))?;
        self.graph.set_parent(inner, Some(outer))?;
        // form [parent] -> [lop_ref.id] To [parent] -> [outter]
        self.graph.replace_child_or_root(parent, lop_ref.id, outer)?;
        self.graph.tombstone(lop_ref.id);

        self.debug_verify();
        Ok((LoopRef::new(outer, var0), LoopRef::new(inner, var1)))
    }
}

// TODO: beeter error
impl FactorsWithHolder<2> for ((), usize) {
    fn into_factors(self, len: usize) -> Result<[usize; 2]> {
        let factor = self.1;
        if factor == 0 {
            return Err(Error::InvalidFactor(factor));
        }
        Ok([len.div_ceil(factor), factor])
    }
}

impl FactorsWithHolder<2> for usize {
    fn into_factors(self, len: usize) -> Result<[usize; 2]> {
        let factor = self;
        if factor == 0 {
            return Err(Error::InvalidFactor(factor));
        }
        Ok([len.div_ceil(factor), factor])
    }
}

impl FactorsWithHolder<2> for (usize, ()) {
    fn into_factors(self, len: usize) -> Result<[usize; 2]> {
        let outer = self.0;
        if outer == 0 {
            return Err(Error::InvalidFactor(outer));
        }
        Ok([outer, len.div_ceil(outer)])
    }
}

impl FactorsWithHolder<2> for (usize, usize) {
    fn into_factors(self, _: usize) -> Result<[usize; 2]> {
        if self.0 == 0 {
            return Err(Error::InvalidFactor(self.0));
        }
        if self.1 == 0 {
            return Err(Error::InvalidFactor(self.1));
        }
        Ok([self.0, self.1])
    }
}

impl Schedule {
    pub fn fuse(&mut self, lops: &[LoopRef]) -> Result<LoopRef> {
        if lops.len() < 2 {
            return Err(Error::InvalidFuse("fuse requires at least two loops".to_string()));
        }

        // 校验从外到内的连续 For 链，并收集 var/len
        let mut vars = Vec::with_capacity(lops.len());
        let mut lens = Vec::with_capacity(lops.len());
        for (i, lop) in lops.iter().enumerate() {
            let for_ = self.as_for(lop.id)?;
            vars.push(for_.var.clone());
            lens.push(for_.len);
            if let Some(next) = lops.get(i + 1)
                && for_.body != next.id
            {
                return Err(Error::InvalidFuse(format!("loop `{}` does not wrap loop `{}`", lop.name(), next.name())));
            }
        }

        if lens.contains(&0) {
            return Err(Error::InvalidFuse("cannot fuse zero-length loops".to_string()));
        }
        let total_len = lens
            .iter()
            .try_fold(1usize, |acc, &len| acc.checked_mul(len))
            .ok_or_else(|| Error::InvalidFuse("fused length overflows usize".to_string()))?;

        let parent = self.node(lops[0].id)?.parent();
        let innermost = lops.last().unwrap();
        let body = self.as_for(innermost.id)?.body;
        let vtype = vars[0].vtype;

        // var_i = (fused / stride_i) % len_i；最外层不需要 % len_0
        let fused_var = Var::new(format!("{}_fused", vars[0].name), vtype);
        let mut map = HashMap::new();
        let mut stride = total_len;
        for (i, (var, &len)) in vars.iter().zip(&lens).enumerate() {
            stride /= len;
            let base = if stride == 1 { fused_var.expr() } else { expr::floordiv(&fused_var, stride) };
            let index = if i == 0 { base } else { expr::floormod(base, len) };
            map.insert(var.clone(), index);
        }

        // 替换最内层 body 里的变量引用
        self.graph.substitute(innermost.id, &map)?;

        // 融合后的 For 包住原最内层 body
        let fused =
            self.graph
                .alloc_node(arena::Stmt::For(arena::ForStmt { kind: ForKind::Serial, var: fused_var.clone(), len: total_len, body }));
        self.graph.set_parent(body, Some(fused))?;
        self.graph.replace_child_or_root(parent, lops[0].id, fused)?;
        for lop in lops {
            self.graph.tombstone(lop.id);
        }

        self.debug_verify();
        Ok(LoopRef::new(fused, fused_var))
    }

    pub fn reorder(&mut self, block_ref: &BlockRef, order: &[LoopRef]) -> Result<()> {
        // 原始 loop 顺序
        let old_loops: Vec<NodeId> = self.get_loops(block_ref)?.into_iter().map(|lop| lop.id).collect();

        // order 必须与 old_loops 是同一个集合：长度、成员、无重复
        let new_loops: Vec<NodeId> = order.iter().map(|lop| lop.id).collect();
        let mut sorted_new = new_loops.clone();
        let mut sorted_old = old_loops.clone();
        sorted_new.sort();
        sorted_old.sort();
        if sorted_new != sorted_old {
            return Err(Error::InvalidReorder(block_ref.name.to_string()));
        }

        if old_loops.is_empty() {
            return Ok(());
        }

        // 只支持连续嵌套的 For 链
        for pair in old_loops.windows(2) {
            if self.as_for(pair[0])?.body != pair[1] {
                return Err(Error::InvalidReorder(block_ref.name.to_string()));
            }
        }

        let parent = self.node(old_loops[0])?.parent();
        let body = self.as_for(*old_loops.last().unwrap())?.body;

        // 新链：new_loops[i].body -> new_loops[i+1]，最后一个指向原 body
        for i in 0..new_loops.len() {
            let next = if i + 1 < new_loops.len() { new_loops[i + 1] } else { body };
            let node = self.graph.node_mut(new_loops[i]).ok_or_else(|| Error::MalformedIr(format!("node {} is missing", new_loops[i])))?;
            match &mut node.stmt {
                arena::Stmt::For(for_) => for_.body = next,
                _ => return Err(Error::MalformedIr(format!("node {} is not a loop", new_loops[i]))),
            }
        }

        // parent：最外层接回原 parent/root，其余依次挂到前一个 loop
        self.graph.replace_child_or_root(parent, old_loops[0], new_loops[0])?;
        for i in 1..new_loops.len() {
            self.graph.set_parent(new_loops[i], Some(new_loops[i - 1]))?;
        }
        self.graph.set_parent(body, Some(*new_loops.last().unwrap()))?;

        self.debug_verify();
        Ok(())
    }

    /// Buffers read by a block, in first-use order, excluding any buffer whose
    /// underlying storage is also written by the block.
    ///
    /// Aliasing is conservative: buffers sharing a [`BufferDataPtr`] are
    /// treated as the same storage.
    pub fn block_reads(&self, block: &BlockRef) -> Result<Vec<Buffer>> {
        let block_stmt = self.as_block_stmt(block.id)?;
        let written: HashSet<BufferDataPtr> = self.block_written_data(block)?.into_iter().collect();

        let mut reads = Vec::new();
        let mut seen = HashSet::new();
        collect_reads(&self.graph, block_stmt.block.body, &written, &mut seen, &mut reads);
        if let Some(init) = block_stmt.block.init {
            collect_reads(&self.graph, init, &written, &mut seen, &mut reads);
        }
        Ok(reads)
    }

    /// Storage identities written by a block, in first-use order.
    pub fn block_written_data(&self, block: &BlockRef) -> Result<Vec<BufferDataPtr>> {
        let block_stmt = self.as_block_stmt(block.id)?;
        let mut writes = Vec::new();
        collect_writes(&self.graph, block_stmt.block.body, &mut writes);
        if let Some(init) = block_stmt.block.init {
            collect_writes(&self.graph, init, &mut writes);
        }

        let mut unique = Vec::new();
        let mut seen = HashSet::new();
        for buffer in writes {
            if seen.insert(buffer.data_ptr()) {
                unique.push(buffer.data_ptr());
            }
        }
        Ok(unique)
    }

    /// Buffers written by a block, in first-use order.
    pub fn block_writes(&self, block: &BlockRef) -> Result<Vec<Buffer>> {
        let block_stmt = self.as_block_stmt(block.id)?;
        let mut writes = Vec::new();
        collect_writes(&self.graph, block_stmt.block.body, &mut writes);
        if let Some(init) = block_stmt.block.init {
            collect_writes(&self.graph, init, &mut writes);
        }

        let mut unique = Vec::new();
        let mut seen = HashSet::new();
        for buffer in writes {
            if seen.insert(buffer.clone()) {
                unique.push(buffer);
            }
        }
        Ok(unique)
    }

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

fn collect_writes(graph: &arena::Graph, id: NodeId, writes: &mut Vec<Buffer>) {
    let Some(node) = graph.node(id) else {
        return;
    };
    match node.stmt() {
        arena::Stmt::Seq(children) => {
            for child in children {
                collect_writes(graph, *child, writes);
            }
        }
        arena::Stmt::For(for_) => collect_writes(graph, for_.body, writes),
        arena::Stmt::Block(block) => {
            collect_writes(graph, block.block.body, writes);
            if let Some(init) = block.block.init {
                collect_writes(graph, init, writes);
            }
        }
        arena::Stmt::Store(store) => writes.push(store.buffer.clone()),
        arena::Stmt::Evaluate(_) => {}
    }
}

fn collect_reads(graph: &arena::Graph, id: NodeId, written: &HashSet<BufferDataPtr>, seen: &mut HashSet<Buffer>, reads: &mut Vec<Buffer>) {
    let Some(node) = graph.node(id) else {
        return;
    };
    match node.stmt() {
        arena::Stmt::Seq(children) => {
            for child in children {
                collect_reads(graph, *child, written, seen, reads);
            }
        }
        arena::Stmt::For(for_) => collect_reads(graph, for_.body, written, seen, reads),
        arena::Stmt::Block(block) => {
            for value in &block.iter_values {
                collect_expr_reads(value, written, seen, reads);
            }
            collect_expr_reads(&block.predicate, written, seen, reads);
            collect_reads(graph, block.block.body, written, seen, reads);
            if let Some(init) = block.block.init {
                collect_reads(graph, init, written, seen, reads);
            }
        }
        arena::Stmt::Store(store) => {
            for index in &store.indices {
                collect_expr_reads(index, written, seen, reads);
            }
            collect_expr_reads(&store.value, written, seen, reads);
        }
        arena::Stmt::Evaluate(expr) => collect_expr_reads(expr, written, seen, reads),
    }
}

fn collect_expr_reads(expr: &Expr, written: &HashSet<BufferDataPtr>, seen: &mut HashSet<Buffer>, reads: &mut Vec<Buffer>) {
    match expr {
        Expr::IntImm { .. } | Expr::FloatImm { .. } | Expr::Index(_) | Expr::BoolImm(_) | Expr::Var(_) => {}
        Expr::BufferLoad { buffer, indices } => {
            if !written.contains(&buffer.data_ptr()) && seen.insert(buffer.clone()) {
                reads.push(buffer.clone());
            }
            for index in indices {
                collect_expr_reads(index, written, seen, reads);
            }
        }
        Expr::Binary { lhs, rhs, .. } => {
            collect_expr_reads(lhs, written, seen, reads);
            collect_expr_reads(rhs, written, seen, reads);
        }
        Expr::Unary { value, .. } => collect_expr_reads(value, written, seen, reads),
        Expr::Cmp { lhs, rhs, .. } => {
            collect_expr_reads(lhs, written, seen, reads);
            collect_expr_reads(rhs, written, seen, reads);
        }
        Expr::Select { cond, true_value, false_value } => {
            collect_expr_reads(cond, written, seen, reads);
            collect_expr_reads(true_value, written, seen, reads);
            collect_expr_reads(false_value, written, seen, reads);
        }
        Expr::Cast { value, .. } => collect_expr_reads(value, written, seen, reads),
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
