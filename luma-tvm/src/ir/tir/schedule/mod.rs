use std::collections::{HashMap, HashSet};
#[cfg(test)]
mod tests;
use crate::ir::tir::{
    Buffer, BufferId, Error, ForKind, Function, Param, Result, Var,
    arena::{Node, NodeId},
};
use crate::ir::tir::{BufferKind, Expr, ForBind, IterType, IterVar, expr};
use crate::ir::{AttrValue, VarType};
pub mod arena;
mod auto;
pub use auto::*;
mod handle;
pub use handle::*;
mod verify;

// =============================================================================
// Schedule
// =============================================================================

pub struct Schedule {
    name: String,
    params: Vec<Param>,
    buffers: HashMap<BufferId, Buffer>,
    attrs: HashMap<String, AttrValue>,
    graph: arena::Graph,
}

impl Schedule {
    pub fn new(func: Function) -> Result<Self> {
        let Function { name, params, buffers, attrs, body } = func;

        // 将 tir::Stmt 的 AST 转为 schdule 的图结构，方便修改
        let graph = arena::Graph::from_tir(body)?;
        let schedule = Self { name, params, buffers, attrs, graph };
        schedule.verify()?;
        Ok(schedule)
    }

    pub fn function(self) -> Result<Function> {
        self.verify()?;
        let body = self.graph.to_tir()?;
        Ok(Function {
            name: self.name.clone(),
            params: self.params.clone(),
            buffers: self.buffers.clone(),
            attrs: self.attrs.clone(),
            body,
        })
    }
}

impl Schedule {
    pub fn get_block(&self, name: impl Into<std::sync::Arc<str>>) -> Result<BlockRef> {
        // 根据 name 找到 node
        let name = name.into();
        let id = self.graph.find_block(name.as_ref())?;
        Ok(BlockRef::new(id, name))
    }

    pub fn get_buffer(&self, id: BufferId) -> Option<&Buffer> {
        self.buffers.get(&id)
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

impl Schedule {
    pub fn split(&mut self, lop_ref: &LoopRef, factor: usize) -> Result<(LoopRef, LoopRef)> {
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
        self.graph.substitute(lop_ref.id, &HashMap::from([(var.id, index)]))?;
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
            map.insert(var.id, index);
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

    /// Buffers read by a block, in first-use order, excluding buffers the
    /// block also writes.
    pub fn block_reads(&self, block: &BlockRef) -> Result<Vec<BufferId>> {
        let block_stmt = self.as_block_stmt(block.id)?;
        let mut writes = Vec::new();
        collect_writes(&self.graph, block_stmt.block.body, &mut writes);
        if let Some(init) = block_stmt.block.init {
            collect_writes(&self.graph, init, &mut writes);
        }
        let written: HashSet<BufferId> = writes.into_iter().collect();

        let mut reads = Vec::new();
        let mut seen = HashSet::new();
        collect_reads(&self.graph, block_stmt.block.body, &written, &mut seen, &mut reads);
        if let Some(init) = block_stmt.block.init {
            collect_reads(&self.graph, init, &written, &mut seen, &mut reads);
        }
        Ok(reads)
    }

    /// Buffers written by a block, in first-use order.
    pub fn block_writes(&self, block: &BlockRef) -> Result<Vec<BufferId>> {
        let block_stmt = self.as_block_stmt(block.id)?;
        let mut writes = Vec::new();
        collect_writes(&self.graph, block_stmt.block.body, &mut writes);
        if let Some(init) = block_stmt.block.init {
            collect_writes(&self.graph, init, &mut writes);
        }

        let mut unique = Vec::new();
        let mut seen = HashSet::new();
        for buffer in writes {
            if seen.insert(buffer) {
                unique.push(buffer);
            }
        }
        Ok(unique)
    }

    pub fn compute_at(&mut self, block: &BlockRef, lop: &LoopRef) -> Result<()> {
        let loops = self.get_loops(block)?;

        // The block is already inside the target loop: compute_at is a no-op.
        if loops.iter().any(|ancestor| ancestor.id == lop.id) {
            self.debug_verify();
            return Ok(());
        }

        // Move the block's own loop chain (all ancestors up to the root Seq).
        let chain_top = loops.first().map(|ancestor| ancestor.id).unwrap_or(block.id);
        if self.graph.is_strict_ancestor(chain_top, lop.id) {
            return Err(Error::InvalidComputeAt(block.name.to_string(), "target loop is inside the block".to_string()));
        }

        let target_body = self.as_for(lop.id)?.body;
        self.graph.detach(chain_top)?;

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
        let source_id = *reads.get(read_index).ok_or_else(|| Error::CacheReadIndexOutOfRange {
            block: block.name.to_string(),
            index: read_index,
            reads: reads.len(),
        })?;
        let source = self
            .buffers
            .get(&source_id)
            .cloned()
            .ok_or_else(|| Error::MalformedIr(format!("buffer {source_id:?} is not declared")))?;
        let cache_name = format!("{}_{}", source.name, kind);
        if self.get_block(cache_name.as_str()).is_ok() {
            return Err(Error::DuplicateBlockName(cache_name));
        }

        let cache = Buffer::new(cache_name.clone(), source.shape().clone(), source.dtype(), kind);
        self.buffers.insert(cache.id, cache.clone());

        let dims = source.shape().dims().to_vec();
        let iter_vars: Vec<IterVar> = dims
            .iter()
            .enumerate()
            .map(|(index, &len)| IterVar { var: Var::new(format!("v{index}"), VarType::Index), len, iter_type: IterType::Spatial })
            .collect();
        let loop_vars: Vec<Var> = dims.iter().enumerate().map(|(index, _)| Var::new(format!("ax{index}"), VarType::Index)).collect();

        let indices: Vec<Expr> = iter_vars.iter().map(|iter| iter.var.expr()).collect();
        let value = Expr::BufferLoad { buffer: source_id, indices: indices.clone() };
        let store = self.graph.alloc_node(arena::Stmt::Store(arena::StoreStmt { buffer: cache.id, indices, value }));

        let cache_block = arena::Block { name: cache_name.clone().into(), iter_vars, body: store, init: None, alloc_buffers: vec![] };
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
        self.graph.replace_buffer_loads(block.id, source_id, cache.id)?;

        self.debug_verify();
        Ok(BlockRef::new(block_node, cache_name))
    }
}

fn collect_writes(graph: &arena::Graph, id: NodeId, writes: &mut Vec<BufferId>) {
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
        arena::Stmt::Store(store) => writes.push(store.buffer),
        arena::Stmt::Evaluate(_) => {}
    }
}

fn collect_reads(graph: &arena::Graph, id: NodeId, written: &HashSet<BufferId>, seen: &mut HashSet<BufferId>, reads: &mut Vec<BufferId>) {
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

fn collect_expr_reads(expr: &Expr, written: &HashSet<BufferId>, seen: &mut HashSet<BufferId>, reads: &mut Vec<BufferId>) {
    match expr {
        Expr::IntImm { .. } | Expr::FloatImm { .. } | Expr::Index(_) | Expr::BoolImm(_) | Expr::Var(_) => {}
        Expr::BufferLoad { buffer, indices } => {
            if !written.contains(buffer) && seen.insert(*buffer) {
                reads.push(*buffer);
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
