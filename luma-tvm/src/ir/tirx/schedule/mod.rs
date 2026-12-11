use std::collections::{HashMap, HashSet};
#[cfg(test)]
mod tests;
use crate::ir::AttrValue;
use crate::ir::tirx::{
    Buffer, BufferDataPtr, Error, ForKind, Function, Param, Result, Var,
    arena::{Node, NodeId},
};
use crate::ir::tirx::{Expr, ForBind, expr};
pub mod arena;
mod auto;
pub use auto::*;
mod handle;
pub use handle::*;
mod cache;
use cache::CacheInfo;
mod verify;

// =============================================================================
// Schedule
// =============================================================================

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
        loops
            .try_into()
            .map_err(|loops: Vec<LoopRef>| Error::MalformedIr(format!("expected {} loops, found {}", N, loops.len())))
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

        let (var, len, old_body, parent) = {
            let lop = self.as_for(loop_ref.id)?;
            (lop.var.clone(), lop.len, lop.body, self.node(loop_ref.id)?.parent())
        };
        let factors = f.into_factors(len)?;

        let mut product = 1usize;
        for &factor in &factors {
            if factor == 0 {
                return Err(Error::InvalidFactor(factor));
            }
            product =
                product.checked_mul(factor).ok_or_else(|| Error::InvalidFactors("split factor product overflows usize".to_string()))?;
        }
        if product < len {
            return Err(Error::InvalidFactors(format!("factors {factors:?} do not cover loop length {len}")));
        }
        if product != len && !self.is_predicable(old_body)? {
            return Err(Error::Unsupported("split predication requires the loop body to consist of blocks".to_string()));
        }

        let vars: [Var; N] = std::array::from_fn(|index| Var::new(format!("{}_{index}", var.name), var.vtype));
        let mut index = vars[0].expr();
        for i in 1..N {
            index = index * factors[i] + vars[i].expr();
        }
        let condition = expr::lt(index.clone(), len);

        // 替换旧循环 body 中对原变量的引用。
        self.graph.substitute(loop_ref.id, &HashMap::from([(var, index)]))?;
        if product != len {
            self.add_predicate(old_body, &condition)?;
        }

        // 构造从外到内的 For 链：outer -> ... -> inner -> old_body。
        let mut current = old_body;
        let mut loops = Vec::with_capacity(N);
        for i in (0..N).rev() {
            let id = self.graph.alloc_node(arena::Stmt::For(arena::ForStmt {
                kind: ForKind::Serial,
                var: vars[i].clone(),
                len: factors[i],
                body: current,
            }));
            self.graph.set_parent(current, Some(id))?;
            loops.push(LoopRef::new(id, vars[i].clone()));
            current = id;
        }
        loops.reverse();

        // 用新的外层循环替换旧循环。
        self.graph.replace_child_or_root(parent, loop_ref.id, current)?;
        self.graph.tombstone(loop_ref.id);

        self.debug_verify();
        Ok(loops.try_into().unwrap())
    }
}

fn resolve_factors<const N: usize>(factors: [Option<usize>; N], len: usize) -> Result<[usize; N]> {
    let missing = factors.iter().filter(|factor| factor.is_none()).count();
    if missing > 1 {
        return Err(Error::InvalidFactors(format!("at most one of {N} split factors can be inferred, got {missing} missing")));
    }

    let mut product = 1usize;
    for factor in factors.iter().flatten() {
        if *factor == 0 {
            return Err(Error::InvalidFactor(0));
        }
        product = product.checked_mul(*factor).ok_or_else(|| Error::InvalidFactors("split factor product overflows usize".to_string()))?;
    }

    let inferred = if missing == 1 {
        let factor = len.div_ceil(product);
        if factor == 0 {
            return Err(Error::InvalidFactor(0));
        }
        Some(factor)
    } else {
        None
    };

    Ok(std::array::from_fn(|index| factors[index].unwrap_or_else(|| inferred.expect("one factor is missing"))))
}

impl<const N: usize> FactorsWithHolder<N> for [usize; N] {
    fn into_factors(self, len: usize) -> Result<[usize; N]> {
        resolve_factors(self.map(Some), len)
    }
}

impl<const N: usize> FactorsWithHolder<N> for [Option<usize>; N] {
    fn into_factors(self, len: usize) -> Result<[usize; N]> {
        resolve_factors(self, len)
    }
}

impl<const N: usize> FactorsWithHolder<N> for &[usize] {
    fn into_factors(self, len: usize) -> Result<[usize; N]> {
        let got = self.len();
        let factors: [usize; N] = self.try_into().map_err(|_| Error::InvalidFactors(format!("expected {N} split factors, got {got}")))?;
        resolve_factors(factors.map(Some), len)
    }
}

impl<const N: usize> FactorsWithHolder<N> for Vec<usize> {
    fn into_factors(self, len: usize) -> Result<[usize; N]> {
        let got = self.len();
        let factors: [usize; N] = self.try_into().map_err(|_| Error::InvalidFactors(format!("expected {N} split factors, got {got}")))?;
        resolve_factors(factors.map(Some), len)
    }
}

impl<const N: usize> FactorsWithHolder<N> for &[Option<usize>] {
    fn into_factors(self, len: usize) -> Result<[usize; N]> {
        let got = self.len();
        let factors: [Option<usize>; N] =
            self.try_into().map_err(|_| Error::InvalidFactors(format!("expected {N} split factors, got {got}")))?;
        resolve_factors(factors, len)
    }
}

impl FactorsWithHolder<2> for usize {
    fn into_factors(self, len: usize) -> Result<[usize; 2]> {
        resolve_factors([None, Some(self)], len)
    }
}

impl FactorsWithHolder<2> for ((), usize) {
    fn into_factors(self, len: usize) -> Result<[usize; 2]> {
        resolve_factors([None, Some(self.1)], len)
    }
}

impl FactorsWithHolder<2> for (usize, ()) {
    fn into_factors(self, len: usize) -> Result<[usize; 2]> {
        resolve_factors([Some(self.0), None], len)
    }
}

impl FactorsWithHolder<2> for (usize, usize) {
    fn into_factors(self, len: usize) -> Result<[usize; 2]> {
        resolve_factors([Some(self.0), Some(self.1)], len)
    }
}

impl FactorsWithHolder<3> for (usize, usize, usize) {
    fn into_factors(self, len: usize) -> Result<[usize; 3]> {
        resolve_factors([Some(self.0), Some(self.1), Some(self.2)], len)
    }
}

impl FactorsWithHolder<3> for ((), usize, usize) {
    fn into_factors(self, len: usize) -> Result<[usize; 3]> {
        resolve_factors([None, Some(self.1), Some(self.2)], len)
    }
}

impl FactorsWithHolder<3> for (usize, (), usize) {
    fn into_factors(self, len: usize) -> Result<[usize; 3]> {
        resolve_factors([Some(self.0), None, Some(self.2)], len)
    }
}

impl FactorsWithHolder<3> for (usize, usize, ()) {
    fn into_factors(self, len: usize) -> Result<[usize; 3]> {
        resolve_factors([Some(self.0), Some(self.1), None], len)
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
