use std::collections::HashMap;
#[cfg(test)]
mod tests;
use crate::ir::AttrValue;
use crate::ir::tir::expr;
use crate::ir::tir::{
    Buffer, BufferId, Error, ForKind, Function, Param, Result, Var,
    arena::{Node, NodeId},
};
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
    pub fn get_block(&self, name: impl Into<String>) -> Result<BlockRef> {
        // 根据 name 找到 node
        let name = name.into();
        let id = self.graph.find_block(&name)?;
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
        let node = self.graph.node(block_ref.id).ok_or_else(|| Error::BlockNotFound(block_ref.name.clone()))?;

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

    pub fn get_loop_extent(&self, lop: LoopRef) -> Result<usize> {
        Ok(self.as_for(lop.id)?.len)
    }

    pub fn get_loop_kind(&self, lop: LoopRef) -> Result<ForKind> {
        Ok(self.as_for(lop.id)?.kind)
    }

    pub fn get_loop_var(&self, lop: LoopRef) -> Result<&Var> {
        Ok(&self.as_for(lop.id)?.var)
    }
}

impl Schedule {
    pub fn parallel(&mut self, lop: LoopRef) -> Result<()> {
        self.set_loop_kind(&lop, ForKind::Parallel)
    }

    pub fn vectorize(&mut self, lop: LoopRef) -> Result<()> {
        self.set_loop_kind(&lop, ForKind::Vectorized)
    }

    pub fn unroll(&mut self, lop: LoopRef) -> Result<()> {
        self.set_loop_kind(&lop, ForKind::Unrolled)
    }

    pub fn serial(&mut self, lop: LoopRef) -> Result<()> {
        self.set_loop_kind(&lop, ForKind::Serial)
    }

    fn set_loop_kind(&mut self, lop: &LoopRef, kind: ForKind) -> Result<()> {
        let node = self.graph.node_mut(lop.id).ok_or_else(|| Error::LoopNotFound(lop.var.name.clone()))?;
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
        let inner =
            self.graph
                .alloc(arena::Stmt::For(arena::ForStmt { kind: ForKind::Serial, var: var1.clone(), len: factor, body: old_body }));
        let outer =
            self.graph
                .alloc(arena::Stmt::For(arena::ForStmt { kind: ForKind::Serial, var: var0.clone(), len: outer_len, body: inner }));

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
                .alloc(arena::Stmt::For(arena::ForStmt { kind: ForKind::Serial, var: fused_var.clone(), len: total_len, body }));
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
            return Err(Error::InvalidReorder(block_ref.name.clone()));
        }

        if old_loops.is_empty() {
            return Ok(());
        }

        // 只支持连续嵌套的 For 链
        for pair in old_loops.windows(2) {
            if self.as_for(pair[0])?.body != pair[1] {
                return Err(Error::InvalidReorder(block_ref.name.clone()));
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

    pub fn compute_at(&mut self, block: BlockRef, lop: LoopRef) -> Result<()> {
        let loops = self.get_loops(&block)?;

        // 目标必须是 block 的祖先循环
        let target_index = loops
            .iter()
            .position(|item| item.id == lop.id)
            .ok_or_else(|| Error::LoopNotAncestor { block: block.name.clone(), loop_: lop.name().to_string() })?;

        // 已经是目标循环的直接 body，什么都不用做
        if target_index == loops.len() - 1 {
            if self.as_for(lop.id)?.body != block.id {
                return Err(Error::Unsupported("compute_at requires the block to be the direct body of the innermost loop".to_string()));
            }
            self.debug_verify();
            return Ok(());
        }

        let target = &loops[target_index];
        let inner_loops = &loops[target_index + 1..];

        // 只支持 target -> inner_loops -> block 连续嵌套
        if self.as_for(target.id)?.body != inner_loops[0].id {
            return Err(Error::Unsupported("compute_at requires a contiguous loop chain".to_string()));
        }
        for pair in inner_loops.windows(2) {
            if self.as_for(pair[0].id)?.body != pair[1].id {
                return Err(Error::Unsupported("compute_at requires a contiguous loop chain".to_string()));
            }
        }
        if self.as_for(inner_loops.last().unwrap().id)?.body != block.id {
            return Err(Error::Unsupported("compute_at requires the block to be the direct body of the innermost loop".to_string()));
        }

        // 为内层循环生成新变量，替换 block 里对旧变量的引用
        let mut new_loops = Vec::with_capacity(inner_loops.len());
        let mut map = HashMap::new();
        for lop in inner_loops {
            let for_ = self.as_for(lop.id)?;
            let var = Var::new(for_.var.name.clone(), for_.var.vtype);
            map.insert(for_.var.id, var.expr());
            new_loops.push((var, for_.len));
        }
        self.graph.substitute(block.id, &map)?;

        // 从内到外重建新链，最内层包住 block
        let mut current = block.id;
        for (var, len) in new_loops.into_iter().rev() {
            let id = self.graph.alloc(arena::Stmt::For(arena::ForStmt { kind: ForKind::Serial, var, len, body: current }));
            self.graph.set_parent(current, Some(id))?;
            current = id;
        }

        // 用新链替换 target 下的旧内层链，并删除旧循环
        self.graph.replace_child_or_root(Some(target.id), inner_loops[0].id, current)?;
        for lop in inner_loops {
            self.graph.tombstone(lop.id);
        }

        self.debug_verify();
        Ok(())
    }
}
