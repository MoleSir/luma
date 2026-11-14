use std::collections::HashMap;
#[cfg(test)]
mod tests;
use crate::tir::expr;
use crate::tir::{
    AttrValue, Buffer, BufferId, ForKind, PrimFunc, TirError, TirResult, Var, VarId,
    arena::{Node, NodeId},
};
pub mod arena;
mod handle;
pub use handle::*;
mod verify;

// -----------------------------------------------------------------------------
// Schedule
// -----------------------------------------------------------------------------

pub struct Schedule {
    params: Vec<Var>,
    buffer_map: HashMap<VarId, BufferId>,
    buffers: HashMap<BufferId, Buffer>,
    attrs: HashMap<String, AttrValue>,
    arena: arena::StmtArena,
}

impl Schedule {
    pub fn new(func: PrimFunc) -> TirResult<Self> {
        let PrimFunc { params, buffer_map, buffers, attrs, body } = func;

        let arena = arena::StmtArena::from_tir(body)?;
        let schedule = Self { params, buffer_map, buffers, attrs, arena };
        schedule.verify()?;
        Ok(schedule)
    }

    pub fn prim_func(self) -> TirResult<PrimFunc> {
        self.verify()?;
        let body = self.arena.to_tir()?;
        Ok(PrimFunc {
            params: self.params.clone(),
            buffer_map: self.buffer_map.clone(),
            buffers: self.buffers.clone(),
            attrs: self.attrs.clone(),
            body,
        })
    }
}

impl Schedule {
    pub fn get_block(&self, name: impl Into<String>) -> TirResult<BlockRef> {
        // 根据 name 找到 node
        let name = name.into();
        let id = self.arena.find_block(&name)?;
        Ok(BlockRef::new(id, name))
    }

    pub fn get_loops(&self, block_ref: &BlockRef) -> TirResult<Vec<LoopRef>> {
        // 根据 ref 中的 id 找到 node
        let node = self.arena.node(block_ref.id).ok_or_else(|| TirError::BlockNotFound(block_ref.name.clone()))?;

        // node 类型必须是 BlockRealize
        if !matches!(node.stmt(), arena::Stmt::BlockRealize(_)) {
            Err(TirError::MalformedIr(format!("node {} is not a block realize", block_ref.id)))?
        }

        // 取出这个 node 之前的所有 For 循环
        Ok(self.arena.for_ancestors(block_ref.id))
    }

    /// 输入 NodeId，取出对应的 For
    pub fn as_for(&self, id: arena::NodeId) -> TirResult<&arena::For> {
        match self.as_stmt(id)? {
            arena::Stmt::For(for_) => Ok(for_),
            _ => Err(TirError::MalformedIr(format!("node {id} is not a loop"))),
        }
    }

    /// 输入 NodeId，取出 BlockRealize 里的 Block
    pub fn as_block(&self, id: arena::NodeId) -> TirResult<&arena::Block> {
        match self.as_stmt(id)? {
            arena::Stmt::BlockRealize(br) => Ok(&br.block),
            _ => Err(TirError::MalformedIr(format!("node {id} is not a block realize"))),
        }
    }

    pub fn as_block_realize(&self, id: arena::NodeId) -> TirResult<&arena::BlockRealize> {
        match self.as_stmt(id)? {
            arena::Stmt::BlockRealize(br) => Ok(br),
            _ => Err(TirError::MalformedIr(format!("node {id} is not a block realize"))),
        }
    }

    pub fn as_buffer_store(&self, id: arena::NodeId) -> TirResult<&arena::BufferStore> {
        match self.as_stmt(id)? {
            arena::Stmt::BufferStore(store) => Ok(store),
            _ => Err(TirError::MalformedIr(format!("node {id} is not a buffer store"))),
        }
    }

    fn as_stmt(&self, id: arena::NodeId) -> TirResult<&arena::Stmt> {
        self.arena
            .node(id)
            .map(|node| node.stmt())
            .ok_or_else(|| TirError::MalformedIr(format!("node {id} is missing")))
    }

    fn node(&self, id: arena::NodeId) -> TirResult<&Node> {
        self.arena.node(id).ok_or_else(|| TirError::MalformedIr(format!("node {id} is missing")))
    }

    pub fn get_loop_extent(&self, lop: LoopRef) -> TirResult<usize> {
        Ok(self.as_for(lop.id)?.len)
    }

    pub fn get_loop_kind(&self, lop: LoopRef) -> TirResult<ForKind> {
        Ok(self.as_for(lop.id)?.kind)
    }

    pub fn get_loop_var(&self, lop: LoopRef) -> TirResult<&Var> {
        Ok(&self.as_for(lop.id)?.var)
    }
}

impl Schedule {
    pub fn parallel(&mut self, lop: LoopRef) -> TirResult<()> {
        self.set_loop_kind(&lop, ForKind::Parallel)
    }

    pub fn vectorize(&mut self, lop: LoopRef) -> TirResult<()> {
        self.set_loop_kind(&lop, ForKind::Vectorized)
    }

    pub fn unroll(&mut self, lop: LoopRef) -> TirResult<()> {
        self.set_loop_kind(&lop, ForKind::Unrolled)
    }

    pub fn serial(&mut self, lop: LoopRef) -> TirResult<()> {
        self.set_loop_kind(&lop, ForKind::Serial)
    }

    fn set_loop_kind(&mut self, lop: &LoopRef, kind: ForKind) -> TirResult<()> {
        let node = self.arena.node_mut(lop.id).ok_or_else(|| TirError::LoopNotFound(lop.var.name.clone()))?;
        match &mut node.stmt {
            arena::Stmt::For(for_) => for_.kind = kind,
            _ => return Err(TirError::MalformedIr(format!("node {} is not a loop", lop.id))),
        }
        self.debug_verify();
        Ok(())
    }
}

impl Schedule {
    pub fn split(&mut self, lop_ref: LoopRef, factor: usize) -> TirResult<(LoopRef, LoopRef)> {
        if factor == 0 {
            return Err(TirError::InvalidFactor(factor));
        }

        // 获取目标 lop 所使用的变量、迭代长度、之前的 body node 以及父 node
        let (var, len, old_body, parent) = {
            let lop = self.as_for(lop_ref.id)?;
            (lop.var.clone(), lop.len, lop.body, self.node(lop_ref.id)?.parent())
        };
        let divisible = len % factor == 0;
        if !divisible && !self.is_predicable(old_body)? {
            return Err(TirError::Unsupported("split predication requires the loop body to consist of blocks".to_string()));
        }
        let outer_len = len.div_ceil(factor);

        // 生成 outer/inner 变量、替换后的新索引表达式
        let var0 = Var::new(format!("{}_0", var.name), var.dtype); // outer
        let var1 = Var::new(format!("{}_1", var.name), var.dtype); // inner
        let index = &var0 * factor + &var1;
        let condition = expr::lt(index.clone(), len);

        // 替换 lop node 的后续结点的 var 变量
        self.arena.substitute(lop_ref.id, &HashMap::from([(var.id, index)]))?;
        if !divisible {
            self.add_predicate(old_body, &condition)?;
        }

        // 新树：outer(var0, div_ceil) -> inner(var1, factor) -> 旧 body
        let inner =
            self.arena
                .alloc(arena::Stmt::For(arena::For { kind: ForKind::Serial, var: var1.clone(), len: factor, body: old_body }));
        let outer =
            self.arena
                .alloc(arena::Stmt::For(arena::For { kind: ForKind::Serial, var: var0.clone(), len: outer_len, body: inner }));

        // 维护 parent：旧 body -> inner -> outer -> 原 parent/root
        /*
            Origin: parent -> lop_ref -> old_body
            Now:    parent -> outer -> inner -> old_body
        */
        self.arena.set_parent(old_body, Some(inner))?;
        self.arena.set_parent(inner, Some(outer))?;
        // form [parent] -> [lop_ref.id] To [parent] -> [outter]
        self.arena.replace_child_or_root(parent, lop_ref.id, outer)?;
        self.arena.tombstone(lop_ref.id);

        self.debug_verify();
        Ok((LoopRef::new(outer, var0), LoopRef::new(inner, var1)))
    }

    pub fn fuse(&mut self, lops: &[LoopRef]) -> TirResult<LoopRef> {
        if lops.len() < 2 {
            return Err(TirError::InvalidFuse("fuse requires at least two loops".to_string()));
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
                return Err(TirError::InvalidFuse(format!("loop `{}` does not wrap loop `{}`", lop.name(), next.name())));
            }
        }

        if lens.contains(&0) {
            return Err(TirError::InvalidFuse("cannot fuse zero-length loops".to_string()));
        }
        let total_len = lens
            .iter()
            .try_fold(1usize, |acc, &len| acc.checked_mul(len))
            .ok_or_else(|| TirError::InvalidFuse("fused length overflows usize".to_string()))?;

        let parent = self.node(lops[0].id)?.parent();
        let innermost = lops.last().unwrap();
        let body = self.as_for(innermost.id)?.body;
        let dtype = vars[0].dtype;

        // var_i = (fused / stride_i) % len_i；最外层不需要 % len_0
        let fused_var = Var::new(format!("{}_fused", vars[0].name), dtype);
        let mut map = HashMap::new();
        let mut stride = total_len;
        for (i, (var, &len)) in vars.iter().zip(&lens).enumerate() {
            stride /= len;
            let base = if stride == 1 { fused_var.expr() } else { expr::floordiv(&fused_var, stride) };
            let index = if i == 0 { base } else { expr::floormod(base, len) };
            map.insert(var.id, index);
        }

        // 替换最内层 body 里的变量引用
        self.arena.substitute(innermost.id, &map)?;

        // 融合后的 For 包住原最内层 body
        let fused = self
            .arena
            .alloc(arena::Stmt::For(arena::For { kind: ForKind::Serial, var: fused_var.clone(), len: total_len, body }));
        self.arena.set_parent(body, Some(fused))?;
        self.arena.replace_child_or_root(parent, lops[0].id, fused)?;
        for lop in lops {
            self.arena.tombstone(lop.id);
        }

        self.debug_verify();
        Ok(LoopRef::new(fused, fused_var))
    }

    pub fn reorder(&mut self, block_ref: &BlockRef, order: &[LoopRef]) -> TirResult<()> {
        // 原始 loop 顺序
        let old_loops: Vec<NodeId> = self.get_loops(block_ref)?.into_iter().map(|lop| lop.id).collect();

        // order 必须与 old_loops 是同一个集合：长度、成员、无重复
        let new_loops: Vec<NodeId> = order.iter().map(|lop| lop.id).collect();
        let mut sorted_new = new_loops.clone();
        let mut sorted_old = old_loops.clone();
        sorted_new.sort();
        sorted_old.sort();
        if sorted_new != sorted_old {
            return Err(TirError::InvalidReorder(block_ref.name.clone()));
        }

        if old_loops.is_empty() {
            return Ok(());
        }

        // 只支持连续嵌套的 For 链
        for pair in old_loops.windows(2) {
            if self.as_for(pair[0])?.body != pair[1] {
                return Err(TirError::InvalidReorder(block_ref.name.clone()));
            }
        }

        let parent = self.node(old_loops[0])?.parent();
        let body = self.as_for(*old_loops.last().unwrap())?.body;

        // 新链：new_loops[i].body -> new_loops[i+1]，最后一个指向原 body
        for i in 0..new_loops.len() {
            let next = if i + 1 < new_loops.len() { new_loops[i + 1] } else { body };
            let node = self
                .arena
                .node_mut(new_loops[i])
                .ok_or_else(|| TirError::MalformedIr(format!("node {} is missing", new_loops[i])))?;
            match &mut node.stmt {
                arena::Stmt::For(for_) => for_.body = next,
                _ => return Err(TirError::MalformedIr(format!("node {} is not a loop", new_loops[i]))),
            }
        }

        // parent：最外层接回原 parent/root，其余依次挂到前一个 loop
        self.arena.replace_child_or_root(parent, old_loops[0], new_loops[0])?;
        for i in 1..new_loops.len() {
            self.arena.set_parent(new_loops[i], Some(new_loops[i - 1]))?;
        }
        self.arena.set_parent(body, Some(*new_loops.last().unwrap()))?;

        self.debug_verify();
        Ok(())
    }

    pub fn compute_at(&mut self, block: BlockRef, lop: LoopRef) -> TirResult<()> {
        let loops = self.get_loops(&block)?;

        // 目标必须是 block 的祖先循环
        let target_index = loops
            .iter()
            .position(|item| item.id == lop.id)
            .ok_or_else(|| TirError::LoopNotAncestor { block: block.name.clone(), loop_: lop.name().to_string() })?;

        // 已经是目标循环的直接 body，什么都不用做
        if target_index == loops.len() - 1 {
            if self.as_for(lop.id)?.body != block.id {
                return Err(TirError::Unsupported("compute_at requires the block to be the direct body of the innermost loop".to_string()));
            }
            self.debug_verify();
            return Ok(());
        }

        let target = &loops[target_index];
        let inner_loops = &loops[target_index + 1..];

        // 只支持 target -> inner_loops -> block 连续嵌套
        if self.as_for(target.id)?.body != inner_loops[0].id {
            return Err(TirError::Unsupported("compute_at requires a contiguous loop chain".to_string()));
        }
        for pair in inner_loops.windows(2) {
            if self.as_for(pair[0].id)?.body != pair[1].id {
                return Err(TirError::Unsupported("compute_at requires a contiguous loop chain".to_string()));
            }
        }
        if self.as_for(inner_loops.last().unwrap().id)?.body != block.id {
            return Err(TirError::Unsupported("compute_at requires the block to be the direct body of the innermost loop".to_string()));
        }

        // 为内层循环生成新变量，替换 block 里对旧变量的引用
        let mut new_loops = Vec::with_capacity(inner_loops.len());
        let mut map = HashMap::new();
        for lop in inner_loops {
            let for_ = self.as_for(lop.id)?;
            let var = Var::new(for_.var.name.clone(), for_.var.dtype);
            map.insert(for_.var.id, var.expr());
            new_loops.push((var, for_.len));
        }
        self.arena.substitute(block.id, &map)?;

        // 从内到外重建新链，最内层包住 block
        let mut current = block.id;
        for (var, len) in new_loops.into_iter().rev() {
            let id = self.arena.alloc(arena::Stmt::For(arena::For { kind: ForKind::Serial, var, len, body: current }));
            self.arena.set_parent(current, Some(id))?;
            current = id;
        }

        // 用新链替换 target 下的旧内层链，并删除旧循环
        self.arena.replace_child_or_root(Some(target.id), inner_loops[0].id, current)?;
        for lop in inner_loops {
            self.arena.tombstone(lop.id);
        }

        self.debug_verify();
        Ok(())
    }
}
