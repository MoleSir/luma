use std::collections::HashSet;

use crate::tir::{
    Expr, Schedule, TirError, TirResult, VarId,
    arena::{self, NodeId},
    expr,
};

impl Schedule {
    /// 检查 arena 的父子链接、block 唯一性和表达式作用域。
    pub fn verify(&self) -> TirResult<()> {
        let mut seen = HashSet::new();
        let mut block_names = HashSet::new();
        let mut scope: HashSet<VarId> = self.params.iter().map(|param| param.id).collect();

        self.verify_node(self.graph.root, None, &mut seen, &mut block_names, &mut scope)?;

        for (id, node) in self.graph.nodes.iter().enumerate() {
            if node.is_some() && !seen.contains(&id) {
                return Err(TirError::MalformedIr(format!("node {id} is unreachable")));
            }
        }
        Ok(())
    }

    fn verify_node(
        &self,
        id: NodeId,
        expected_parent: Option<NodeId>,
        seen: &mut HashSet<NodeId>,
        block_names: &mut HashSet<String>,
        scope: &mut HashSet<VarId>,
    ) -> TirResult<()> {
        if !seen.insert(id) {
            return Err(TirError::MalformedIr(format!("node {id} is reachable more than once")));
        }

        let node = self.node(id)?;
        if node.parent() != expected_parent {
            return Err(TirError::MalformedIr(format!("node {id} has a stale parent link")));
        }

        match node.stmt() {
            arena::Stmt::Seq(children) => {
                for child in children {
                    self.verify_node(*child, Some(id), seen, block_names, scope)?;
                }
            }
            arena::Stmt::For(for_) => {
                if !scope.insert(for_.var.id) {
                    return Err(TirError::MalformedIr(format!("var `{}` is bound twice", for_.var.name)));
                }
                self.verify_node(for_.body, Some(id), seen, block_names, scope)?;
                scope.remove(&for_.var.id);
            }
            arena::Stmt::BlockRealize(br) => {
                if !block_names.insert(br.block.name.clone()) {
                    return Err(TirError::DuplicateBlockName(br.block.name.clone()));
                }
                if br.iter_values.len() != br.block.iter_vars.len() {
                    return Err(TirError::MalformedIr(format!(
                        "block `{}` has {} iter_values for {} axes",
                        br.block.name,
                        br.iter_values.len(),
                        br.block.iter_vars.len()
                    )));
                }
                for value in &br.iter_values {
                    self.check_expr_scope(value, scope)?;
                }
                self.check_expr_scope(&br.predicate, scope)?;

                let mut inserted = Vec::with_capacity(br.block.iter_vars.len());
                for iter in &br.block.iter_vars {
                    if !scope.insert(iter.var.id) {
                        return Err(TirError::MalformedIr(format!("var `{}` is bound twice", iter.var.name)));
                    }
                    inserted.push(iter.var.id);
                }
                self.verify_node(br.block.body, Some(id), seen, block_names, scope)?;
                if let Some(init) = br.block.init {
                    self.verify_node(init, Some(id), seen, block_names, scope)?;
                }
                for var in inserted {
                    scope.remove(&var);
                }
            }
            arena::Stmt::BufferStore(store) => {
                for index in &store.indices {
                    self.check_expr_scope(index, scope)?;
                }
                self.check_expr_scope(&store.value, scope)?;
            }
            arena::Stmt::Evaluate(expr) => self.check_expr_scope(expr, scope)?,
        }
        Ok(())
    }

    fn check_expr_scope(&self, expr: &Expr, scope: &HashSet<VarId>) -> TirResult<()> {
        let mut free = HashSet::new();
        Self::collect_free_vars(expr, &mut free);
        if let Some(var) = free.into_iter().find(|var| !scope.contains(var)) {
            return Err(TirError::MalformedIr(format!("expression references out-of-scope var {var:?}")));
        }
        Ok(())
    }

    fn collect_free_vars(expr: &Expr, out: &mut HashSet<VarId>) {
        match expr {
            Expr::IntImm { .. } | Expr::FloatImm { .. } | Expr::BoolImm(_) => {}
            Expr::Var(id) => {
                out.insert(*id);
            }
            Expr::BufferLoad { indices, .. } => {
                for index in indices {
                    Self::collect_free_vars(index, out);
                }
            }
            Expr::Binary { lhs, rhs, .. } | Expr::And(lhs, rhs) | Expr::Or(lhs, rhs) => {
                Self::collect_free_vars(lhs, out);
                Self::collect_free_vars(rhs, out);
            }
            Expr::Unary { value, .. } => Self::collect_free_vars(value, out),
            Expr::Cmp { lhs, rhs, .. } => {
                Self::collect_free_vars(lhs, out);
                Self::collect_free_vars(rhs, out);
            }
            Expr::Select { cond, true_value, false_value } => {
                Self::collect_free_vars(cond, out);
                Self::collect_free_vars(true_value, out);
                Self::collect_free_vars(false_value, out);
            }
            Expr::Cast { value, .. } => Self::collect_free_vars(value, out),
        }
    }

    pub(crate) fn debug_verify(&self) {
        debug_assert!(self.verify().is_ok(), "schedule invariants violated");
    }

    pub(crate) fn is_predicable(&self, id: NodeId) -> TirResult<bool> {
        Ok(match self.node(id)?.stmt() {
            arena::Stmt::Seq(children) => {
                for child in children {
                    if !self.is_predicable(*child)? {
                        return Ok(false);
                    }
                }
                true
            }
            arena::Stmt::For(for_) => self.is_predicable(for_.body)?,
            arena::Stmt::BlockRealize(_) => true,
            arena::Stmt::BufferStore(_) | arena::Stmt::Evaluate(_) => false,
        })
    }

    pub(crate) fn add_predicate(&mut self, id: NodeId, cond: &Expr) -> TirResult<()> {
        let mut children = Vec::new();
        {
            let node = self.graph.node_mut(id).ok_or_else(|| TirError::MalformedIr(format!("node {id} is missing")))?;
            match &mut node.stmt {
                arena::Stmt::Seq(ids) => children = ids.clone(),
                arena::Stmt::For(for_) => children.push(for_.body),
                arena::Stmt::BlockRealize(br) => {
                    br.predicate = match &br.predicate {
                        Expr::BoolImm(true) => cond.clone(),
                        predicate => expr::and(predicate.clone(), cond.clone()),
                    };
                }
                arena::Stmt::BufferStore(_) | arena::Stmt::Evaluate(_) => {
                    return Err(TirError::Unsupported("split predication requires the loop body to consist of blocks".to_string()));
                }
            }
        }
        for child in children {
            self.add_predicate(child, cond)?;
        }
        Ok(())
    }
}
