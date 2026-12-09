use crate::ir::tirx::{Error, Expr, Result, Schedule, Var, arena, expr};
use std::collections::HashSet;

impl Schedule {
    /// 检查 arena 的父子链接、block 唯一性和表达式作用域。
    pub fn verify(&self) -> Result<()> {
        let mut seen = HashSet::new();
        let mut block_names = HashSet::new();
        let mut scope: HashSet<Var> = self.params.iter().filter_map(|param| param.var().cloned()).collect();

        self.verify_node(self.graph.root, None, &mut seen, &mut block_names, &mut scope)?;

        for (id, node) in self.graph.nodes.iter().enumerate() {
            if node.is_some() && !seen.contains(&arena::NodeId::from_index(id)) {
                return Err(Error::MalformedIr(format!("node {id} is unreachable")));
            }
        }
        Ok(())
    }

    fn verify_node(
        &self,
        id: arena::NodeId,
        expected_parent: Option<arena::NodeId>,
        seen: &mut HashSet<arena::NodeId>,
        block_names: &mut HashSet<String>,
        scope: &mut HashSet<Var>,
    ) -> Result<()> {
        if !seen.insert(id) {
            return Err(Error::MalformedIr(format!("node {id} is reachable more than once")));
        }

        let node = self.node(id)?;
        if node.parent() != expected_parent {
            return Err(Error::MalformedIr(format!("node {id} has a stale parent link")));
        }

        match node.stmt() {
            arena::Stmt::Seq(children) => {
                for child in children {
                    self.verify_node(*child, Some(id), seen, block_names, scope)?;
                }
            }
            arena::Stmt::For(for_) => {
                if !scope.insert(for_.var.clone()) {
                    return Err(Error::MalformedIr(format!("var `{}` is bound twice", for_.var.name)));
                }
                self.verify_node(for_.body, Some(id), seen, block_names, scope)?;
                scope.remove(&for_.var.clone());
            }
            arena::Stmt::Block(br) => {
                if !block_names.insert(br.block.name.to_string()) {
                    return Err(Error::DuplicateBlockName(br.block.name.to_string()));
                }
                if br.iter_values.len() != br.block.iter_vars.len() {
                    return Err(Error::MalformedIr(format!(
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
                    if !scope.insert(iter.var.clone()) {
                        return Err(Error::MalformedIr(format!("var `{}` is bound twice", iter.var.name)));
                    }
                    inserted.push(iter.var.clone());
                }
                self.verify_node(br.block.body, Some(id), seen, block_names, scope)?;
                if let Some(init) = br.block.init {
                    self.verify_node(init, Some(id), seen, block_names, scope)?;
                }
                for var in inserted {
                    scope.remove(&var);
                }
            }
            arena::Stmt::Store(store) => {
                for index in &store.indices {
                    self.check_expr_scope(index, scope)?;
                }
                self.check_expr_scope(&store.value, scope)?;
            }
            arena::Stmt::Evaluate(expr) => self.check_expr_scope(expr, scope)?,
        }
        Ok(())
    }

    fn check_expr_scope(&self, expr: &Expr, scope: &HashSet<Var>) -> Result<()> {
        let mut free = HashSet::new();
        Self::collect_free_vars(expr, &mut free);
        if let Some(var) = free.into_iter().find(|var| !scope.contains(var)) {
            return Err(Error::MalformedIr(format!("expression references out-of-scope var {var:?}")));
        }
        Ok(())
    }

    fn collect_free_vars(expr: &Expr, out: &mut HashSet<Var>) {
        match expr {
            Expr::IntImm { .. } | Expr::FloatImm { .. } | Expr::Index(_) | Expr::BoolImm(_) => {}
            Expr::Var(id) => {
                out.insert(id.clone());
            }
            Expr::BufferLoad { indices, .. } => {
                for index in indices {
                    Self::collect_free_vars(index, out);
                }
            }
            Expr::Binary { lhs, rhs, .. } => {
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
        if let Err(err) = self.verify() {
            debug_assert!(false, "schedule invariants violated: {err}");
        }
    }

    pub(crate) fn is_predicable(&self, id: arena::NodeId) -> Result<bool> {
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
            arena::Stmt::Block(_) => true,
            arena::Stmt::Store(_) | arena::Stmt::Evaluate(_) => false,
        })
    }

    pub(crate) fn add_predicate(&mut self, id: arena::NodeId, cond: &Expr) -> Result<()> {
        let mut children = Vec::new();
        {
            let node = self.graph.node_mut(id).ok_or_else(|| Error::MalformedIr(format!("node {id} is missing")))?;
            match &mut node.stmt {
                arena::Stmt::Seq(ids) => children = ids.clone(),
                arena::Stmt::For(for_) => children.push(for_.body),
                arena::Stmt::Block(br) => {
                    br.predicate = match &br.predicate {
                        Expr::BoolImm(true) => cond.clone(),
                        predicate => expr::and(predicate.clone(), cond.clone()),
                    };
                }
                arena::Stmt::Store(_) | arena::Stmt::Evaluate(_) => {
                    return Err(Error::Unsupported("split predication requires the loop body to consist of blocks".to_string()));
                }
            }
        }
        for child in children {
            self.add_predicate(child, cond)?;
        }
        Ok(())
    }
}
