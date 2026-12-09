use crate::ir::tirx::{Block, BlockStmt, Expr, ForStmt, Stmt, StoreStmt};

impl Stmt {
    /// Visit this statement tree without modifying it.
    pub fn visit<V: StmtVisitor>(&self, visitor: &mut V) {
        match self {
            Stmt::Seq(stmts) => {
                for stmt in stmts {
                    stmt.visit(visitor);
                }
            }
            Stmt::For(for_) => visitor.visit_for(for_),
            Stmt::Block(block) => visitor.visit_block(block),
            Stmt::Store(store) => visitor.visit_store(store),
            Stmt::Evaluate(expr) => visitor.visit_expr(expr),
        }
    }

    /// Consume this statement tree and return a rewritten one.
    pub fn rewrite<V: StmtMutator>(self, mutator: &mut V) -> Stmt {
        mutator.visit_stmt(self)
    }
}

/// Read-only visitor for a TIR statement tree.
///
/// The default traversal visits children first, then calls the corresponding
/// `handle_*` hook. Implement the hooks for analysis; override `visit_*` only
/// when the traversal itself needs to change.
pub trait StmtVisitor: Sized {
    fn visit_for(&mut self, for_: &ForStmt) {
        for_.body.visit(self);
        self.handle_for(for_);
    }

    fn visit_block(&mut self, block: &BlockStmt) {
        for value in &block.iter_values {
            self.visit_expr(value);
        }
        self.visit_expr(&block.predicate);

        block.block.body.visit(self);
        if let Some(init) = &block.block.init {
            init.visit(self);
        }

        self.handle_block(block);
    }

    fn visit_store(&mut self, store: &StoreStmt) {
        for index in &store.indices {
            self.visit_expr(index);
        }
        self.visit_expr(&store.value);
        self.handle_store(store);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::IntImm { .. } | Expr::FloatImm { .. } | Expr::Index(_) | Expr::BoolImm(_) | Expr::Var(_) => {}
            Expr::BufferLoad { indices, .. } => {
                for index in indices {
                    self.visit_expr(index);
                }
            }
            Expr::Binary { lhs, rhs, .. } => {
                self.visit_expr(lhs);
                self.visit_expr(rhs);
            }
            Expr::Unary { value, .. } => self.visit_expr(value),
            Expr::Cmp { lhs, rhs, .. } => {
                self.visit_expr(lhs);
                self.visit_expr(rhs);
            }
            Expr::Select { cond, true_value, false_value } => {
                self.visit_expr(cond);
                self.visit_expr(true_value);
                self.visit_expr(false_value);
            }
            Expr::Cast { value, .. } => self.visit_expr(value),
        }

        self.handle_expr(expr);
    }

    fn handle_for(&mut self, _: &ForStmt) {}
    fn handle_block(&mut self, _: &BlockStmt) {}
    fn handle_store(&mut self, _: &StoreStmt) {}
    fn handle_expr(&mut self, _: &Expr) {}
}

/// Functional mutator for a TIR statement tree.
///
/// The default methods construct a new tree, visiting children first and then
/// passing the rebuilt node to the corresponding `handle_*` hook. Returning a
/// `Stmt` from a hook allows replacing the whole node.
pub trait StmtMutator: Sized {
    fn visit_stmt(&mut self, stmt: Stmt) -> Stmt {
        match stmt {
            Stmt::Seq(stmts) => Stmt::Seq(stmts.into_iter().map(|stmt| self.visit_stmt(stmt)).collect()),
            Stmt::For(for_) => self.visit_for(for_),
            Stmt::Block(block) => self.visit_block(block),
            Stmt::Store(store) => self.visit_store(store),
            Stmt::Evaluate(expr) => Stmt::Evaluate(self.visit_expr(expr)),
        }
    }

    fn visit_for(&mut self, for_: ForStmt) -> Stmt {
        let ForStmt { kind, var, len, body } = for_;
        let body = Box::new(self.visit_stmt(*body));
        self.handle_for(ForStmt { kind, var, len, body })
    }

    fn visit_block(&mut self, block: BlockStmt) -> Stmt {
        let BlockStmt { iter_values, predicate, block } = block;
        let Block { name, iter_vars, body, init, alloc_buffers } = *block;

        let iter_values = iter_values.into_iter().map(|expr| self.visit_expr(expr)).collect();
        let predicate = self.visit_expr(predicate);
        let body = Box::new(self.visit_stmt(*body));
        let init = init.map(|stmt| Box::new(self.visit_stmt(*stmt)));

        self.handle_block(BlockStmt { iter_values, predicate, block: Box::new(Block { name, iter_vars, body, init, alloc_buffers }) })
    }

    fn visit_store(&mut self, store: StoreStmt) -> Stmt {
        let StoreStmt { buffer, indices, value } = store;
        let indices = indices.into_iter().map(|expr| self.visit_expr(expr)).collect();
        let value = self.visit_expr(value);
        self.handle_store(StoreStmt { buffer, indices, value })
    }

    fn visit_expr(&mut self, expr: Expr) -> Expr {
        let expr = match expr {
            Expr::IntImm { .. } | Expr::FloatImm { .. } | Expr::Index(_) | Expr::BoolImm(_) | Expr::Var(_) => expr,
            Expr::BufferLoad { buffer, indices } => {
                Expr::BufferLoad { buffer, indices: indices.into_iter().map(|index| self.visit_expr(index)).collect() }
            }
            Expr::Binary { op, lhs, rhs } => {
                Expr::Binary { op, lhs: Box::new(self.visit_expr(*lhs)), rhs: Box::new(self.visit_expr(*rhs)) }
            }
            Expr::Unary { op, value } => Expr::Unary { op, value: Box::new(self.visit_expr(*value)) },
            Expr::Cmp { op, lhs, rhs } => Expr::Cmp { op, lhs: Box::new(self.visit_expr(*lhs)), rhs: Box::new(self.visit_expr(*rhs)) },
            Expr::Select { cond, true_value, false_value } => Expr::Select {
                cond: Box::new(self.visit_expr(*cond)),
                true_value: Box::new(self.visit_expr(*true_value)),
                false_value: Box::new(self.visit_expr(*false_value)),
            },
            Expr::Cast { vtype, value } => Expr::Cast { vtype, value: Box::new(self.visit_expr(*value)) },
        };

        self.handle_expr(expr)
    }

    fn handle_for(&mut self, for_: ForStmt) -> Stmt {
        Stmt::For(for_)
    }

    fn handle_block(&mut self, block: BlockStmt) -> Stmt {
        Stmt::Block(block)
    }

    fn handle_store(&mut self, store: StoreStmt) -> Stmt {
        Stmt::Store(store)
    }

    fn handle_expr(&mut self, expr: Expr) -> Expr {
        expr
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::tirx::{Buffer, grid};
    use crate::ir::{BinaryOp, DType, FloatDType};

    struct Counts {
        fors: usize,
        stores: usize,
        exprs: usize,
    }

    impl StmtVisitor for Counts {
        fn handle_for(&mut self, _: &ForStmt) {
            self.fors += 1;
        }

        fn handle_store(&mut self, _: &StoreStmt) {
            self.stores += 1;
        }

        fn handle_expr(&mut self, _: &Expr) {
            self.exprs += 1;
        }
    }

    fn elementwise_stmt() -> Stmt {
        let a = Buffer::new_param("A", [4], DType::F32);
        let b = Buffer::new_param("B", [4], DType::F32);
        grid([("i", 4)], |[i]| b.store([i], a.load([i]) + 1.0f32))
    }

    #[test]
    fn visitor_uses_handle_hooks() {
        let mut counts = Counts { fors: 0, stores: 0, exprs: 0 };
        elementwise_stmt().visit(&mut counts);
        assert_eq!(counts.fors, 1);
        assert_eq!(counts.stores, 1);
        assert!(counts.exprs >= 3);
    }

    struct ReplaceAdd {
        replaced: usize,
    }

    impl StmtMutator for ReplaceAdd {
        fn handle_expr(&mut self, expr: Expr) -> Expr {
            if matches!(expr, Expr::Binary { op: BinaryOp::Add, .. }) {
                self.replaced += 1;
                Expr::FloatImm { dtype: FloatDType::F32, value: 0.0 }
            } else {
                expr
            }
        }
    }

    #[test]
    fn mutator_returns_a_new_tree() {
        let stmt = elementwise_stmt();
        let mut mutator = ReplaceAdd { replaced: 0 };
        let rewritten = stmt.rewrite(&mut mutator);
        assert_eq!(mutator.replaced, 1);

        let mut counts = Counts { fors: 0, stores: 0, exprs: 0 };
        rewritten.visit(&mut counts);
        assert_eq!(counts.fors, 1);
        assert_eq!(counts.stores, 1);
    }
}
