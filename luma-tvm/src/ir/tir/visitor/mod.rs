use crate::ir::tir::{BlockStmt, Expr, ForStmt, Stmt, StoreStmt};

impl Stmt {
    pub fn visit<V: StmtVisitor>(&self, visitor: &mut V) {
        match self {
            Stmt::Seq(stmts) => stmts.iter().for_each(|s| s.visit(visitor)),
            Stmt::For(for_stmt) => visitor.visit_for(for_stmt),
            Stmt::Block(block_stmt) => visitor.visit_block(block_stmt),
            Stmt::Store(store_stmt) => visitor.visit_store(store_stmt),
            Stmt::Evaluate(expr) => visitor.visit_expr(expr),
        }
    }
}

#[allow(unused)]
pub trait StmtVisitor: Sized {
    fn visit_for(&mut self, for_stmt: &ForStmt) {
        for_stmt.body.visit(self);
        self.handle_for(for_stmt);
    }

    fn visit_block(&mut self, block_stmt: &BlockStmt) {
        block_stmt.block.body.visit(self);
        if let Some(init) = &block_stmt.block.init {
            init.visit(self);
        }
        self.handle_block(block_stmt);
    }

    fn visit_store(&mut self, store_stmt: &StoreStmt) {
        self.handle_store(store_stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        self.handle_expr(expr);
    }

    fn handle_for(&mut self, for_stmt: &ForStmt) {}

    fn handle_block(&mut self, block_stmt: &BlockStmt) {}

    fn handle_store(&mut self, store_stmt: &StoreStmt) {}

    fn handle_expr(&mut self, expr: &Expr) {}
}
