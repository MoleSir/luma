use super::Expr;

impl Expr {
    /// Visit this expression tree without modifying it.
    pub fn visit<V: ExprVisitor>(&self, visitor: &mut V) {
        visitor.visit_expr(self);
    }

    /// Consume this expression tree and return a rewritten one.
    pub fn rewrite<V: ExprMutator>(self, mutator: &mut V) -> Expr {
        mutator.visit_expr(self)
    }
}

/// Read-only visitor for a Relax expression tree.
///
/// Children are visited first, then `handle_expr` is called.
pub trait ExprVisitor: Sized {
    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Value(_) => {}
            Expr::CallTir { args, .. } | Expr::Call { args, .. } => {
                for arg in args {
                    self.visit_expr(arg);
                }
            }
            Expr::Tuple(values) => {
                for value in values {
                    self.visit_expr(value);
                }
            }
            Expr::TupleGetItem { tuple, .. } => self.visit_expr(tuple),
        }

        self.handle_expr(expr);
    }

    fn handle_expr(&mut self, _: &Expr) {}
}

/// Functional mutator for a Relax expression tree.
///
/// Children are rewritten first, then `handle_expr` receives the rebuilt node
/// and returns the replacement.
pub trait ExprMutator: Sized {
    fn visit_expr(&mut self, expr: Expr) -> Expr {
        let expr = match expr {
            Expr::Value(_) => expr,
            Expr::CallTir { callee, args, out } => {
                Expr::CallTir { callee, args: args.into_iter().map(|arg| self.visit_expr(arg)).collect(), out }
            }
            Expr::Call { callee, args } => Expr::Call { callee, args: args.into_iter().map(|arg| self.visit_expr(arg)).collect() },
            Expr::Tuple(values) => Expr::Tuple(values.into_iter().map(|value| self.visit_expr(value)).collect()),
            Expr::TupleGetItem { tuple, index } => Expr::TupleGetItem { tuple: Box::new(self.visit_expr(*tuple)), index },
        };

        self.handle_expr(expr)
    }

    fn handle_expr(&mut self, expr: Expr) -> Expr {
        expr
    }
}

#[cfg(test)]
mod tests {
    use luma_tensor::DType;

    use crate::ir::relax::Value;

    use super::*;

    struct CountValues {
        values: usize,
    }

    impl ExprVisitor for CountValues {
        fn handle_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Value(_)) {
                self.values += 1;
            }
        }
    }

    #[test]
    fn visitor_uses_handle_expr() {
        let value = Value::new("v", DType::F16);
        let expr = Expr::Tuple(vec![value.expr(), Expr::Call { callee: "callee".to_string(), args: vec![value.expr()] }]);
        let mut visitor = CountValues { values: 0 };
        expr.visit(&mut visitor);
        assert_eq!(visitor.values, 2);
    }

    struct ReplaceValues {
        replaced: usize,
    }

    impl ExprMutator for ReplaceValues {
        fn handle_expr(&mut self, expr: Expr) -> Expr {
            match expr {
                Expr::Value(value) => {
                    self.replaced += 1;
                    Expr::Tuple(vec![Expr::Value(value)])
                }
                other => other,
            }
        }
    }

    #[test]
    fn mutator_returns_a_new_tree() {
        let value = Value::new("v", DType::F16);
        let expr = Expr::Tuple(vec![value.expr(), value.expr()]);
        let mut mutator = ReplaceValues { replaced: 0 };
        let rewritten = expr.rewrite(&mut mutator);
        assert_eq!(mutator.replaced, 2);
        assert!(matches!(rewritten, Expr::Tuple(values) if values.iter().all(|value| matches!(value, Expr::Tuple(_)))));
    }
}
