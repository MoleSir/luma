use crate::ir::tirx::{
    Block, BlockStmt, Buffer, BufferKind, Error, Expr, ForKind, ForStmt, Function, IterType, IterVar, Param, ParamKind, Result, Stmt, Var,
};
use crate::ir::{AttrValue, DType, Shape};
use std::collections::{HashMap, HashSet};

/// Build a nested loop nest. `f` receives the loop variables in order.
pub fn grid<F, const N: usize>(dims: [(&str, usize); N], f: F) -> Stmt
where
    F: FnOnce(&[Var; N]) -> Stmt,
{
    grid_kind(ForKind::Serial, dims, f)
}

pub fn grid_kind<F, const N: usize>(kind: ForKind, dims: [(&str, usize); N], f: F) -> Stmt
where
    F: FnOnce(&[Var; N]) -> Stmt,
{
    let vars: [Var; N] = dims.map(|(name, _)| Var::index(name));
    let mut stmt = f(&vars);
    for (var, (_, len)) in vars.into_iter().zip(dims).rev() {
        stmt = Stmt::For(ForStmt { kind, var, len, body: Box::new(stmt) });
    }
    stmt
}

// =============================================================================
// Block builder with automatic read/write region inference
// =============================================================================

pub struct BlockBuilder {
    name: String,
    // (block axis, iter_value)
    axes: Vec<(IterVar, Expr)>,
    init: Option<Stmt>,
    alloc_buffers: Vec<Buffer>,
    predicate: Option<Expr>,
    body: Option<Stmt>,
}

impl BlockBuilder {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into(), axes: Vec::new(), init: None, alloc_buffers: Vec::new(), predicate: None, body: None }
    }

    pub fn axis_remap<const N: usize, S, E>(&mut self, names: [S; N], kinds: [IterType; N], lens: [usize; N], values: [E; N]) -> [Var; N] 
    where   
        S: Into<String>,
        E: Into<Expr>,
    {
        let mut names = names.into_iter();
        let mut kinds = kinds.into_iter();
        let mut lens = lens.into_iter();
        let mut values = values.into_iter();
    
        std::array::from_fn(|_| {
            self.axis(
                names.next().unwrap().into(),
                kinds.next().unwrap(),
                lens.next().unwrap(),
                values.next().unwrap().into(),
            )
        })
    }

    // TODO: axis_
    pub fn axis_spatial(&mut self, name: impl Into<String>, len: usize, value: impl Into<Expr>) -> Var {
        let iter = IterVar::spatial(name, len);
        let var = iter.var.clone();
        self.axes.push((iter, value.into()));
        var
    }

    pub fn axis_reduce(&mut self, name: impl Into<String>, len: usize, value: impl Into<Expr>) -> Var {
        let iter = IterVar::reduce(name, len);
        let var = iter.var.clone();
        self.axes.push((iter, value.into()));
        var
    }

    pub fn axis(&mut self, name: impl Into<String>, kind: IterType, len: usize, value: impl Into<Expr>) -> Var {
        let iter = IterVar::new(name, kind, len);
        let var = iter.var.clone();
        self.axes.push((iter, value.into()));
        var
    }

    /// The `T.init()` part of the block, typically used by reductions.
    pub fn init(&mut self, stmt: Stmt) -> &mut Self {
        self.init = Some(stmt);
        self
    }

    pub fn predicate(&mut self, predicate: impl Into<Expr>) -> &mut Self {
        self.predicate = Some(predicate.into());
        self
    }

    pub fn alloc_buffer(&mut self, buffer: Buffer) -> &mut Self {
        self.alloc_buffers.push(buffer);
        self
    }

    pub fn body(&mut self, stmt: Stmt) -> &mut Self {
        self.body = Some(stmt);
        self
    }

    pub fn build(self) -> Result<Stmt> {
        let BlockBuilder { name, axes, init, alloc_buffers, predicate, body } = self;

        // 取出 body 计算部分
        let body = body.ok_or_else(|| Error::MissingBody(name.to_string()))?;

        // 拆开对应的 itervar 和 expr
        let mut domains = HashMap::new();
        let mut iter_vars = Vec::with_capacity(axes.len());
        let mut iter_values = Vec::with_capacity(axes.len());
        for (iter, value) in axes {
            domains.insert(iter.var.clone(), iter.len);
            iter_vars.push(iter);
            iter_values.push(value);
        }

        let block = Block { name, iter_vars, body: Box::new(body), init: init.map(Box::new), alloc_buffers };

        Ok(Stmt::Block(BlockStmt { iter_values, predicate: predicate.unwrap_or(Expr::boolean(true)), block: Box::new(block) }))
    }
}

// =============================================================================
// Function builder
// =============================================================================

pub struct FunctionBuilder {
    name: String,
    params: Vec<Param>,
    buffers: HashSet<Buffer>,
    attrs: HashMap<String, AttrValue>,
}

impl FunctionBuilder {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into(), params: Vec::new(), buffers: HashSet::new(), attrs: HashMap::new() }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Declare an input tensor parameter and return its buffer handle.
    pub fn param_tensor(&mut self, name: impl Into<String>, shape: impl Into<Shape>, dtype: DType) -> Buffer {
        let buffer = Buffer::new_param(name, shape, dtype);
        let index = self.params.len();
        self.params.push(Param::new(index, ParamKind::Input(buffer.clone())));
        self.buffers.insert(buffer.clone());
        buffer
    }

    /// Declare an output tensor parameter and return its buffer handle.
    pub fn param_output(&mut self, name: impl Into<String>, shape: impl Into<Shape>, dtype: DType) -> Buffer {
        let buffer = Buffer::new_param(name, shape, dtype);
        let index = self.params.len();
        self.params.push(Param::new(index, ParamKind::Output(buffer.clone())));
        self.buffers.insert(buffer.clone());
        buffer
    }

    /// Declare a scalar parameter.
    pub fn param_scalar(&mut self, name: impl Into<String>, vtype: impl Into<crate::ir::VarType>) -> Var {
        let var = Var::new(name, vtype);
        let index = self.params.len();
        self.params.push(Param::new(index, ParamKind::Scalar(var.clone())));
        var
    }

    /// Allocate a function-scoped local buffer.
    pub fn alloc_buffer(&mut self, name: impl Into<String>, shape: impl Into<Shape>, dtype: DType) -> Buffer {
        let buffer = Buffer::new_local(name, shape, dtype);
        self.buffers.insert(buffer.clone());
        buffer
    }

    /// Allocate a function-scoped buffer with an explicit kind.
    pub fn alloc_buffer_kind(&mut self, name: impl Into<String>, shape: impl Into<Shape>, dtype: DType, kind: BufferKind) -> Buffer {
        let buffer = Buffer::new(name, shape, dtype, kind);
        self.buffers.insert(buffer.clone());
        buffer
    }

    pub fn buffers(&self) -> &HashSet<Buffer> {
        &self.buffers
    }

    pub fn set_attr(&mut self, key: impl Into<String>, value: AttrValue) {
        self.attrs.insert(key.into(), value);
    }

    pub fn build(mut self, body: Stmt) -> Function {
        let alloc_buffers = body.collect_buffers();
        for buffer in alloc_buffers {
            self.buffers.insert(buffer);
        }

        Function { name: self.name, params: self.params, buffers: self.buffers, attrs: self.attrs, body }
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BinaryOp, VarType};

    fn gemm_buffers() -> (Buffer, Buffer, Buffer) {
        (
            Buffer::new_param("A", [128, 128], DType::F32),
            Buffer::new_param("B", [128, 128], DType::F32),
            Buffer::new_param("C", [128, 128], DType::F32),
        )
    }

    #[test]
    fn expr_operator_overloads() {
        let (a, _, _) = gemm_buffers();
        let i = Var::index("i");
        let expr = a.load([&i, &i]) * 2.0f32 + 1.0f32;

        match expr {
            Expr::Binary { op: BinaryOp::Add, lhs, rhs } => {
                assert!(matches!(*lhs, Expr::Binary { op: BinaryOp::Mul, .. }));
                assert!(matches!(*rhs, Expr::FloatImm { value, .. } if value == 1.0));
            }
            other => panic!("unexpected expression: {other:?}"),
        }
    }

    #[test]
    fn gemm_prints_as_tvmscript() {
        let mut func_builder = FunctionBuilder::new("main");
        let a = func_builder.param_tensor("A", [128, 128], DType::F32);
        let b = func_builder.param_tensor("B", [128, 128], DType::F32);
        let c = func_builder.param_output("C", [128, 128], DType::F32);

        let body = grid([("i", 128), ("j", 128), ("k", 128)], |[i, j, k]| {
            let mut builder = BlockBuilder::new("C");
            let vi = builder.axis_spatial("vi", 128, i);
            let vj = builder.axis_spatial("vj", 128, j);
            let vk = builder.axis_reduce("vk", 128, k);
            builder.init(c.store([&vi, &vj], 0.0f32)).body(c.store([&vi, &vj], a.load([&vi, &vk]) * b.load([&vk, &vj])));
            builder.build().unwrap()
        });

        let func = func_builder.build(body);
        let text = func.to_string();

        assert!(text.contains("@T.prim_func"), "{text}");
        assert!(text.contains("def main("), "{text}");
        assert!(text.contains("A: T.Buffer((128, 128), \"float32\")"), "{text}");
        assert!(text.contains("T.axis.spatial(128, i)"), "{text}");
        assert!(text.contains("T.axis.reduce(128, k)"), "{text}");
        assert!(text.contains("with T.init():"), "{text}");
        assert!(text.contains("C[vi, vj] = A[vi, vk] * B[vk, vj]"), "{text}");
    }

    #[test]
    fn params_distinguish_roles() {
        let mut func_builder = FunctionBuilder::new("main");
        let b = func_builder.param_tensor("B", [4], DType::F32);
        let n = func_builder.param_scalar("n", DType::I32);
        let a = func_builder.param_output("A", [4], DType::F32);
        let body = grid([("i", 4)], |[i]| a.store([i], b.load([i]) + n.expr()));
        let func = func_builder.build(body);

        assert!(matches!(func.params[0].kind, ParamKind::Input(_)));
        assert!(matches!(func.params[1].kind, ParamKind::Scalar(_)));
        assert!(matches!(func.params[2].kind, ParamKind::Output(_)));
        assert_eq!(func.params[2].buffer().unwrap().shape().dims(), vec![4]);
        assert_eq!(func.params[1].var().unwrap().vtype, VarType::Data(DType::I32));
    }
}

#[cfg(test)]
mod view_tests {
    use super::*;

    #[test]
    fn build_collects_buffer_views_used_in_the_body() {
        let mut builder = FunctionBuilder::new("view");
        let base = builder.alloc_buffer("A", [2, 3], DType::F32);
        let view = base.reshape([3, 2]).unwrap();

        let body = grid([("i", 3), ("j", 2)], |[i, j]| view.store([i, j], 0.0f32));
        let func = builder.build(body);

        assert!(func.buffers.contains(&base));
        assert!(func.buffers.contains(&view));
        assert_eq!(base.data_ptr(), view.data_ptr());
    }
}
