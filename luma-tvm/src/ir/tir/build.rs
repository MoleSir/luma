use crate::ir::tir::{
    AttrValue, Block, BlockStmt, Buffer, BufferId, DataType, Error, Expr, ForKind, ForStmt, Function, IterVar, Param, ParamKind, Result,
    Stmt, Var,
};
use std::collections::HashMap;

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
    // (block axis, iter_value)
    axes: Vec<(IterVar, Expr)>,
    init: Option<Stmt>,
    alloc_buffers: Vec<Buffer>,
    predicate: Option<Expr>,
    body: Option<Stmt>,
}

impl BlockBuilder {
    pub fn new() -> Self {
        Self { axes: Vec::new(), init: None, alloc_buffers: Vec::new(), predicate: None, body: None }
    }

    pub fn spatial_axis(&mut self, name: impl Into<String>, len: usize, value: impl Into<Expr>) -> Var {
        let iter = IterVar::spatial(name, len);
        let var = iter.var.clone();
        self.axes.push((iter, value.into()));
        var
    }

    pub fn reduce_axis(&mut self, name: impl Into<String>, len: usize, value: impl Into<Expr>) -> Var {
        let iter = IterVar::reduce(name, len);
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

    pub fn build(self, name: impl Into<String>) -> Result<Stmt> {
        let name = name.into();
        let BlockBuilder { axes, init, alloc_buffers, predicate, body } = self;

        // 取出 body 计算部分
        let body = body.ok_or_else(|| Error::MissingBody(name.clone()))?;

        // 拆开对应的 itervar 和 expr
        let mut domains = HashMap::new();
        let mut iter_vars = Vec::with_capacity(axes.len());
        let mut iter_values = Vec::with_capacity(axes.len());
        for (iter, value) in axes {
            domains.insert(iter.var.id, iter.len);
            iter_vars.push(iter);
            iter_values.push(value);
        }

        let block = Block { name, iter_vars, body: Box::new(body), init: init.map(Box::new), alloc_buffers };

        Ok(Stmt::Block(BlockStmt { iter_values, predicate: predicate.unwrap_or(Expr::boolean(true)), block: Box::new(block) }))
    }
}

impl Default for BlockBuilder {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Function builder
// =============================================================================

pub struct FunctionBuilder {
    name: String,
    params: Vec<Param>,
    buffers: HashMap<BufferId, Buffer>,
    attrs: HashMap<String, AttrValue>,
}

impl FunctionBuilder {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into(), params: Vec::new(), buffers: HashMap::new(), attrs: HashMap::new() }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Declare an input tensor parameter and return its buffer handle.
    pub fn param(&mut self, name: impl Into<String>, shape: impl IntoIterator<Item = usize>, dtype: DataType) -> Buffer {
        let buffer = Buffer::new(name, shape, dtype);
        let index = self.params.len();
        self.params.push(Param::new(index, ParamKind::Input(buffer.clone())));
        self.buffers.insert(buffer.id, buffer.clone());
        buffer
    }

    /// Declare an output tensor parameter and return its buffer handle.
    pub fn output_param(&mut self, name: impl Into<String>, shape: impl IntoIterator<Item = usize>, dtype: DataType) -> Buffer {
        let buffer = Buffer::new(name, shape, dtype);
        let index = self.params.len();
        self.params.push(Param::new(index, ParamKind::Output(buffer.clone())));
        self.buffers.insert(buffer.id, buffer.clone());
        buffer
    }

    /// Declare a scalar parameter.
    pub fn scalar_param(&mut self, name: impl Into<String>, dtype: DataType) -> Var {
        let var = Var::new(name, dtype);
        let index = self.params.len();
        self.params.push(Param::new(index, ParamKind::Scalar(var.clone())));
        var
    }

    /// Allocate a buffer visible in the function, e.g. for a shared-memory
    /// staging buffer.
    pub fn alloc_buffer(&mut self, name: impl Into<String>, shape: impl IntoIterator<Item = usize>, dtype: DataType) -> Buffer {
        let buffer = Buffer::new(name, shape, dtype);
        self.buffers.insert(buffer.id, buffer.clone());
        buffer
    }

    pub fn buffer(&self, id: BufferId) -> Option<&Buffer> {
        self.buffers.get(&id)
    }

    pub fn buffers(&self) -> &HashMap<BufferId, Buffer> {
        &self.buffers
    }

    pub fn set_attr(&mut self, key: impl Into<String>, value: AttrValue) {
        self.attrs.insert(key.into(), value);
    }

    pub fn finish(mut self, body: Stmt) -> Function {
        let alloc_buffers = body.collect_buffers();
        for (id, buffer) in alloc_buffers {
            self.buffers.entry(id).or_insert(buffer);
        }

        self.attrs.entry("global_symbol".to_string()).or_insert_with(|| AttrValue::String(self.name.clone()));

        Function { params: self.params, buffers: self.buffers, attrs: self.attrs, body }
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::tir::BinaryOp;

    fn gemm_buffers() -> (Buffer, Buffer, Buffer) {
        (
            Buffer::new("A", [128, 128], DataType::Float32),
            Buffer::new("B", [128, 128], DataType::Float32),
            Buffer::new("C", [128, 128], DataType::Float32),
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
        let a = func_builder.param("A", [128, 128], DataType::Float32);
        let b = func_builder.param("B", [128, 128], DataType::Float32);
        let c = func_builder.output_param("C", [128, 128], DataType::Float32);

        let body = grid([("i", 128), ("j", 128), ("k", 128)], |[i, j, k]| {
            let mut builder = BlockBuilder::new();
            let vi = builder.spatial_axis("vi", 128, i);
            let vj = builder.spatial_axis("vj", 128, j);
            let vk = builder.reduce_axis("vk", 128, k);
            builder.init(c.store([&vi, &vj], 0.0f32)).body(c.store([&vi, &vj], a.load([&vi, &vk]) * b.load([&vk, &vj])));
            builder.build("C").unwrap()
        });

        let func = func_builder.finish(body);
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
        let b = func_builder.param("B", [4], DataType::Float32);
        let n = func_builder.scalar_param("n", DataType::Int32);
        let a = func_builder.output_param("A", [4], DataType::Float32);
        let body = grid([("i", 4)], |[i]| a.store([i], b.load([i]) + n.expr()));
        let func = func_builder.finish(body);

        assert!(matches!(func.params[0].kind, ParamKind::Input(_)));
        assert!(matches!(func.params[1].kind, ParamKind::Scalar(_)));
        assert!(matches!(func.params[2].kind, ParamKind::Output(_)));
        assert_eq!(func.params[2].buffer().unwrap().ty.shape, vec![4]);
        assert_eq!(func.params[1].var().unwrap().dtype, DataType::Int32);
    }
}
