use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};

use thiserror::Error;

use crate::ir::VarType;
use crate::ir::tir::{
    AttrValue, BinaryOp, BlockStmt, Buffer, BufferId, CmpOp, DType, Expr, FloatDType, FloatUnaryOp, ForKind, ForStmt, Function, IntDType,
    IterType, ParamKind, Stmt, UnaryOp, VarId,
};

#[derive(Debug, Error)]
pub enum RustError {
    #[error("unsupported dtype for Rust lowering: {0:?}")]
    UnsupportedDtype(DType),
    #[error("buffer {0:?} is not registered")]
    UnknownBuffer(BufferId),
    #[error("variable {0:?} is not bound")]
    UnknownVar(VarId),
    #[error("index count mismatch for buffer `{buffer}`: expected {expected}, got {got}")]
    IndexCountMismatch { buffer: String, expected: usize, got: usize },
    #[error("buffer `{0}` is too large to linearize")]
    BufferTooLarge(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("malformed IR: {0}")]
    MalformedIr(String),
}

pub type RustResult<T> = Result<T, RustError>;

#[derive(Clone, Debug)]
pub struct GenerateRust {
    pub source: String,
    pub needs_parallel: bool,
    pub needs_simd: bool,
}

pub fn generate_rust(func: &Function) -> RustResult<GenerateRust> {
    let mut printer = Printer::new(func);
    printer.begin()?;
    printer.stmt(&func.body)?;
    printer.end();
    let needs_parallel = printer.needs_parallel;
    let needs_simd = printer.needs_simd;
    Ok(GenerateRust { source: printer.out, needs_parallel, needs_simd })
}

#[derive(Clone)]
struct VarInfo {
    name: String,
}

#[derive(Clone)]
struct BufferInfo {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    strides: Vec<i64>,
}

impl BufferInfo {
    fn new(buffer: &Buffer) -> RustResult<Self> {
        Ok(Self {
            name: rust_buffer_name(buffer.id),
            dtype: buffer.ty.dtype,
            shape: buffer.ty.shape.dims().to_vec(),
            strides: row_major_strides(buffer.ty.shape.dims())?,
        })
    }

    fn total_len(&self) -> RustResult<usize> {
        self.shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| RustError::BufferTooLarge(self.name.clone()))
    }
}

pub struct Printer<'a> {
    func: &'a Function,
    out: String,
    indent: usize,
    needs_parallel: bool,
    needs_simd: bool,
    vars: HashMap<VarId, VarInfo>,
    buffers: HashMap<BufferId, BufferInfo>,
    active_buffers: Vec<BufferId>,
}

impl<'a> Printer<'a> {
    fn new(func: &'a Function) -> Self {
        Self {
            func,
            out: String::new(),
            indent: 0,
            needs_parallel: false,
            needs_simd: false,
            vars: HashMap::new(),
            buffers: HashMap::new(),
            active_buffers: Vec::new(),
        }
    }

    fn begin(&mut self) -> RustResult<()> {
        self.out.push_str("#[inline]\n");
        self.out.push_str("fn tir_floordiv(a: i64, b: i64) -> i64 {\n");
        self.out.push_str("    let q = a / b;\n");
        self.out.push_str("    if (a % b != 0) && ((a < 0) != (b < 0)) { q - 1 } else { q }\n");
        self.out.push_str("}\n\n");
        self.out.push_str("#[inline]\n");
        self.out.push_str("fn tir_floormod(a: i64, b: i64) -> i64 {\n");
        self.out.push_str("    a - tir_floordiv(a, b) * b\n");
        self.out.push_str("}\n\n");
        self.out.push_str("#[inline]\n");
        self.out.push_str("fn tir_erf(x: f32) -> f32 {\n");
        self.out.push_str("    let sign = if x < 0.0f32 { -1.0f32 } else { 1.0f32 };\n");
        self.out.push_str("    let x = x.abs();\n");
        self.out.push_str("    let t = 1.0f32 / (1.0f32 + 0.3275911f32 * x);\n");
        self.out.push_str("    let y = 1.0f32\n");
        self.out.push_str(
            "        - (((((1.061405429f32 * t - 1.453152027f32) * t) + 1.421413741f32) * t - 0.284496736f32) * t + 0.254829592f32)\n",
        );
        self.out.push_str("            * t\n");
        self.out.push_str("            * (-x * x).exp();\n");
        self.out.push_str("    sign * y\n");
        self.out.push_str("}\n\n");

        let function_name = match self.func.attrs.get("global_symbol") {
            Some(AttrValue::String(name)) => sanitize_ident(name),
            _ => "main".to_string(),
        };

        let mut buffers: Vec<(BufferId, Buffer)> = self.func.buffers.iter().map(|(id, buffer)| (*id, buffer.clone())).collect();
        for param in &self.func.params {
            if let ParamKind::Input(buffer) | ParamKind::Output(buffer) = &param.kind {
                buffers.push((buffer.id, buffer.clone()));
            }
        }
        for (id, buffer) in buffers {
            if let Entry::Vacant(entry) = self.buffers.entry(id) {
                entry.insert(BufferInfo::new(&buffer)?);
            }
        }

        let params = self.func.params.clone();
        let mut signature = Vec::new();
        let mut param_buffers = HashSet::new();
        for param in params.iter() {
            match &param.kind {
                ParamKind::Input(buffer) | ParamKind::Output(buffer) => {
                    param_buffers.insert(buffer.id);
                    let info = self.buffers.get(&buffer.id).cloned().ok_or(RustError::UnknownBuffer(buffer.id))?;
                    let elem = rust_elem_type(info.dtype)?;
                    let ty = if param.is_output() { format!("&mut [{}]", elem) } else { format!("&[{}]", elem) };
                    signature.push(format!("{}: {}", info.name, ty));
                }
                ParamKind::Scalar(var) => {
                    let ty = rust_scalar_type(var.vtype)?;
                    let name = rust_var_name(var.id);
                    signature.push(format!("{}: {}", name, ty));
                    self.vars.insert(var.id, VarInfo { name });
                }
            }
        }

        self.out.push_str(&format!("pub fn {}({}) {{\n", function_name, signature.join(", ")));
        self.indent += 1;

        // Function-level buffers declared with `FunctionBuilder::alloc_buffer`
        // are neither parameters nor block-local allocations.
        let mut block_buffers = HashSet::new();
        collect_block_alloc_buffers(&self.func.body, &mut block_buffers);
        let mut function_buffers: Vec<(BufferId, Buffer)> = self
            .func
            .buffers
            .iter()
            .filter(|(id, _)| !param_buffers.contains(*id) && !block_buffers.contains(*id))
            .map(|(id, buffer)| (*id, buffer.clone()))
            .collect();
        function_buffers.sort_by_key(|(id, _)| *id);
        for (id, _) in function_buffers {
            let info = self.buffers.get(&id).cloned().ok_or(RustError::UnknownBuffer(id))?;
            let elem = rust_elem_type(info.dtype)?;
            let zero = zero_literal(info.dtype)?;
            let len = info.total_len()?;
            self.line(&format!("let mut {}: Vec<{}> = vec![{}; {}];", info.name, elem, zero, len));
            self.active_buffers.push(id);
        }

        Ok(())
    }

    fn end(&mut self) {
        self.indent = self.indent.saturating_sub(1);
        self.out.push_str("}\n");
    }

    fn line(&mut self, text: &str) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
        self.out.push_str(text);
        self.out.push('\n');
    }

    fn stmt(&mut self, stmt: &Stmt) -> RustResult<()> {
        match stmt {
            Stmt::Seq(stmts) => {
                for stmt in stmts {
                    self.stmt(stmt)?;
                }
            }
            Stmt::For(for_) => self.emit_for(for_)?,
            Stmt::Block(br) => self.emit_block_stmt(br)?,
            Stmt::Store(store) => {
                let info = self.buffers.get(&store.buffer).cloned().ok_or(RustError::UnknownBuffer(store.buffer))?;
                let index = self.linear_index(&info, &store.indices)?;
                let value = self.expr(&store.value)?;
                self.line(&format!("{}[{} as usize] = {};", info.name, index, value));
            }
            Stmt::Evaluate(expr) => {
                let value = self.expr(expr)?;
                self.line(&format!("{};", value));
            }
        }
        Ok(())
    }

    fn emit_for(&mut self, for_: &ForStmt) -> RustResult<()> {
        match for_.kind {
            ForKind::Parallel => {
                self.needs_parallel = true;
                self.line("// ForKind::Parallel");
            }
            ForKind::Vectorized => {
                self.needs_simd = true;
                self.line("// ForKind::Vectorized");
            }
            ForKind::Unrolled => {
                self.line("// ForKind::Unrolled");
            }
            ForKind::Serial => {}
        }

        let var = rust_var_name(for_.var.id);
        self.line(&format!("for {var} in 0i64..({} as i64) {{", for_.len));
        self.vars.insert(for_.var.id, VarInfo { name: var });
        self.indent += 1;
        self.stmt(&for_.body)?;
        self.indent -= 1;
        self.line("}");
        self.vars.remove(&for_.var.id);
        Ok(())
    }

    fn emit_block_stmt(&mut self, br: &BlockStmt) -> RustResult<()> {
        self.line("{");
        self.indent += 1;

        let mut declared_buffers = Vec::new();
        for buffer in &br.block.alloc_buffers {
            if let Entry::Vacant(entry) = self.buffers.entry(buffer.id) {
                entry.insert(BufferInfo::new(buffer)?);
            }
            if !self.active_buffers.contains(&buffer.id) {
                let info = self.buffers.get(&buffer.id).cloned().ok_or(RustError::UnknownBuffer(buffer.id))?;
                let elem = rust_elem_type(info.dtype)?;
                let zero = zero_literal(info.dtype)?;
                let len = info.total_len()?;
                self.line(&format!("let mut {}: Vec<{}> = vec![{}; {}];", info.name, elem, zero, len));
                self.active_buffers.push(buffer.id);
                declared_buffers.push(buffer.id);
            }
        }

        if br.block.iter_vars.len() != br.iter_values.len() {
            return Err(RustError::MalformedIr(format!(
                "block `{}` has {} axes but {} iter_values",
                br.block.name,
                br.block.iter_vars.len(),
                br.iter_values.len()
            )));
        }

        let mut inserted_vars = Vec::new();
        for (iter, value) in br.block.iter_vars.iter().zip(&br.iter_values) {
            let name = rust_var_name(iter.var.id);
            let value = self.expr(value)?;
            self.line(&format!("let {}: i64 = {};", name, value));
            self.vars.insert(iter.var.id, VarInfo { name });
            inserted_vars.push(iter.var.id);
        }

        let predicate = self.expr(&br.predicate)?;
        let has_predicate = !matches!(&br.predicate, Expr::BoolImm(true));
        if has_predicate {
            self.line(&format!("if {} {{", predicate));
            self.indent += 1;
        }

        if let Some(init) = &br.block.init {
            let mut conditions = Vec::new();
            for (iter, value) in br.block.iter_vars.iter().zip(&br.iter_values) {
                if iter.iter_type == IterType::Reduce {
                    match value {
                        Expr::Var(id) if self.vars.contains_key(id) => {
                            conditions.push(format!("{} == 0", rust_var_name(*id)));
                        }
                        _ => {
                            return Err(RustError::Unsupported("init requires each reduce axis to map directly to a loop var".to_string()));
                        }
                    }
                }
            }
            if conditions.is_empty() {
                self.stmt(init)?;
            } else {
                self.line(&format!("if {} {{", conditions.join(" && ")));
                self.indent += 1;
                self.stmt(init)?;
                self.indent -= 1;
                self.line("}");
            }
        }

        self.stmt(&br.block.body)?;

        if has_predicate {
            self.indent -= 1;
            self.line("}");
        }

        for id in inserted_vars.into_iter().rev() {
            self.vars.remove(&id);
        }
        for _ in declared_buffers.into_iter().rev() {
            self.active_buffers.pop();
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn linear_index(&self, info: &BufferInfo, indices: &[Expr]) -> RustResult<String> {
        if indices.len() != info.shape.len() {
            return Err(RustError::IndexCountMismatch { buffer: info.name.clone(), expected: info.shape.len(), got: indices.len() });
        }

        let mut terms = Vec::new();
        for (index, stride) in indices.iter().zip(&info.strides) {
            if *stride == 0 {
                continue;
            }
            let index = self.expr(index)?;
            if *stride == 1 {
                terms.push(format!("({})", index));
            } else {
                terms.push(format!("({}i64 * ({}))", stride, index));
            }
        }
        if terms.is_empty() { Ok("0i64".to_string()) } else { Ok(terms.join(" + ")) }
    }

    fn expr(&self, expr: &Expr) -> RustResult<String> {
        match expr {
            Expr::IntImm { dtype, value } => int_literal(*dtype, *value),
            Expr::FloatImm { dtype, value } => float_literal(*dtype, *value),
            Expr::Index(value) => Ok(format!("{}i64", value)),
            Expr::BoolImm(value) => Ok(if *value { "true".to_string() } else { "false".to_string() }),
            Expr::Var(id) => self.vars.get(id).map(|info| info.name.clone()).ok_or(RustError::UnknownVar(*id)),
            Expr::BufferLoad { buffer, indices, .. } => {
                let info = self.buffers.get(buffer).ok_or(RustError::UnknownBuffer(*buffer))?;
                let index = self.linear_index(info, indices)?;
                Ok(format!("{}[{} as usize]", info.name, index))
            }
            Expr::Binary { op, lhs, rhs } => {
                let lhs = self.expr(lhs)?;
                let rhs = self.expr(rhs)?;
                match op {
                    BinaryOp::Add => Ok(format!("({lhs} + {rhs})")),
                    BinaryOp::Sub => Ok(format!("({lhs} - {rhs})")),
                    BinaryOp::Mul => Ok(format!("({lhs} * {rhs})")),
                    BinaryOp::Div => Ok(format!("({lhs} / {rhs})")),
                    BinaryOp::FloorDiv => Ok(format!("tir_floordiv(({lhs}) as i64, ({rhs}) as i64)")),
                    BinaryOp::Mod => Ok(format!("tir_floormod(({lhs}) as i64, ({rhs}) as i64)")),
                    BinaryOp::Max => Ok(format!("(if ({lhs}) > ({rhs}) {{ {lhs} }} else {{ {rhs} }})")),
                    BinaryOp::Min => Ok(format!("(if ({lhs}) < ({rhs}) {{ {lhs} }} else {{ {rhs} }})")),
                    BinaryOp::And => Ok(format!("({lhs} && {rhs})")),
                    BinaryOp::Or => Ok(format!("({lhs} || {rhs})")),
                    BinaryOp::Xor => Ok(format!("({lhs} ^ {rhs})")),
                }
            }
            Expr::Unary { op, value } => {
                let value = self.expr(value)?;
                match op {
                    UnaryOp::Neg => Ok(format!("(-{value})")),
                    UnaryOp::Not => Ok(format!("(!{value})")),
                    UnaryOp::Float(op) => float_unary_expr(*op, &value),
                }
            }
            Expr::Cmp { op, lhs, rhs } => {
                let op = match op {
                    CmpOp::Lt => "<",
                    CmpOp::Le => "<=",
                    CmpOp::Gt => ">",
                    CmpOp::Ge => ">=",
                    CmpOp::Eq => "==",
                    CmpOp::Ne => "!=",
                };
                Ok(format!("({} {} {})", self.expr(lhs)?, op, self.expr(rhs)?))
            }
            Expr::Select { cond, true_value, false_value } => {
                Ok(format!("(if {} {{ {} }} else {{ {} }})", self.expr(cond)?, self.expr(true_value)?, self.expr(false_value)?))
            }
            Expr::Cast { vtype, value } => {
                let value = self.expr(value)?;
                match vtype {
                    VarType::Data(DType::Bool) => Ok(format!("((({}) as u8) != 0)", value)),
                    _ => {
                        let ty = rust_scalar_type(*vtype)?;
                        Ok(format!("(({}) as {})", value, ty))
                    }
                }
            }
        }
    }
}

fn rust_elem_type(dtype: DType) -> RustResult<&'static str> {
    match dtype {
        DType::Bool => Ok("bool"),
        DType::I32 => Ok("i32"),
        DType::U8 => Ok("u8"),
        DType::U32 => Ok("u32"),
        DType::F32 => Ok("f32"),
        DType::F64 => Ok("f64"),
        DType::F16 | DType::BF16 => Err(RustError::UnsupportedDtype(dtype)),
    }
}

fn rust_scalar_type(vtype: VarType) -> RustResult<&'static str> {
    match vtype {
        VarType::Index => Ok("i64"),
        VarType::Data(dtype) => rust_elem_type(dtype),
    }
}

fn int_literal(dtype: IntDType, value: i64) -> RustResult<String> {
    match dtype {
        IntDType::I32 => {
            if value == i32::MIN as i64 {
                Ok("i32::MIN".to_string())
            } else {
                Ok(format!("{}i32", value))
            }
        }
        IntDType::U8 => Ok(format!("(({}) as u8)", value)),
        IntDType::U32 => Ok(format!("(({}) as u32)", value)),
    }
}

fn float_literal(dtype: FloatDType, value: f64) -> RustResult<String> {
    match dtype {
        FloatDType::F32 => {
            if value.is_nan() {
                Ok("f32::NAN".to_string())
            } else if value.is_infinite() {
                Ok(if value.is_sign_negative() { "f32::NEG_INFINITY".to_string() } else { "f32::INFINITY".to_string() })
            } else {
                Ok(format!("{:?}f32", value))
            }
        }
        FloatDType::F64 => {
            if value.is_nan() {
                Ok("f64::NAN".to_string())
            } else if value.is_infinite() {
                Ok(if value.is_sign_negative() { "f64::NEG_INFINITY".to_string() } else { "f64::INFINITY".to_string() })
            } else {
                Ok(format!("{:?}f64", value))
            }
        }
        FloatDType::F16 => Err(RustError::UnsupportedDtype(DType::F16)),
        FloatDType::BF16 => Err(RustError::UnsupportedDtype(DType::BF16)),
    }
}

fn float_unary_expr(op: FloatUnaryOp, value: &str) -> RustResult<String> {
    let f32_lit = |value: f64| float_literal(FloatDType::F32, value);
    Ok(match op {
        FloatUnaryOp::Exp => format!("({value}).exp()"),
        FloatUnaryOp::Ln => format!("({value}).ln()"),
        FloatUnaryOp::Sin => format!("({value}).sin()"),
        FloatUnaryOp::Cos => format!("({value}).cos()"),
        FloatUnaryOp::Tanh => format!("({value}).tanh()"),
        FloatUnaryOp::Sqr => format!("(({value}) * ({value}))"),
        FloatUnaryOp::Sqrt => format!("({value}).sqrt()"),
        FloatUnaryOp::Recip => format!("(1.0f32 / ({value}))"),
        FloatUnaryOp::Gelu => {
            let half = f32_lit(0.5)?;
            let sqrt_2_over_pi = f32_lit(0.797_884_560_802_865_4)?;
            let coef = f32_lit(0.044715)?;
            format!(
                "(({half} * ({value})) * (1.0f32 + ({sqrt_2_over_pi} * (({value}) + {coef} * (({value}) * ({value}) * ({value})))).tanh()))"
            )
        }
        FloatUnaryOp::GeluErf => {
            let half = f32_lit(0.5)?;
            let frac_1_sqrt_2 = f32_lit(std::f64::consts::FRAC_1_SQRT_2)?;
            format!("(({half} * ({value})) * (1.0f32 + tir_erf(({value}) * {frac_1_sqrt_2})))")
        }
        FloatUnaryOp::Erf => format!("tir_erf({value})"),
        FloatUnaryOp::Relu => format!("(if ({value}) < 0.0f32 {{ 0.0f32 }} else {{ ({value}) }})"),
        FloatUnaryOp::LeakyRelu(slope) => {
            let slope = f32_lit(slope)?;
            format!("(if ({value}) > 0.0f32 {{ ({value}) }} else {{ ({value}) * {slope} }})")
        }
        FloatUnaryOp::Silu => format!("(({value}) / (1.0f32 + (-({value})).exp()))"),
        FloatUnaryOp::Sigmoid => format!("(1.0f32 / (1.0f32 + (-({value})).exp()))"),
        FloatUnaryOp::Floor => format!("({value}).floor()"),
        FloatUnaryOp::Ceil => format!("({value}).ceil()"),
        FloatUnaryOp::Round => format!("({value}).round()"),
    })
}

fn zero_literal(dtype: DType) -> RustResult<&'static str> {
    match dtype {
        DType::Bool => Ok("false"),
        DType::I32 => Ok("0i32"),
        DType::U8 => Ok("0u8"),
        DType::U32 => Ok("0u32"),
        DType::F32 => Ok("0.0f32"),
        DType::F64 => Ok("0.0f64"),
        DType::F16 | DType::BF16 => Err(RustError::UnsupportedDtype(dtype)),
    }
}

fn collect_block_alloc_buffers(stmt: &Stmt, buffers: &mut HashSet<BufferId>) {
    match stmt {
        Stmt::Seq(stmts) => {
            for stmt in stmts {
                collect_block_alloc_buffers(stmt, buffers);
            }
        }
        Stmt::For(for_) => collect_block_alloc_buffers(&for_.body, buffers),
        Stmt::Block(br) => {
            for buffer in &br.block.alloc_buffers {
                buffers.insert(buffer.id);
            }
            collect_block_alloc_buffers(&br.block.body, buffers);
            if let Some(init) = &br.block.init {
                collect_block_alloc_buffers(init, buffers);
            }
        }
        Stmt::Store(_) | Stmt::Evaluate(_) => {}
    }
}

fn row_major_strides(shape: &[usize]) -> RustResult<Vec<i64>> {
    let mut strides = vec![0i64; shape.len()];
    let mut stride = 1i64;
    for index in (0..shape.len()).rev() {
        strides[index] = stride;
        let dim = i64::try_from(shape[index]).map_err(|_| RustError::BufferTooLarge(format!("shape {shape:?}")))?;
        stride = stride.checked_mul(dim).ok_or_else(|| RustError::BufferTooLarge(format!("shape {shape:?}")))?;
    }
    Ok(strides)
}

fn rust_buffer_name(id: BufferId) -> String {
    format!("b{}", id.0)
}

fn rust_var_name(id: VarId) -> String {
    format!("v{}", id.0)
}

fn sanitize_ident(name: &str) -> String {
    let mut out = String::new();
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("kernel");
    }
    if out.as_bytes()[0].is_ascii_digit() {
        out.insert(0, '_');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::tir::{BlockBuilder, FunctionBuilder, grid};

    fn matmul_func() -> Function {
        let mut func_builder = FunctionBuilder::new("main");
        let a = func_builder.param("A", [4, 4], DType::F32);
        let b = func_builder.param("B", [4, 4], DType::F32);
        let c = func_builder.output_param("C", [4, 4], DType::F32);

        let body = grid([("i", 4), ("j", 4), ("k", 4)], |[i, j, k]| {
            let mut builder = BlockBuilder::new();
            let vi = builder.spatial_axis("vi", 4, i);
            let vj = builder.spatial_axis("vj", 4, j);
            let vk = builder.reduce_axis("vk", 4, k);
            builder
                .init(c.store([&vi, &vj], 0.0f32))
                .body(c.store([&vi, &vj], c.load([&vi, &vj]) + a.load([&vi, &vk]) * b.load([&vk, &vj])));
            builder.build("C").unwrap()
        });

        func_builder.finish(body)
    }

    #[test]
    fn row_major_strides_are_correct() {
        assert_eq!(row_major_strides(&[2, 3, 4]).unwrap(), vec![12, 4, 1]);
        assert_eq!(row_major_strides(&[5]).unwrap(), vec![1]);
        assert!(row_major_strides(&[]).unwrap().is_empty());
    }

    #[test]
    fn generates_matmul_rust() {
        let func = matmul_func();
        let out = generate_rust(&func).unwrap();
        assert!(out.source.contains("fn tir_floordiv"));
        assert!(out.source.contains("pub fn main("));
        assert!(out.source.contains("&[f32]"));
        assert!(out.source.contains("&mut [f32]"));
        assert!(out.source.contains("for v"));
        assert!(out.source.contains(" == 0 {"));
        assert!(!out.needs_parallel);
        assert!(!out.needs_simd);
    }

    #[test]
    fn lowers_scalar_param() {
        let mut func_builder = FunctionBuilder::new("main");
        let n = func_builder.scalar_param("n", VarType::Index);
        let func = func_builder.finish(Stmt::Evaluate(Expr::var(&n)));
        let out = generate_rust(&func).unwrap();
        assert!(out.source.contains(": i64"));
    }

    #[test]
    fn rejects_unsupported_dtype() {
        let mut func_builder = FunctionBuilder::new("main");
        let _a = func_builder.param("A", [2, 2], DType::F16);
        let func = func_builder.finish(Stmt::Evaluate(Expr::index(0)));
        assert!(matches!(generate_rust(&func), Err(RustError::UnsupportedDtype(DType::F16))));
    }

    #[test]
    fn rejects_wrong_index_count() {
        let mut func_builder = FunctionBuilder::new("main");
        let a = func_builder.param("A", [2, 2], DType::F32);
        let func = func_builder.finish(Stmt::Evaluate(a.load([0usize])));
        assert!(matches!(generate_rust(&func), Err(RustError::IndexCountMismatch { .. })));
    }
}
