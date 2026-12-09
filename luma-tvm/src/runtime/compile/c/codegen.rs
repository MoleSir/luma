use super::error::{CCompileError, CCompileResult};
use crate::ir::VarType;
use crate::ir::tir::{
    BinaryOp, BlockStmt, Buffer, BufferId, CmpOp, DType, Expr, FloatDType, FloatUnaryOp, ForKind, ForStmt, Function, IntDType, IterType,
    ParamKind, Stmt, UnaryOp, VarId,
};
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug)]
pub struct GenerateC {
    pub source: String,
    /// The sanitized symbol name of the generated kernel function.
    pub function: String,
    pub needs_parallel: bool,
    pub needs_simd: bool,
}

pub fn generate_c(func: &Function) -> CCompileResult<GenerateC> {
    check_declared_buffers(func)?; // 复用？
    let mut printer = Printer::new(func);
    printer.begin()?;
    printer.stmt(&func.body)?;
    printer.end();
    Ok(GenerateC {
        source: printer.out,
        function: printer.function,
        needs_parallel: printer.needs_parallel,
        needs_simd: printer.needs_simd,
    })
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
    fn new(buffer: &Buffer) -> CCompileResult<Self> {
        Ok(Self {
            name: c_buffer_name(buffer.id),
            dtype: buffer.ty.dtype,
            shape: buffer.ty.shape.dims().to_vec(),
            strides: row_major_strides(buffer.ty.shape.dims())?,
        })
    }

    fn total_len(&self) -> CCompileResult<usize> {
        self.shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| CCompileError::BufferTooLarge(self.name.clone()))
    }
}

pub struct Printer<'a> {
    func: &'a Function,
    out: String,
    function: String,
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
            function: String::new(),
            indent: 0,
            needs_parallel: false,
            needs_simd: false,
            vars: HashMap::new(),
            buffers: HashMap::new(),
            active_buffers: Vec::new(),
        }
    }

    fn begin(&mut self) -> CCompileResult<()> {
        self.out
            .push_str("#include <stdint.h>\n#include <stdbool.h>\n#include <stdlib.h>\n#include <stdio.h>\n#include <math.h>\n\n");
        self.out.push_str("_Static_assert(sizeof(bool) == 1, \"luma-tvm requires 1-byte bool\");\n\n");
        self.out.push_str("static inline int64_t tir_floordiv(int64_t a, int64_t b) {\n");
        self.out.push_str("    int64_t q = a / b;\n");
        self.out.push_str("    if ((a % b != 0) && ((a < 0) != (b < 0))) q -= 1;\n");
        self.out.push_str("    return q;\n");
        self.out.push_str("}\n\n");
        self.out.push_str("static inline int64_t tir_floormod(int64_t a, int64_t b) {\n");
        self.out.push_str("    return a - tir_floordiv(a, b) * b;\n");
        self.out.push_str("}\n\n");

        let function_name = sanitize_ident(&self.func.name);
        if function_name == "tir_floordiv" || function_name == "tir_floormod" {
            return Err(CCompileError::ReservedSymbol(function_name));
        }
        self.function = function_name.clone();
        self.out.push_str(&format!("void {}(void** args) {{\n", function_name));
        self.indent += 1;

        // 内部申请的 buffer + 输入参数 buffer
        let mut buffers: Vec<(BufferId, Buffer)> = self.func.buffers.iter().map(|(id, buffer)| (*id, buffer.clone())).collect();
        for param in &self.func.params {
            if let ParamKind::Input(buffer) | ParamKind::Output(buffer) = &param.kind {
                buffers.push((buffer.id, buffer.clone()));
            }
        }

        // 记录到 Printer 的 buffers，记录这个函数用的所有 buffer（输入，内部构造）的信息
        for (id, buffer) in buffers {
            if let Entry::Vacant(entry) = self.buffers.entry(id) {
                entry.insert(BufferInfo::new(&buffer)?);
            }
        }

        let params = self.func.params.clone();
        if params.is_empty() {
            self.line("(void)args;");
        }

        // 处理参数，从可变参数列表中声明参数
        let mut param_buffers = HashSet::new();
        for (index, param) in params.iter().enumerate() {
            match &param.kind {
                ParamKind::Input(buffer) | ParamKind::Output(buffer) => {
                    param_buffers.insert(buffer.id);
                    // 获取输入 buffer 的信息，从 dtype 推理得到 c 语言中的类型字符串。
                    let info = self.buffers.get(&buffer.id).cloned().ok_or(CCompileError::UnknownBuffer(buffer.id))?;
                    let ctype = c_buffer_type(info.dtype)?;
                    // 根据是否为输入，增加 const 标记
                    let qualifier = if param.is_input() { "const " } else { "" };
                    // 从 args 的某个位置获取参数指针
                    self.line(&format!("{}{}* restrict {} = ({}{}*)args[{}];", qualifier, ctype, info.name, qualifier, ctype, index));
                }
                ParamKind::Scalar(var) => {
                    let ctype = c_scalar_type(var.vtype)?;
                    let name = c_var_name(var.id);
                    self.line(&format!("{} {} = *({}*)args[{}];", ctype, name, ctype, index));
                    self.vars.insert(var.id, VarInfo { name });
                }
            }
        }

        // Function-level buffers declared with `FunctionBuilder::alloc_buffer`
        // are neither parameters nor block-local allocations. Allocate them
        // for the whole function lifetime.
        // 收集函数中的申请的 Buffer，这些 Buffer 的内存需要 codegen 自己负责
        let mut block_buffers = HashSet::new();
        collect_alloc_buffers(&self.func.body, &mut block_buffers);
        let mut function_buffers: Vec<(BufferId, Buffer)> = self
            .func
            .buffers
            .iter()
            // buffers 中不属于 param 的，也不属于 block buffers
            .filter(|(id, _)| !param_buffers.contains(*id) && !block_buffers.contains(*id))
            .map(|(id, buffer)| (*id, buffer.clone()))
            .collect();

        function_buffers.sort_by_key(|(id, _)| *id);
        // 申请 Buffer
        for (id, _) in function_buffers {
            let info = self.buffers.get(&id).cloned().ok_or(CCompileError::UnknownBuffer(id))?;
            let ctype = c_buffer_type(info.dtype)?;
            let len = info.total_len()?.max(1);
            let bytes = len.checked_mul(dtype_size(info.dtype)?).ok_or_else(|| CCompileError::BufferTooLarge(info.name.clone()))?;
            // 生成 calloc 指令，以及错误检查
            self.line(&format!("{}* {} = ({}*)calloc((size_t){}, 1);", ctype, info.name, ctype, bytes));
            self.line(&format!(
                "if ({} == NULL) {{ fprintf(stderr, \"luma-tvm: out of memory allocating buffer {}\\n\"); abort(); }}",
                info.name, info.name
            ));

            // 模拟执行，生成代码后，对应的 buffer 就可以使用了！
            self.active_buffers.push(id);
        }

        Ok(())
    }

    fn end(&mut self) {
        // Block-local allocations are freed when their block ends, so anything
        // still active here belongs to the function scope.
        let active = self.active_buffers.clone();
        for id in active.iter().rev() {
            if let Some(info) = self.buffers.get(id) {
                self.line(&format!("free({});", info.name));
            }
        }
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

    fn stmt(&mut self, stmt: &Stmt) -> CCompileResult<()> {
        match stmt {
            Stmt::Seq(stmts) => {
                for stmt in stmts {
                    self.stmt(stmt)?;
                }
            }
            Stmt::For(for_) => self.emit_for(for_)?,
            Stmt::Block(br) => self.emit_block_stmt(br)?,
            Stmt::Store(store) => {
                let info = self.buffers.get(&store.buffer).cloned().ok_or(CCompileError::UnknownBuffer(store.buffer))?;
                let index = self.linear_index(&info, &store.indices)?;
                let value = self.expr(&store.value)?;
                self.line(&format!("{}[{}] = {};", info.name, index, value));
            }
            Stmt::Evaluate(expr) => {
                let value = self.expr(expr)?;
                self.line(&format!("{};", value));
            }
        }
        Ok(())
    }

    fn emit_for(&mut self, for_: &ForStmt) -> CCompileResult<()> {
        match for_.kind {
            ForKind::Parallel | ForKind::Bind(_) => {
                self.needs_parallel = true;
                self.line("#ifdef _OPENMP");
                self.line("#pragma omp parallel for");
                self.line("#endif");
            }
            ForKind::Vectorized => {
                self.needs_simd = true;
                self.line("#ifdef _OPENMP");
                self.line("#pragma omp simd");
                self.line("#endif");
            }
            ForKind::Unrolled => {
                self.line("#if defined(__GNUC__)");
                self.line("#pragma GCC unroll 4");
                self.line("#endif");
            }
            ForKind::Serial => {}
        }

        let var = c_var_name(for_.var.id);
        let len = i64::try_from(for_.len).map_err(|_| CCompileError::BufferTooLarge(format!("loop `{}`", for_.var.name)))?;
        self.line(&format!("for (int64_t {var} = 0; {var} < {len}LL; ++{var}) {{"));
        self.vars.insert(for_.var.id, VarInfo { name: var });
        self.indent += 1;
        self.stmt(&for_.body)?;
        self.indent -= 1;
        self.line("}");
        self.vars.remove(&for_.var.id);
        Ok(())
    }

    fn emit_block_stmt(&mut self, br: &BlockStmt) -> CCompileResult<()> {
        self.line("{");
        self.indent += 1;

        let mut declared_buffers = Vec::new();
        for buffer in &br.block.alloc_buffers {
            if let Entry::Vacant(entry) = self.buffers.entry(buffer.id) {
                entry.insert(BufferInfo::new(buffer)?);
            }
            if !self.active_buffers.contains(&buffer.id) {
                let info = self.buffers.get(&buffer.id).cloned().ok_or(CCompileError::UnknownBuffer(buffer.id))?;
                let ctype = c_buffer_type(info.dtype)?;
                let len = info.total_len()?.max(1);
                let bytes = len.checked_mul(dtype_size(info.dtype)?).ok_or_else(|| CCompileError::BufferTooLarge(info.name.clone()))?;
                self.line(&format!("{}* {} = ({}*)calloc((size_t){}, 1);", ctype, info.name, ctype, bytes));
                self.line(&format!(
                    "if ({} == NULL) {{ fprintf(stderr, \"luma-tvm: out of memory allocating buffer {}\\n\"); abort(); }}",
                    info.name, info.name
                ));
                self.active_buffers.push(buffer.id);
                declared_buffers.push(buffer.id);
            }
        }

        if br.block.iter_vars.len() != br.iter_values.len() {
            return Err(CCompileError::MalformedIr(format!(
                "block `{}` has {} axes but {} iter_values",
                br.block.name,
                br.block.iter_vars.len(),
                br.iter_values.len()
            )));
        }

        let mut inserted_vars = Vec::new();
        for (iter, value) in br.block.iter_vars.iter().zip(&br.iter_values) {
            let name = c_var_name(iter.var.id);
            let value = self.expr(value)?;
            self.line(&format!("int64_t {} = {};", name, value));
            self.vars.insert(iter.var.id, VarInfo { name });
            inserted_vars.push(iter.var.id);
        }

        let predicate = self.expr(&br.predicate)?;
        let has_predicate = !matches!(&br.predicate, Expr::BoolImm(true));
        if has_predicate {
            self.line(&format!("if ({}) {{", predicate));
            self.indent += 1;
        }

        if let Some(init) = &br.block.init {
            let mut conditions = Vec::new();
            for (iter, value) in br.block.iter_vars.iter().zip(&br.iter_values) {
                if iter.iter_type == IterType::Reduce {
                    match value {
                        Expr::Var(id) if self.vars.contains_key(id) => {
                            conditions.push(format!("{} == 0", c_var_name(*id)));
                        }
                        _ => {
                            return Err(CCompileError::Unsupported(
                                "init requires each reduce axis to map directly to a loop var".to_string(),
                            ));
                        }
                    }
                }
            }
            if conditions.is_empty() {
                self.stmt(init)?;
            } else {
                self.line(&format!("if ({}) {{", conditions.join(" && ")));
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
        for id in declared_buffers.iter().rev() {
            let info = self.buffers.get(id).cloned().ok_or(CCompileError::UnknownBuffer(*id))?;
            self.line(&format!("free({});", info.name));
        }
        for _ in declared_buffers.into_iter().rev() {
            self.active_buffers.pop();
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn linear_index(&self, info: &BufferInfo, indices: &[Expr]) -> CCompileResult<String> {
        if indices.len() != info.shape.len() {
            return Err(CCompileError::IndexCountMismatch { buffer: info.name.clone(), expected: info.shape.len(), got: indices.len() });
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
                terms.push(format!("((int64_t){} * ({}))", stride, index));
            }
        }
        if terms.is_empty() { Ok("0".to_string()) } else { Ok(terms.join(" + ")) }
    }

    fn expr(&self, expr: &Expr) -> CCompileResult<String> {
        match expr {
            Expr::IntImm { dtype, value } => int_literal(*dtype, *value),
            Expr::FloatImm { dtype, value } => float_literal(*dtype, *value),
            Expr::Index(value) => Ok(format!("{}LL", value)),
            Expr::BoolImm(value) => Ok(if *value { "true".to_string() } else { "false".to_string() }),
            Expr::Var(id) => self.vars.get(id).map(|info| info.name.clone()).ok_or(CCompileError::UnknownVar(*id)),
            Expr::BufferLoad { buffer, indices, .. } => {
                let info = self.buffers.get(buffer).ok_or(CCompileError::UnknownBuffer(*buffer))?;
                let index = self.linear_index(info, indices)?;
                Ok(format!("{}[{}]", info.name, index))
            }
            Expr::Binary { op, lhs, rhs } => {
                let lhs = self.expr(lhs)?;
                let rhs = self.expr(rhs)?;
                match op {
                    BinaryOp::Add => Ok(format!("({lhs} + {rhs})")),
                    BinaryOp::Sub => Ok(format!("({lhs} - {rhs})")),
                    BinaryOp::Mul => Ok(format!("({lhs} * {rhs})")),
                    BinaryOp::Div => Ok(format!("({lhs} / {rhs})")),
                    BinaryOp::FloorDiv => Ok(format!("tir_floordiv({lhs}, {rhs})")),
                    BinaryOp::Mod => Ok(format!("tir_floormod({lhs}, {rhs})")),
                    BinaryOp::Max => Ok(format!("(({lhs}) > ({rhs}) ? ({lhs}) : ({rhs}))")),
                    BinaryOp::Min => Ok(format!("(({lhs}) < ({rhs}) ? ({lhs}) : ({rhs}))")),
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
                Ok(format!("(({}) ? ({}) : ({}))", self.expr(cond)?, self.expr(true_value)?, self.expr(false_value)?))
            }
            Expr::Cast { vtype, value } => {
                let ctype = c_scalar_type(*vtype)?;
                Ok(format!("(({})({}))", ctype, self.expr(value)?))
            }
        }
    }
}

fn c_buffer_type(dtype: DType) -> CCompileResult<&'static str> {
    match dtype {
        DType::Bool => Ok("bool"),
        DType::I32 => Ok("int32_t"),
        DType::U8 => Ok("uint8_t"),
        DType::U32 => Ok("uint32_t"),
        DType::F32 => Ok("float"),
        DType::F64 => Ok("double"),
        DType::F16 | DType::BF16 => Err(CCompileError::UnsupportedDtype(dtype)),
    }
}

fn c_scalar_type(vtype: VarType) -> CCompileResult<&'static str> {
    match vtype {
        VarType::Index => Ok("int64_t"),
        VarType::Data(dtype) => c_buffer_type(dtype),
    }
}

fn int_literal(dtype: IntDType, value: i64) -> CCompileResult<String> {
    match dtype {
        IntDType::I32 => Ok(format!("{}", value)),
        IntDType::U8 => Ok(format!("((uint8_t){})", value)),
        IntDType::U32 => Ok(format!("((uint32_t){})", value)),
    }
}

fn float_literal(dtype: FloatDType, value: f64) -> CCompileResult<String> {
    match dtype {
        FloatDType::F32 => {
            if value.is_nan() {
                Ok("NAN".to_string())
            } else if value.is_infinite() {
                Ok(if value.is_sign_negative() { "-INFINITY".to_string() } else { "INFINITY".to_string() })
            } else {
                Ok(format!("{:?}f", value))
            }
        }
        FloatDType::F64 => {
            if value.is_nan() {
                Ok("NAN".to_string())
            } else if value.is_infinite() {
                Ok(if value.is_sign_negative() { "-INFINITY".to_string() } else { "INFINITY".to_string() })
            } else {
                Ok(format!("{:?}", value))
            }
        }
        FloatDType::F16 => Err(CCompileError::UnsupportedDtype(DType::F16)),
        FloatDType::BF16 => Err(CCompileError::UnsupportedDtype(DType::BF16)),
    }
}

fn float_unary_expr(op: FloatUnaryOp, value: &str) -> CCompileResult<String> {
    let f32_lit = |value: f64| float_literal(FloatDType::F32, value);
    Ok(match op {
        FloatUnaryOp::Exp => format!("expf({value})"),
        FloatUnaryOp::Ln => format!("logf({value})"),
        FloatUnaryOp::Sin => format!("sinf({value})"),
        FloatUnaryOp::Cos => format!("cosf({value})"),
        FloatUnaryOp::Tanh => format!("tanhf({value})"),
        FloatUnaryOp::Sqr => format!("(({value}) * ({value}))"),
        FloatUnaryOp::Sqrt => format!("sqrtf({value})"),
        FloatUnaryOp::Recip => format!("(1.0f / ({value}))"),
        FloatUnaryOp::Gelu => {
            let half = f32_lit(0.5)?;
            let sqrt_2_over_pi = f32_lit(0.797_884_560_802_865_4)?;
            let coef = f32_lit(0.044715)?;
            format!(
                "(({half} * ({value})) * (1.0f + tanhf({sqrt_2_over_pi} * (({value}) + {coef} * (({value}) * ({value}) * ({value}))))))"
            )
        }
        FloatUnaryOp::GeluErf => {
            let half = f32_lit(0.5)?;
            let frac_1_sqrt_2 = f32_lit(std::f64::consts::FRAC_1_SQRT_2)?;
            format!("(({half} * ({value})) * (1.0f + erff(({value}) * {frac_1_sqrt_2})))")
        }
        FloatUnaryOp::Erf => format!("erff({value})"),
        FloatUnaryOp::Relu => format!("(({value}) < 0.0f ? 0.0f : ({value}))"),
        FloatUnaryOp::LeakyRelu(slope) => {
            let slope = f32_lit(slope)?;
            format!("(({value}) > 0.0f ? ({value}) : (({value}) * {slope}))")
        }
        FloatUnaryOp::Silu => format!("(({value}) / (1.0f + expf(-({value}))))"),
        FloatUnaryOp::Sigmoid => format!("(1.0f / (1.0f + expf(-({value}))))"),
        FloatUnaryOp::Floor => format!("floorf({value})"),
        FloatUnaryOp::Ceil => format!("ceilf({value})"),
        FloatUnaryOp::Round => format!("roundf({value})"),
    })
}

fn row_major_strides(shape: &[usize]) -> CCompileResult<Vec<i64>> {
    let mut strides = vec![0i64; shape.len()];
    let mut stride = 1i64;
    for index in (0..shape.len()).rev() {
        strides[index] = stride;
        let dim = i64::try_from(shape[index]).map_err(|_| CCompileError::BufferTooLarge(format!("shape {shape:?}")))?;
        stride = stride.checked_mul(dim).ok_or_else(|| CCompileError::BufferTooLarge(format!("shape {shape:?}")))?;
    }
    Ok(strides)
}

fn c_buffer_name(id: BufferId) -> String {
    format!("b{}", id.0)
}

fn c_var_name(id: VarId) -> String {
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

fn dtype_size(dtype: DType) -> CCompileResult<usize> {
    match dtype {
        DType::Bool | DType::U8 => Ok(1),
        DType::I32 | DType::U32 | DType::F32 => Ok(4),
        DType::F64 => Ok(8),
        DType::F16 | DType::BF16 => Err(CCompileError::UnsupportedDtype(dtype)),
    }
}

/// Reject `BufferLoad`/`StoreStmt` references to buffers that are neither a
/// function parameter nor declared in a `BlockStmt::alloc_buffers`. Without
/// this check the generated C would refer to an undeclared identifier.
fn check_declared_buffers(func: &Function) -> CCompileResult<()> {
    // `Function::buffers` is the function-level buffer map: it contains
    // parameters, block `alloc_buffers`, and buffers declared through
    // `FunctionBuilder::alloc_buffer`. All of them are valid declarations;
    // codegen allocates the non-parameter/non-block ones at function entry.
    let mut declared: HashSet<BufferId> = func.buffers.keys().copied().collect();
    for param in &func.params {
        if let ParamKind::Input(buffer) | ParamKind::Output(buffer) = &param.kind {
            declared.insert(buffer.id);
        }
    }
    collect_alloc_buffers(&func.body, &mut declared);
    check_stmt_buffers(&func.body, &declared)
}

fn collect_alloc_buffers(stmt: &Stmt, declared: &mut HashSet<BufferId>) {
    match stmt {
        Stmt::Seq(stmts) => {
            for stmt in stmts {
                collect_alloc_buffers(stmt, declared);
            }
        }
        Stmt::For(for_) => collect_alloc_buffers(&for_.body, declared),
        Stmt::Block(br) => {
            for buffer in &br.block.alloc_buffers {
                declared.insert(buffer.id);
            }
            collect_alloc_buffers(&br.block.body, declared);
            if let Some(init) = &br.block.init {
                collect_alloc_buffers(init, declared);
            }
        }
        Stmt::Store(_) | Stmt::Evaluate(_) => {}
    }
}

fn check_stmt_buffers(stmt: &Stmt, declared: &HashSet<BufferId>) -> CCompileResult<()> {
    match stmt {
        Stmt::Seq(stmts) => {
            for stmt in stmts {
                check_stmt_buffers(stmt, declared)?;
            }
        }
        Stmt::For(for_) => check_stmt_buffers(&for_.body, declared)?,
        Stmt::Block(br) => {
            for value in &br.iter_values {
                check_expr_buffers(value, declared)?;
            }
            check_expr_buffers(&br.predicate, declared)?;
            check_stmt_buffers(&br.block.body, declared)?;
            if let Some(init) = &br.block.init {
                check_stmt_buffers(init, declared)?;
            }
        }
        Stmt::Store(store) => {
            if !declared.contains(&store.buffer) {
                return Err(CCompileError::UndeclaredBuffer(store.buffer));
            }
            for index in &store.indices {
                check_expr_buffers(index, declared)?;
            }
            check_expr_buffers(&store.value, declared)?;
        }
        Stmt::Evaluate(expr) => check_expr_buffers(expr, declared)?,
    }
    Ok(())
}

fn check_expr_buffers(expr: &Expr, declared: &HashSet<BufferId>) -> CCompileResult<()> {
    match expr {
        Expr::IntImm { .. } | Expr::FloatImm { .. } | Expr::Index(_) | Expr::BoolImm(_) | Expr::Var(_) => {}
        Expr::BufferLoad { buffer, indices, .. } => {
            if !declared.contains(buffer) {
                return Err(CCompileError::UndeclaredBuffer(*buffer));
            }
            for index in indices {
                check_expr_buffers(index, declared)?;
            }
        }
        Expr::Binary { lhs, rhs, .. } | Expr::Cmp { lhs, rhs, .. } => {
            check_expr_buffers(lhs, declared)?;
            check_expr_buffers(rhs, declared)?;
        }
        Expr::Unary { value, .. } | Expr::Cast { value, .. } => check_expr_buffers(value, declared)?,
        Expr::Select { cond, true_value, false_value } => {
            check_expr_buffers(cond, declared)?;
            check_expr_buffers(true_value, declared)?;
            check_expr_buffers(false_value, declared)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::tir::stmt::seq;
    use crate::ir::tir::{BlockBuilder, FunctionBuilder, Var, grid};

    fn matmul_func() -> Function {
        let mut func_builder = FunctionBuilder::new("main");
        let a = func_builder.param_tensor("A", [4, 4], DType::F32);
        let b = func_builder.param_tensor("B", [4, 4], DType::F32);
        let c = func_builder.param_output("C", [4, 4], DType::F32);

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

        func_builder.build(body)
    }

    #[test]
    fn row_major_strides_are_correct() {
        assert_eq!(row_major_strides(&[2, 3, 4]).unwrap(), vec![12, 4, 1]);
        assert_eq!(row_major_strides(&[5]).unwrap(), vec![1]);
        assert!(row_major_strides(&[]).unwrap().is_empty());
    }

    #[test]
    fn generates_matmul_c() {
        let func = matmul_func();
        let out = generate_c(&func).unwrap();
        assert!(out.source.contains("#include <stdint.h>"));
        assert!(out.source.contains("#include <stdlib.h>"));
        assert!(out.source.contains("_Static_assert(sizeof(bool) == 1"));
        assert!(out.source.contains("void main(void** args)"));
        assert!(out.source.contains("const float* restrict b"));
        assert!(out.source.contains("float* restrict b"));
        assert!(out.source.contains("for (int64_t v"));
        assert!(out.source.contains(" == 0) {"));
        assert_eq!(out.function, "main");
        assert!(!out.source.contains("calloc("));
        assert!(!out.needs_parallel);
        assert!(!out.needs_simd);
    }

    #[test]
    fn lowers_scalar_param() {
        let mut func_builder = FunctionBuilder::new("main");
        let n = func_builder.param_scalar("n", VarType::Index);
        let func = func_builder.build(Stmt::Evaluate(Expr::var(&n)));
        let out = generate_c(&func).unwrap();
        assert!(out.source.contains("int64_t v"));
        assert!(out.source.contains("*(int64_t*)args[0]"));
    }

    #[test]
    fn rejects_unsupported_dtype() {
        let mut func_builder = FunctionBuilder::new("main");
        let _a = func_builder.param_tensor("A", [2, 2], DType::F16);
        let func = func_builder.build(Stmt::Evaluate(Expr::index(0)));
        assert!(matches!(generate_c(&func), Err(CCompileError::UnsupportedDtype(DType::F16))));
    }

    #[test]
    fn rejects_wrong_index_count() {
        let mut func_builder = FunctionBuilder::new("main");
        let a = func_builder.param_tensor("A", [2, 2], DType::F32);
        let func = func_builder.build(Stmt::Evaluate(a.load([0usize])));
        assert!(matches!(generate_c(&func), Err(CCompileError::IndexCountMismatch { .. })));
    }

    #[test]
    fn heap_allocates_block_buffers() {
        let mut func_builder = FunctionBuilder::new("main");
        let a = func_builder.param_tensor("A", [4], DType::F32);
        let c = func_builder.param_output("C", [4], DType::F32);
        let temp = Buffer::new_param("temp", [4], DType::F32);

        let body = grid([("i", 4)], |[i]| {
            let mut block = BlockBuilder::new();
            let vi = block.spatial_axis("vi", 4, i);
            block.alloc_buffer(temp.clone());
            block.body(seq([temp.store([&vi], a.load([&vi]) + 1.0f32), c.store([&vi], temp.load([&vi]) * 2.0f32)]));
            block.build("root").unwrap()
        });
        let func = func_builder.build(body);
        let out = generate_c(&func).unwrap();
        assert!(out.source.contains("calloc("), "{}", out.source);
        assert!(out.source.contains("free("), "{}", out.source);
        assert!(!out.source.contains(&format!("float b{}[", temp.id.0)), "{}", out.source);
    }

    #[test]
    fn frees_alloc_buffers_after_predicate() {
        let mut func_builder = FunctionBuilder::new("main");
        let a = func_builder.param_tensor("A", [4], DType::F32);
        let c = func_builder.param_output("C", [4], DType::F32);
        let temp = Buffer::new_param("temp", [4], DType::F32);

        let body = grid([("i", 4)], |[i]| {
            let mut block = BlockBuilder::new();
            let vi = block.spatial_axis("vi", 4, i);
            block.alloc_buffer(temp.clone());
            block.predicate(crate::ir::tir::expr::lt(&vi, 2usize));
            block.body(seq([temp.store([&vi], a.load([&vi]) + 1.0f32), c.store([&vi], temp.load([&vi]) * 2.0f32)]));
            block.build("root").unwrap()
        });
        let func = func_builder.build(body);
        let out = generate_c(&func).unwrap();
        let calloc = out.source.find("calloc(").unwrap();
        let predicate = out.source.find("< 2LL").unwrap();
        let free = out.source.find("free(").unwrap();
        assert!(calloc < predicate, "{}", out.source);
        assert!(predicate < free, "{}", out.source);
    }

    #[test]
    fn rejects_reserved_function_name() {
        let mut func_builder = FunctionBuilder::new("tir_floordiv");
        let a = func_builder.param_output("A", [2], DType::F32);
        let func = func_builder.build(a.store([0usize], 0.0f32));
        assert!(matches!(generate_c(&func), Err(CCompileError::ReservedSymbol(_))));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn rejects_loop_extent_larger_than_i64() {
        let mut func_builder = FunctionBuilder::new("main");
        let a = func_builder.param_output("A", [1], DType::F32);
        let body =
            Stmt::For(ForStmt { kind: ForKind::Serial, var: Var::index("i"), len: usize::MAX, body: Box::new(a.store([0usize], 0.0f32)) });
        let func = func_builder.build(body);
        assert!(matches!(generate_c(&func), Err(CCompileError::BufferTooLarge(_))));
    }
}
