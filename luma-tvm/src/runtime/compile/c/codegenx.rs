use super::error::{CCompileError, CCompileResult};
use crate::ir::tirx::{BlockStmt, Buffer, BufferDataPtr, Expr, ForKind, ForStmt, Function, IterType, ParamKind, Stmt, Var};
use crate::ir::{BinaryOp, CmpOp, DType, FloatDType, FloatUnaryOp, IntDType, UnaryOp, VarType};
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};

#[derive(Debug)]
pub struct GenerateCX {
    pub source: String,
    pub function: String,
    pub needs_parallel: bool,
    pub needs_simd: bool,
}

#[derive(Clone)]
struct BufferInfo {
    name: String,
    data_name: String,
    data: BufferDataPtr,
    offset: i64,
    strides: Vec<i64>,
    shape: Vec<usize>,
}

#[derive(Clone)]
struct DataInfo {
    data: BufferDataPtr,
    name: String,
    dtype: DType,
    storage_len: usize,
    param_index: Option<usize>,
    block_alloc: bool,
}

struct BufferPlan {
    buffers: HashMap<Buffer, BufferInfo>,
    data: HashMap<BufferDataPtr, DataInfo>,
    function_data: Vec<BufferDataPtr>,
}

pub fn generate_cx(func: &Function) -> CCompileResult<GenerateCX> {
    let plan = analyze(func)?;
    let var_names = analyze_vars(func);
    let mut printer = Printer::new(func, plan, var_names);
    printer.begin()?;
    printer.stmt(&func.body)?;
    printer.end();
    Ok(GenerateCX {
        source: printer.out,
        function: printer.function,
        needs_parallel: printer.needs_parallel,
        needs_simd: printer.needs_simd,
    })
}

// =============================================================================
// Buffer analysis
// =============================================================================

fn analyze(func: &Function) -> CCompileResult<BufferPlan> {
    let mut seen = HashSet::new();
    let mut buffers = Vec::new();
    let mut add_buffer = |buffer: &Buffer| {
        if seen.insert(buffer.clone()) {
            buffers.push(buffer.clone());
        }
    };

    for param in &func.params {
        if let Some(buffer) = param.buffer() {
            add_buffer(buffer);
        }
    }
    for buffer in &func.buffers {
        add_buffer(buffer);
    }
    collect_body_buffers(&func.body, &mut add_buffer);

    let mut data = HashMap::new();
    let mut data_order = Vec::new();
    let mut next_data = 0;
    for buffer in &buffers {
        let data_ptr = buffer.data_ptr();
        if let Entry::Vacant(entry) = data.entry(data_ptr) {
            entry.insert(DataInfo {
                data: data_ptr,
                name: format!("buf{next_data}"),
                dtype: buffer.dtype,
                storage_len: 0,
                param_index: None,
                block_alloc: false,
            });
            next_data += 1;
            data_order.push(data_ptr);
        }

        let info = data.get_mut(&data_ptr).expect("data was inserted");
        if info.dtype != buffer.dtype {
            return Err(CCompileError::MalformedIr(format!(
                "storage of buffer `{}` is used with conflicting dtypes {:?} and {:?}",
                buffer.name, info.dtype, buffer.dtype
            )));
        }
        let storage_len = buffer.storage_len().map_err(|err| CCompileError::MalformedIr(format!("buffer `{}`: {err}", buffer.name)))?;
        info.storage_len = info.storage_len.max(storage_len);
    }

    for (index, param) in func.params.iter().enumerate() {
        if let Some(buffer) = param.buffer() {
            let info = data.get_mut(&buffer.data_ptr()).expect("param buffer was collected");
            if info.param_index.replace(index).is_some() {
                return Err(CCompileError::MalformedIr(format!("buffer storage of `{}` appears more than once in params", buffer.name)));
            }
        }
    }

    let mut block_data = HashSet::new();
    collect_block_data(&func.body, &mut block_data);
    for data_ptr in &block_data {
        let info = data.get_mut(data_ptr).ok_or_else(|| CCompileError::MalformedIr(format!("unknown storage {data_ptr}")))?;
        if info.param_index.is_some() {
            return Err(CCompileError::MalformedIr(format!("storage {data_ptr} is both a parameter and a block allocation")));
        }
        info.block_alloc = true;
    }

    let mut written_data = HashSet::new();
    collect_written_data(&func.body, &mut written_data);
    for param in &func.params {
        if let ParamKind::Input(buffer) = &param.kind
            && written_data.contains(&buffer.data_ptr())
        {
            return Err(CCompileError::Unsupported(format!("input parameter `{}` is written by the kernel", buffer.name)));
        }
    }

    let function_data = data_order
        .iter()
        .copied()
        .filter(|data_ptr| {
            let info = &data[data_ptr];
            info.param_index.is_none() && !info.block_alloc
        })
        .collect();

    let mut buffer_infos = HashMap::new();
    for buffer in buffers {
        let data_info = data.get(&buffer.data_ptr()).expect("buffer data was collected");
        let shape = buffer.shape().dims().to_vec();
        let strides = buffer
            .strides()
            .iter()
            .map(|&stride| to_i64(stride, &format!("strides of buffer `{}`", buffer.name)))
            .collect::<CCompileResult<Vec<_>>>()?;
        if strides.len() != shape.len() {
            return Err(CCompileError::MalformedIr(format!(
                "buffer `{}` has {} dimensions but {} strides",
                buffer.name,
                shape.len(),
                strides.len()
            )));
        }
        buffer_infos.insert(
            buffer.clone(),
            BufferInfo {
                name: buffer.name.clone(),
                data_name: data_info.name.clone(),
                data: buffer.data_ptr(),
                offset: to_i64(buffer.offset(), &format!("offset of buffer `{}`", buffer.name))?,
                strides,
                shape,
            },
        );
    }

    Ok(BufferPlan { buffers: buffer_infos, data, function_data })
}

fn to_i64(value: usize, what: &str) -> CCompileResult<i64> {
    i64::try_from(value).map_err(|_| CCompileError::BufferTooLarge(what.to_string()))
}

fn collect_body_buffers(stmt: &Stmt, add: &mut impl FnMut(&Buffer)) {
    match stmt {
        Stmt::Seq(stmts) => {
            for stmt in stmts {
                collect_body_buffers(stmt, add);
            }
        }
        Stmt::For(for_) => collect_body_buffers(&for_.body, add),
        Stmt::Block(block) => {
            for buffer in &block.block.alloc_buffers {
                add(buffer);
            }
            for value in &block.iter_values {
                collect_expr_buffers(value, add);
            }
            collect_expr_buffers(&block.predicate, add);
            collect_body_buffers(&block.block.body, add);
            if let Some(init) = &block.block.init {
                collect_body_buffers(init, add);
            }
        }
        Stmt::Store(store) => {
            add(&store.buffer);
            for index in &store.indices {
                collect_expr_buffers(index, add);
            }
            collect_expr_buffers(&store.value, add);
        }
        Stmt::Evaluate(expr) => collect_expr_buffers(expr, add),
    }
}

fn collect_expr_buffers(expr: &Expr, add: &mut impl FnMut(&Buffer)) {
    match expr {
        Expr::BufferLoad { buffer, indices } => {
            add(buffer);
            for index in indices {
                collect_expr_buffers(index, add);
            }
        }
        Expr::Binary { lhs, rhs, .. } => {
            collect_expr_buffers(lhs, add);
            collect_expr_buffers(rhs, add);
        }
        Expr::Unary { value, .. } => collect_expr_buffers(value, add),
        Expr::Cmp { lhs, rhs, .. } => {
            collect_expr_buffers(lhs, add);
            collect_expr_buffers(rhs, add);
        }
        Expr::Select { cond, true_value, false_value } => {
            collect_expr_buffers(cond, add);
            collect_expr_buffers(true_value, add);
            collect_expr_buffers(false_value, add);
        }
        Expr::Cast { value, .. } => collect_expr_buffers(value, add),
        Expr::IntImm { .. } | Expr::FloatImm { .. } | Expr::Index(_) | Expr::BoolImm(_) | Expr::Var(_) => {}
    }
}

fn collect_block_data(stmt: &Stmt, data: &mut HashSet<BufferDataPtr>) {
    match stmt {
        Stmt::Seq(stmts) => {
            for stmt in stmts {
                collect_block_data(stmt, data);
            }
        }
        Stmt::For(for_) => collect_block_data(&for_.body, data),
        Stmt::Block(block) => {
            for buffer in &block.block.alloc_buffers {
                data.insert(buffer.data_ptr());
            }
            collect_block_data(&block.block.body, data);
            if let Some(init) = &block.block.init {
                collect_block_data(init, data);
            }
        }
        Stmt::Store(_) | Stmt::Evaluate(_) => {}
    }
}

fn collect_written_data(stmt: &Stmt, data: &mut HashSet<BufferDataPtr>) {
    match stmt {
        Stmt::Seq(stmts) => {
            for stmt in stmts {
                collect_written_data(stmt, data);
            }
        }
        Stmt::For(for_) => collect_written_data(&for_.body, data),
        Stmt::Block(block) => {
            collect_written_data(&block.block.body, data);
            if let Some(init) = &block.block.init {
                collect_written_data(init, data);
            }
        }
        Stmt::Store(store) => {
            data.insert(store.buffer.data_ptr());
        }
        Stmt::Evaluate(_) => {}
    }
}

// =============================================================================
// Variable naming
// =============================================================================

fn analyze_vars(func: &Function) -> HashMap<Var, String> {
    let mut names = HashMap::new();
    for param in &func.params {
        if let ParamKind::Scalar(var) = &param.kind {
            add_var_name(&mut names, var);
        }
    }
    collect_stmt_vars(&func.body, &mut names);
    names
}

fn add_var_name(names: &mut HashMap<Var, String>, var: &Var) {
    if !names.contains_key(var) {
        let name = format!("v{}", names.len());
        names.insert(var.clone(), name);
    }
}

fn collect_stmt_vars(stmt: &Stmt, names: &mut HashMap<Var, String>) {
    match stmt {
        Stmt::Seq(stmts) => {
            for stmt in stmts {
                collect_stmt_vars(stmt, names);
            }
        }
        Stmt::For(for_) => {
            add_var_name(names, &for_.var);
            collect_stmt_vars(&for_.body, names);
        }
        Stmt::Block(block) => {
            for iter in &block.block.iter_vars {
                add_var_name(names, &iter.var);
            }
            for value in &block.iter_values {
                collect_expr_vars(value, names);
            }
            collect_expr_vars(&block.predicate, names);
            collect_stmt_vars(&block.block.body, names);
            if let Some(init) = &block.block.init {
                collect_stmt_vars(init, names);
            }
        }
        Stmt::Store(store) => {
            for index in &store.indices {
                collect_expr_vars(index, names);
            }
            collect_expr_vars(&store.value, names);
        }
        Stmt::Evaluate(expr) => collect_expr_vars(expr, names),
    }
}

fn collect_expr_vars(expr: &Expr, names: &mut HashMap<Var, String>) {
    match expr {
        Expr::Var(var) => add_var_name(names, var),
        Expr::BufferLoad { indices, .. } => {
            for index in indices {
                collect_expr_vars(index, names);
            }
        }
        Expr::Binary { lhs, rhs, .. } => {
            collect_expr_vars(lhs, names);
            collect_expr_vars(rhs, names);
        }
        Expr::Unary { value, .. } => collect_expr_vars(value, names),
        Expr::Cmp { lhs, rhs, .. } => {
            collect_expr_vars(lhs, names);
            collect_expr_vars(rhs, names);
        }
        Expr::Select { cond, true_value, false_value } => {
            collect_expr_vars(cond, names);
            collect_expr_vars(true_value, names);
            collect_expr_vars(false_value, names);
        }
        Expr::Cast { value, .. } => collect_expr_vars(value, names),
        Expr::IntImm { .. } | Expr::FloatImm { .. } | Expr::Index(_) | Expr::BoolImm(_) => {}
    }
}

// =============================================================================
// C printer
// =============================================================================

struct Printer<'a> {
    func: &'a Function,
    plan: BufferPlan,
    var_names: HashMap<Var, String>,
    active_vars: HashMap<Var, String>,
    out: String,
    function: String,
    indent: usize,
    needs_parallel: bool,
    needs_simd: bool,
    active_data: Vec<BufferDataPtr>,
}

impl<'a> Printer<'a> {
    fn new(func: &'a Function, plan: BufferPlan, var_names: HashMap<Var, String>) -> Self {
        Self {
            func,
            plan,
            var_names,
            active_vars: HashMap::new(),
            out: String::new(),
            function: String::new(),
            indent: 0,
            needs_parallel: false,
            needs_simd: false,
            active_data: Vec::new(),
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

        if self.func.params.is_empty() {
            self.line("(void)args;");
        }

        let mut declared_params = HashSet::new();
        for (index, param) in self.func.params.iter().enumerate() {
            match &param.kind {
                ParamKind::Input(buffer) | ParamKind::Output(buffer) => {
                    let info = self
                        .plan
                        .buffers
                        .get(buffer)
                        .ok_or_else(|| CCompileError::MalformedIr(format!("param buffer `{}` was not analyzed", buffer.name)))?
                        .clone();
                    let data = self
                        .plan
                        .data
                        .get(&info.data)
                        .ok_or_else(|| CCompileError::MalformedIr(format!("storage for buffer `{}` is missing", info.name)))?
                        .clone();
                    if !declared_params.insert(info.data) {
                        return Err(CCompileError::MalformedIr(format!(
                            "buffer storage of `{}` appears more than once in params",
                            info.name
                        )));
                    }
                    let ctype = c_buffer_type(data.dtype)?;
                    let qualifier = if param.is_input() { "const " } else { "" };
                    let line = format!("{}{}* restrict {} = ({}{}*)args[{}];", qualifier, ctype, data.name, qualifier, ctype, index);
                    self.line(&line);
                }
                ParamKind::Scalar(var) => {
                    let ctype = c_scalar_type(var.vtype)?;
                    let name = self.bind_var(var)?;
                    let line = format!("{} {} = *({}*)args[{}];", ctype, name, ctype, index);
                    self.line(&line);
                }
            }
        }

        let function_data = self.plan.function_data.clone();
        for data_ptr in function_data {
            let data =
                self.plan.data.get(&data_ptr).ok_or_else(|| CCompileError::MalformedIr(format!("unknown storage {data_ptr}")))?.clone();
            let mut ignored = Vec::new();
            self.allocate_data(&data, &mut ignored)?;
        }

        Ok(())
    }

    fn end(&mut self) {
        let active = self.active_data.clone();
        for data_ptr in active.iter().rev() {
            if let Some(data) = self.plan.data.get(data_ptr) {
                self.line(&format!("free({});", data.name));
            }
        }
        self.active_data.clear();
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

    fn bind_var(&mut self, var: &Var) -> CCompileResult<String> {
        let name = self
            .var_names
            .get(var)
            .cloned()
            .ok_or_else(|| CCompileError::MalformedIr(format!("variable `{}` has no generated name", var.name)))?;
        self.active_vars.insert(var.clone(), name.clone());
        Ok(name)
    }

    fn var_name(&self, var: &Var) -> CCompileResult<String> {
        self.active_vars
            .get(var)
            .cloned()
            .ok_or_else(|| CCompileError::MalformedIr(format!("variable `{}` is not bound", var.name)))
    }

    fn allocate_data(&mut self, data: &DataInfo, declared: &mut Vec<BufferDataPtr>) -> CCompileResult<()> {
        let ctype = c_buffer_type(data.dtype)?;
        let len = data.storage_len.max(1);
        let bytes = len.checked_mul(dtype_size(data.dtype)?).ok_or_else(|| CCompileError::BufferTooLarge(data.name.clone()))?;
        self.line(&format!("{}* {} = ({}*)calloc((size_t){}, 1);", ctype, data.name, ctype, bytes));
        self.line(&format!(
            "if ({} == NULL) {{ fprintf(stderr, \"luma-tvm: out of memory allocating buffer {}\\n\"); abort(); }}",
            data.name, data.name
        ));
        self.active_data.push(data.data);
        declared.push(data.data);
        Ok(())
    }

    fn stmt(&mut self, stmt: &Stmt) -> CCompileResult<()> {
        match stmt {
            Stmt::Seq(stmts) => {
                for stmt in stmts {
                    self.stmt(stmt)?;
                }
                Ok(())
            }
            Stmt::For(for_) => self.emit_for(for_),
            Stmt::Block(block) => self.emit_block_stmt(block),
            Stmt::Store(store) => self.emit_store(store),
            Stmt::Evaluate(expr) => {
                let value = self.expr(expr)?;
                self.line(&format!("{value};"));
                Ok(())
            }
        }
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

        let var = self.bind_var(&for_.var)?;
        let len = to_i64(for_.len, &format!("loop `{}`", for_.var.name))?;
        self.line(&format!("for (int64_t {var} = 0; {var} < {len}LL; ++{var}) {{"));
        self.indent += 1;
        self.stmt(&for_.body)?;
        self.indent -= 1;
        self.line("}");
        self.active_vars.remove(&for_.var);
        Ok(())
    }

    fn emit_block_stmt(&mut self, br: &BlockStmt) -> CCompileResult<()> {
        self.line("{");
        self.indent += 1;

        let mut declared_data = Vec::new();
        for buffer in &br.block.alloc_buffers {
            let data_ptr = buffer.data_ptr();
            let data = self
                .plan
                .data
                .get(&data_ptr)
                .ok_or_else(|| CCompileError::MalformedIr(format!("storage for buffer `{}` is missing", buffer.name)))?
                .clone();
            if data.param_index.is_some() || self.active_data.contains(&data_ptr) {
                continue;
            }
            self.allocate_data(&data, &mut declared_data)?;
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
            let name = self.bind_var(&iter.var)?;
            let value = self.expr(value)?;
            self.line(&format!("int64_t {name} = {value};"));
            inserted_vars.push(iter.var.clone());
        }

        let predicate = self.expr(&br.predicate)?;
        let has_predicate = !matches!(&br.predicate, Expr::BoolImm(true));
        if has_predicate {
            self.line(&format!("if ({predicate}) {{"));
            self.indent += 1;
        }

        if let Some(init) = &br.block.init {
            let mut conditions = Vec::new();
            for (iter, value) in br.block.iter_vars.iter().zip(&br.iter_values) {
                if iter.iter_type == IterType::Reduce {
                    match value {
                        Expr::Var(var) if self.active_vars.contains_key(var) => {
                            conditions.push(format!("{} == 0", self.var_name(var)?));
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

        for var in inserted_vars.into_iter().rev() {
            self.active_vars.remove(&var);
        }
        for data_ptr in declared_data.iter().rev() {
            let data = self.plan.data.get(data_ptr).ok_or_else(|| CCompileError::MalformedIr(format!("unknown storage {data_ptr}")))?;
            self.line(&format!("free({});", data.name));
            self.active_data.pop();
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_store(&mut self, store: &crate::ir::tirx::StoreStmt) -> CCompileResult<()> {
        let info = self
            .plan
            .buffers
            .get(&store.buffer)
            .ok_or_else(|| CCompileError::MalformedIr(format!("buffer `{}` was not analyzed", store.buffer.name)))?
            .clone();
        let index = self.linear_index(&info, &store.indices)?;
        let value = self.expr(&store.value)?;
        self.line(&format!("{}[{}] = {};", info.data_name, index, value));
        Ok(())
    }

    fn linear_index(&self, info: &BufferInfo, indices: &[Expr]) -> CCompileResult<String> {
        if indices.len() != info.shape.len() {
            return Err(CCompileError::IndexCountMismatch { buffer: info.name.clone(), expected: info.shape.len(), got: indices.len() });
        }

        let mut terms = Vec::new();
        if info.offset != 0 {
            terms.push(format!("{}LL", info.offset));
        }
        for (index, &stride) in indices.iter().zip(&info.strides) {
            if stride == 0 {
                continue;
            }
            let index = self.expr(index)?;
            if stride == 1 {
                terms.push(format!("({index})"));
            } else {
                terms.push(format!("((int64_t){stride} * ({index}))"));
            }
        }
        Ok(if terms.is_empty() { "0".to_string() } else { terms.join(" + ") })
    }

    fn expr(&self, expr: &Expr) -> CCompileResult<String> {
        match expr {
            Expr::IntImm { dtype, value } => int_literal(*dtype, *value),
            Expr::FloatImm { dtype, value } => float_literal(*dtype, *value),
            Expr::Index(value) => Ok(format!("{value}LL")),
            Expr::BoolImm(value) => Ok(if *value { "true".to_string() } else { "false".to_string() }),
            Expr::Var(var) => self.var_name(var),
            Expr::BufferLoad { buffer, indices } => {
                let info = self
                    .plan
                    .buffers
                    .get(buffer)
                    .ok_or_else(|| CCompileError::MalformedIr(format!("buffer `{}` was not analyzed", buffer.name)))?;
                let index = self.linear_index(info, indices)?;
                Ok(format!("{}[{}]", info.data_name, index))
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

// =============================================================================
// C helpers
// =============================================================================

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
        IntDType::I32 => Ok(format!("{value}")),
        IntDType::U8 => Ok(format!("((uint8_t){value})")),
        IntDType::U32 => Ok(format!("((uint32_t){value})")),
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
                Ok(format!("{value:?}f"))
            }
        }
        FloatDType::F64 => {
            if value.is_nan() {
                Ok("NAN".to_string())
            } else if value.is_infinite() {
                Ok(if value.is_sign_negative() { "-INFINITY".to_string() } else { "INFINITY".to_string() })
            } else {
                Ok(format!("{value:?}"))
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

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::tirx::{BlockBuilder, FunctionBuilder, Stmt, grid};

    fn add_func() -> Function {
        let mut builder = FunctionBuilder::new("main");
        let a = builder.param_tensor("A", [4], DType::F32);
        let b = builder.param_tensor("B", [4], DType::F32);
        let c = builder.param_output("C", [4], DType::F32);

        let body = grid([("i", 4)], |[i]| {
            let mut block = BlockBuilder::new();
            let vi = block.spatial_axis("vi", 4, i);
            block.body(c.store([&vi], a.load([&vi]) + b.load([&vi])));
            block.build("C").unwrap()
        });
        builder.build(body)
    }

    #[test]
    fn generates_simple_kernel() {
        let generated = generate_cx(&add_func()).unwrap();
        assert!(generated.source.contains("void main(void** args)"), "{}", generated.source);
        assert!(generated.source.contains("args[0]"), "{}", generated.source);
        assert!(generated.source.contains("args[2]"), "{}", generated.source);
    }

    #[test]
    fn allocates_each_data_ptr_once() {
        let mut builder = FunctionBuilder::new("view");
        let base = builder.alloc_buffer("A", [2, 3], DType::F32);
        let view = base.reshape([3, 2]).unwrap();
        let out = builder.param_output("Y", [3, 2], DType::F32);

        let body = grid([("i", 3), ("j", 2)], |[i, j]| {
            let mut block = BlockBuilder::new();
            let vi = block.spatial_axis("vi", 3, i);
            let vj = block.spatial_axis("vj", 2, j);
            block.body(Stmt::Seq(vec![view.store([&vi, &vj], 1.0f32), out.store([&vi, &vj], view.load([&vi, &vj]))]));
            block.build("B").unwrap()
        });

        let generated = generate_cx(&builder.build(body)).unwrap();
        assert_eq!(generated.source.matches("calloc").count(), 1, "{}", generated.source);
        assert_c_compiles(&generated.source);
    }

    #[test]
    fn linearizes_strided_block_buffer() {
        let mut builder = FunctionBuilder::new("strided");
        let out = builder.param_output("Y", [2, 3], DType::F32);

        let body = grid([("i", 2), ("j", 3)], |[i, j]| {
            let mut block = BlockBuilder::new();
            let vi = block.spatial_axis("vi", 2, i);
            let vj = block.spatial_axis("vj", 3, j);
            let temp = Buffer::new_strided("T", [2, 3], DType::F32, crate::ir::tirx::BufferKind::Local, vec![4, 1], 5).unwrap();
            block.alloc_buffer(temp.clone());
            block.body(Stmt::Seq(vec![temp.store([&vi, &vj], out.load([&vi, &vj])), out.store([&vi, &vj], temp.load([&vi, &vj]))]));
            block.build("B").unwrap()
        });

        let generated = generate_cx(&builder.build(body)).unwrap();
        assert!(generated.source.contains("5LL"), "{}", generated.source);
        assert!(generated.source.contains("(int64_t)4"), "{}", generated.source);
        assert_c_compiles(&generated.source);
    }

    #[test]
    fn rejects_writes_to_input_storage() {
        let mut builder = FunctionBuilder::new("input_write");
        let a = builder.param_tensor("A", [4], DType::F32);
        let body = grid([("i", 4)], |[i]| {
            let mut block = BlockBuilder::new();
            let vi = block.spatial_axis("vi", 4, i);
            block.body(a.store([&vi], 1.0f32));
            block.build("B").unwrap()
        });

        assert!(matches!(generate_cx(&builder.build(body)), Err(CCompileError::Unsupported(_))));
    }

    #[cfg(unix)]
    #[test]
    fn generated_kernel_executes() {
        use std::ffi::c_void;
        use std::process::Command;

        let generated = generate_cx(&add_func()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let source_path = dir.path().join("kernel.c");
        let library_path = dir.path().join("kernel.so");
        std::fs::write(&source_path, &generated.source).unwrap();
        let output = match Command::new("cc")
            .args(["-O0", "-std=c11", "-fPIC", "-shared"])
            .arg(&source_path)
            .arg("-o")
            .arg(&library_path)
            .arg("-lm")
            .output()
        {
            Ok(output) => output,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
            Err(error) => panic!("failed to run cc: {error}"),
        };
        assert!(
            output.status.success(),
            "generated C failed to compile:\n{}\n--- source ---\n{}",
            String::from_utf8_lossy(&output.stderr),
            generated.source
        );

        let library = unsafe { libloading::Library::new(&library_path).unwrap() };
        let kernel: libloading::Symbol<unsafe extern "C" fn(*mut *mut c_void)> = unsafe { library.get(b"main").unwrap() };

        let mut a = [1.0f32, 2.0, 3.0, 4.0];
        let mut b = [10.0f32, 20.0, 30.0, 40.0];
        let mut c = [0.0f32; 4];
        let mut args = [a.as_mut_ptr() as *mut c_void, b.as_mut_ptr() as *mut c_void, c.as_mut_ptr() as *mut c_void];
        unsafe { kernel(args.as_mut_ptr()) };
        assert_eq!(c, [11.0, 22.0, 33.0, 44.0]);
    }

    #[cfg(unix)]
    #[test]
    fn view_kernel_shares_storage() {
        use std::ffi::c_void;
        use std::process::Command;

        let mut builder = FunctionBuilder::new("view_exec");
        let base = builder.alloc_buffer("A", [2, 3], DType::F32);
        let view = base.reshape([3, 2]).unwrap();
        let out = builder.param_output("Y", [2, 3], DType::F32);

        let write = grid([("i", 3), ("j", 2)], |[i, j]| {
            let mut block = BlockBuilder::new();
            let vi = block.spatial_axis("vi", 3, i);
            let vj = block.spatial_axis("vj", 2, j);
            block.body(view.store([&vi, &vj], 1.0f32));
            block.build("write").unwrap()
        });
        let read = grid([("i", 2), ("j", 3)], |[i, j]| {
            let mut block = BlockBuilder::new();
            let vi = block.spatial_axis("vi", 2, i);
            let vj = block.spatial_axis("vj", 3, j);
            block.body(out.store([&vi, &vj], base.load([&vi, &vj])));
            block.build("read").unwrap()
        });

        let generated = generate_cx(&builder.build(Stmt::Seq(vec![write, read]))).unwrap();
        assert_eq!(generated.source.matches("calloc").count(), 1, "{}", generated.source);

        let dir = tempfile::tempdir().unwrap();
        let source_path = dir.path().join("kernel.c");
        let library_path = dir.path().join("kernel.so");
        std::fs::write(&source_path, &generated.source).unwrap();
        let output = match Command::new("cc")
            .args(["-O0", "-std=c11", "-fPIC", "-shared"])
            .arg(&source_path)
            .arg("-o")
            .arg(&library_path)
            .arg("-lm")
            .output()
        {
            Ok(output) => output,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
            Err(error) => panic!("failed to run cc: {error}"),
        };
        assert!(
            output.status.success(),
            "generated C failed to compile:\n{}\n--- source ---\n{}",
            String::from_utf8_lossy(&output.stderr),
            generated.source
        );

        let library = unsafe { libloading::Library::new(&library_path).unwrap() };
        let kernel: libloading::Symbol<unsafe extern "C" fn(*mut *mut c_void)> = unsafe { library.get(b"view_exec").unwrap() };
        let mut out_values = [0.0f32; 6];
        let mut args = [out_values.as_mut_ptr() as *mut c_void];
        unsafe { kernel(args.as_mut_ptr()) };
        assert_eq!(out_values, [1.0; 6]);
    }

    #[cfg(unix)]
    fn assert_c_compiles(source: &str) {
        use std::process::Command;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kernel.c");
        std::fs::write(&path, source).unwrap();
        let output = match Command::new("cc").args(["-fsyntax-only", "-std=c11"]).arg(&path).output() {
            Ok(output) => output,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
            Err(error) => panic!("failed to run cc: {error}"),
        };
        assert!(
            output.status.success(),
            "generated C failed to compile:\n{}\n--- source ---\n{source}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[cfg(not(unix))]
    fn assert_c_compiles(_source: &str) {}
}
