use std::collections::HashSet;
use std::fmt;

use crate::ir::tirx::{Buffer, BufferKind, Expr, ForKind, Function, IterType, ParamKind, Stmt, Var};
use crate::ir::{BinaryOp, CmpOp, DType, FloatUnaryOp, UnaryOp, VarType};

// Expression precedence, from loosest to tightest.
const PREC_OR: u8 = 0;
const PREC_AND: u8 = 1;
const PREC_CMP: u8 = 2;
const PREC_NOT: u8 = 3;
const PREC_ADD: u8 = 4;
const PREC_MUL: u8 = 5;
const PREC_NEG: u8 = 6;
const PREC_ATOM: u8 = 7;

/// A TVMScript-like printer.
///
/// Var and Buffer now carry their names directly, so no id-to-name side table
/// is needed.
pub struct Printer;

impl Printer {
    pub fn new(_func: &Function) -> Self {
        Self
    }

    fn var_name(&self, var: &Var) -> String {
        var.name.clone()
    }

    fn buffer_name(&self, buffer: &Buffer) -> String {
        buffer.name.clone()
    }

    pub fn expr(&self, expr: &Expr) -> String {
        self.expr_at(expr, 0)
    }

    fn expr_at(&self, expr: &Expr, parent_prec: u8) -> String {
        let (text, prec) = match expr {
            Expr::IntImm { value, .. } => (value.to_string(), PREC_ATOM),
            Expr::FloatImm { value, .. } => (format!("{value:?}"), PREC_ATOM),
            Expr::Index(value) => (value.to_string(), PREC_ATOM),
            Expr::BoolImm(value) => ((if *value { "True" } else { "False" }).to_string(), PREC_ATOM),
            Expr::Var(var) => (self.var_name(var), PREC_ATOM),
            Expr::BufferLoad { buffer, indices } => {
                let indices = indices.iter().map(|index| self.expr_at(index, 0)).collect::<Vec<_>>().join(", ");
                (format!("{}[{}]", self.buffer_name(buffer), indices), PREC_ATOM)
            }
            Expr::Binary { op, lhs, rhs } => match op {
                BinaryOp::Add => (self.binary(lhs, rhs, PREC_ADD, PREC_ADD + 1, "+"), PREC_ADD),
                BinaryOp::Sub => (self.binary(lhs, rhs, PREC_ADD, PREC_ADD + 1, "-"), PREC_ADD),
                BinaryOp::Mul => (self.binary(lhs, rhs, PREC_MUL, PREC_MUL + 1, "*"), PREC_MUL),
                BinaryOp::Div => (self.binary(lhs, rhs, PREC_MUL, PREC_MUL + 1, "/"), PREC_MUL),
                BinaryOp::FloorDiv => (self.binary(lhs, rhs, PREC_MUL, PREC_MUL + 1, "//"), PREC_MUL),
                BinaryOp::Mod => (self.binary(lhs, rhs, PREC_MUL, PREC_MUL + 1, "%"), PREC_MUL),
                BinaryOp::Max => (format!("T.max({}, {})", self.expr_at(lhs, 0), self.expr_at(rhs, 0)), PREC_ATOM),
                BinaryOp::Min => (format!("T.min({}, {})", self.expr_at(lhs, 0), self.expr_at(rhs, 0)), PREC_ATOM),
                BinaryOp::And => (self.binary(lhs, rhs, PREC_AND, PREC_AND + 1, "and"), PREC_AND),
                BinaryOp::Or => (self.binary(lhs, rhs, PREC_OR, PREC_OR + 1, "or"), PREC_OR),
                BinaryOp::Xor => (self.binary(lhs, rhs, PREC_AND, PREC_AND + 1, "^"), PREC_AND),
            },
            Expr::Unary { op, value } => match op {
                UnaryOp::Neg => (format!("-{}", self.expr_at(value, PREC_NEG)), PREC_NEG),
                UnaryOp::Not => (format!("not {}", self.expr_at(value, PREC_NOT)), PREC_NOT),
                UnaryOp::Float(FloatUnaryOp::LeakyRelu(slope)) => {
                    (format!("T.leaky_relu({}, {slope:?})", self.expr_at(value, 0)), PREC_ATOM)
                }
                UnaryOp::Float(op) => (format!("T.{}({})", float_unary_name(*op), self.expr_at(value, 0)), PREC_ATOM),
            },
            Expr::Cmp { op, lhs, rhs } => {
                let op = match op {
                    CmpOp::Lt => "<",
                    CmpOp::Le => "<=",
                    CmpOp::Gt => ">",
                    CmpOp::Ge => ">=",
                    CmpOp::Eq => "==",
                    CmpOp::Ne => "!=",
                };
                (format!("{} {} {}", self.expr_at(lhs, PREC_CMP + 1), op, self.expr_at(rhs, PREC_CMP + 1)), PREC_CMP)
            }
            Expr::Select { cond, true_value, false_value } => (
                format!("T.if_then_else({}, {}, {})", self.expr_at(cond, 0), self.expr_at(true_value, 0), self.expr_at(false_value, 0)),
                PREC_ATOM,
            ),
            Expr::Cast { vtype, value } => (format!("T.cast({}, \"{}\")", self.expr_at(value, 0), vtype_name(*vtype)), PREC_ATOM),
        };

        if prec < parent_prec { format!("({text})") } else { text }
    }

    fn binary(&self, lhs: &Expr, rhs: &Expr, prec: u8, rhs_prec: u8, op: &str) -> String {
        format!("{} {} {}", self.expr_at(lhs, prec), op, self.expr_at(rhs, rhs_prec))
    }

    fn shape(&self, shape: &[usize]) -> String {
        match shape {
            [] => "()".to_string(),
            [single] => format!("({},)", single),
            _ => format!("({})", shape.iter().map(|dim| format!("{}", dim)).collect::<Vec<_>>().join(", ")),
        }
    }

    pub fn stmt(&self, stmt: &Stmt) -> String {
        self.stmt_at(stmt, 0)
    }

    fn stmt_at(&self, stmt: &Stmt, indent: usize) -> String {
        let mut out = String::new();
        self.write_stmt(stmt, indent, &mut out);
        out
    }

    fn write_stmt(&self, stmt: &Stmt, indent: usize, out: &mut String) {
        let pad = "    ".repeat(indent);

        match stmt {
            Stmt::Seq(stmts) => {
                for stmt in stmts {
                    self.write_stmt(stmt, indent, out);
                }
            }

            Stmt::For(for_) => {
                if let ForKind::Bind(bind) = &for_.kind {
                    out.push_str(&pad);
                    out.push_str(&format!("for {} in T.binding({}, target=\"{}\"):\n", self.var_name(&for_.var), for_.len, bind.as_str()));

                    self.write_stmt(&for_.body, indent + 1, out);
                } else {
                    let kind = match for_.kind {
                        ForKind::Serial => "serial",
                        ForKind::Parallel => "parallel",
                        ForKind::Vectorized => "vectorized",
                        ForKind::Unrolled => "unrolled",
                        _ => unreachable!(),
                    };

                    out.push_str(&pad);
                    out.push_str(&format!("for {} in T.{}({}):\n", self.var_name(&for_.var), kind, for_.len));

                    self.write_stmt(&for_.body, indent + 1, out);
                }
            }
            Stmt::Block(br) => {
                let block = &br.block;
                out.push_str(&pad);
                out.push_str(&format!("with T.block(\"{}\"):\n", block.name));

                let inner = indent + 1;
                let inner_pad = "    ".repeat(inner);

                for (iter, value) in block.iter_vars.iter().zip(&br.iter_values) {
                    let axis = match iter.iter_type {
                        IterType::Spatial => "spatial",
                        IterType::Reduce => "reduce",
                    };
                    out.push_str(&format!(
                        "{}{} = T.axis.{}({}, {})\n",
                        inner_pad,
                        self.var_name(&iter.var),
                        axis,
                        iter.len,
                        self.expr(value)
                    ));
                }

                if !matches!(br.predicate, Expr::BoolImm(true)) {
                    out.push_str(&format!("{}# predicate: {}\n", inner_pad, self.expr(&br.predicate)));
                }

                if let Some(init) = &block.init {
                    out.push_str(&format!("{}with T.init():\n", inner_pad));
                    self.write_stmt(init, inner + 1, out);
                }
                self.write_stmt(&block.body, inner, out);
            }
            Stmt::Store(store) => {
                let indices = store.indices.iter().map(|index| self.expr(index)).collect::<Vec<_>>().join(", ");
                out.push_str(&format!("{}{}[{}] = {}\n", pad, self.buffer_name(&store.buffer), indices, self.expr(&store.value)));
            }
            Stmt::Evaluate(expr) => {
                out.push_str(&pad);
                out.push_str(&self.expr(expr));
                out.push('\n');
            }
        }
    }
}

impl fmt::Display for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let printer = Printer::new(self);

        writeln!(f, "@T.prim_func")?;
        write!(f, "def {}(", self.name)?;
        for (index, param) in self.params.iter().enumerate() {
            if index > 0 {
                write!(f, ", ")?;
            }
            match &param.kind {
                ParamKind::Scalar(var) => write!(f, "{}: T.{}", printer.var_name(var), vtype_name(var.vtype))?,
                ParamKind::Input(buffer) | ParamKind::Output(buffer) => {
                    write!(f, "{}: T.Buffer({}, \"{}\")", buffer.name, printer.shape(buffer.layout.dims()), dtype_name(buffer.dtype))?
                }
            }
        }
        writeln!(f, "):")?;

        let mut param_buffers = HashSet::new();
        for param in &self.params {
            if let Some(buffer) = param.buffer() {
                param_buffers.insert(buffer.clone());
            }
        }
        let mut block_buffers = HashSet::new();
        collect_block_buffers(&self.body, &mut block_buffers);
        let mut alloc_buffers: Vec<_> = self
            .buffers
            .iter()
            .filter(|buffer| !param_buffers.contains(*buffer) && !block_buffers.contains(*buffer) && buffer.kind != BufferKind::Param)
            .collect();
        alloc_buffers.sort_by(|lhs, rhs| lhs.name.cmp(&rhs.name));
        for buffer in alloc_buffers {
            let scope = match buffer.kind {
                BufferKind::Shared => ", scope=\"shared\"",
                BufferKind::Local => "",
                BufferKind::Param => "",
            };
            writeln!(
                f,
                "    {} = T.alloc_buffer({}, \"{}\"{})",
                buffer.name,
                printer.shape(buffer.layout.dims()),
                dtype_name(buffer.dtype),
                scope
            )?;
        }

        write!(f, "{}", printer.stmt_at(&self.body, 1))
    }
}

fn collect_block_buffers(stmt: &Stmt, buffers: &mut HashSet<Buffer>) {
    match stmt {
        Stmt::Seq(stmts) => {
            for stmt in stmts {
                collect_block_buffers(stmt, buffers);
            }
        }
        Stmt::For(for_) => collect_block_buffers(&for_.body, buffers),
        Stmt::Block(block) => {
            for buffer in &block.block.alloc_buffers {
                buffers.insert(buffer.clone());
            }
            collect_block_buffers(&block.block.body, buffers);
            if let Some(init) = &block.block.init {
                collect_block_buffers(init, buffers);
            }
        }
        Stmt::Store(_) | Stmt::Evaluate(_) => {}
    }
}

fn float_unary_name(op: FloatUnaryOp) -> &'static str {
    match op {
        FloatUnaryOp::Exp => "exp",
        FloatUnaryOp::Ln => "log",
        FloatUnaryOp::Sin => "sin",
        FloatUnaryOp::Cos => "cos",
        FloatUnaryOp::Tanh => "tanh",
        FloatUnaryOp::Sqr => "square",
        FloatUnaryOp::Sqrt => "sqrt",
        FloatUnaryOp::Recip => "reciprocal",
        FloatUnaryOp::Gelu => "gelu",
        FloatUnaryOp::GeluErf => "gelu_erf",
        FloatUnaryOp::Erf => "erf",
        FloatUnaryOp::Relu => "relu",
        FloatUnaryOp::LeakyRelu(_) => "leaky_relu",
        FloatUnaryOp::Silu => "silu",
        FloatUnaryOp::Sigmoid => "sigmoid",
        FloatUnaryOp::Floor => "floor",
        FloatUnaryOp::Ceil => "ceil",
        FloatUnaryOp::Round => "round",
    }
}

fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::Bool => "bool",
        DType::I32 => "int32",
        DType::U8 => "uint8",
        DType::U32 => "uint32",
        DType::F32 => "float32",
        DType::F64 => "float64",
        DType::F16 => "float16",
        DType::BF16 => "bfloat16",
    }
}

fn vtype_name(vtype: VarType) -> &'static str {
    match vtype {
        VarType::Index => "int64",
        VarType::Data(dtype) => dtype_name(dtype),
    }
}
