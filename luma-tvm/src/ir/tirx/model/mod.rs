pub mod buffer;
pub mod expr;
pub mod stmt;
pub mod var;
use super as tirx;
use crate::{ir::AttrValue, runtime::CompiledKernel};
pub use buffer::*;
pub use expr::*;
use std::collections::{HashMap, HashSet};
pub use stmt::*;
pub use var::*;

/// A TIR-level function.
#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    pub name: String,
    pub params: Vec<Param>,
    pub attrs: HashMap<String, AttrValue>,
    pub buffers: HashSet<Buffer>,
    pub body: Stmt,
}

/// The role and payload of a TIR function parameter.
#[derive(Clone, Debug, PartialEq)]
pub enum ParamKind {
    Input(Buffer),
    Output(Buffer),
    Scalar(Var),
}

/// A TIR-level function parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub index: usize,
    pub name: String,
    pub kind: ParamKind,
}

impl ParamKind {
    pub fn var(&self) -> Option<&Var> {
        match self {
            ParamKind::Scalar(var) => Some(var),
            ParamKind::Input(_) | ParamKind::Output(_) => None,
        }
    }

    pub fn buffer(&self) -> Option<&Buffer> {
        match self {
            ParamKind::Input(buffer) | ParamKind::Output(buffer) => Some(buffer),
            ParamKind::Scalar(_) => None,
        }
    }

    pub fn is_input(&self) -> bool {
        matches!(self, ParamKind::Input(_))
    }

    pub fn is_output(&self) -> bool {
        matches!(self, ParamKind::Output(_))
    }
}

impl Param {
    pub fn new(index: usize, kind: ParamKind) -> Self {
        let name = match &kind {
            ParamKind::Input(buffer) | ParamKind::Output(buffer) => buffer.name.clone(),
            ParamKind::Scalar(var) => var.name.clone(),
        };
        Self { index, name, kind }
    }

    pub fn var(&self) -> Option<&Var> {
        self.kind.var()
    }

    pub fn buffer(&self) -> Option<&Buffer> {
        self.kind.buffer()
    }

    pub fn is_input(&self) -> bool {
        self.kind.is_input()
    }

    pub fn is_output(&self) -> bool {
        self.kind.is_output()
    }
}

impl Function {
    pub fn compile<B: CompiledKernel>(&self, options: &B::Options) -> tirx::Result<B> {
        let exe = B::compile(self, options).map_err(|e| tirx::Error::Compile(e.to_string()))?;
        Ok(exe)
    }
}
