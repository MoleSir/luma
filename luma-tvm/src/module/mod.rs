mod error;
mod validate;
use crate::{
    ir::{relax, tirx},
    runtime::{CompiledKernel, RuntimeResult, VMExecutable},
};
pub use error::{ModuleError, ModuleResult};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Module {
    functions: Vec<ModuleFunc>,
    entry: Option<String>,
}

/// A function body stored in a [`crate::module::Module`].
#[derive(Clone, Debug, PartialEq)]
pub enum FuncBody {
    Tir(tirx::Function),
    Relax(relax::Function),
}

/// A named function entry in an [`crate::module::Module`].
#[derive(Clone, Debug, PartialEq)]
pub struct ModuleFunc {
    pub name: String,
    pub body: FuncBody,
}

impl Module {
    pub fn new() -> Self {
        Self::default()
    }

    /// Compile this module into a self-contained executable.
    ///
    /// The module is borrowed, so it remains available for inspection or
    /// compiling for another backend.
    pub fn compile<C: CompiledKernel>(&self, options: &C::Options) -> RuntimeResult<VMExecutable<C>> {
        VMExecutable::<C>::compile(self, options)
    }

    /// Add a TIR function under its own name.
    pub fn add_tir(&mut self, func: tirx::Function) -> ModuleResult<()> {
        self.add(FuncBody::Tir(func))
    }

    /// Add a Relax function under its own name.
    pub fn add_relax(&mut self, func: relax::Function) -> ModuleResult<()> {
        self.add(FuncBody::Relax(func))
    }

    /// Add a function body under the name carried by the function itself.
    pub fn add(&mut self, body: FuncBody) -> ModuleResult<()> {
        let name = match &body {
            FuncBody::Tir(func) => func.name.clone(),
            FuncBody::Relax(func) => func.name.clone(),
        };
        if name.is_empty() {
            return Err(ModuleError::EmptyFunctionName);
        }
        if self.get(&name).is_some() {
            return Err(ModuleError::DuplicateName(name));
        }
        self.functions.push(ModuleFunc { name, body });
        Ok(())
    }

    pub fn set_entry(&mut self, name: impl Into<String>) -> ModuleResult<()> {
        let name = name.into();
        if self.get(&name).is_none() {
            return Err(ModuleError::UnknownFunction(name));
        }
        self.entry = Some(name);
        Ok(())
    }

    pub fn entry(&self) -> Option<&str> {
        self.entry.as_deref()
    }

    pub fn get(&self, name: &str) -> Option<&ModuleFunc> {
        self.functions.iter().find(|func| func.name == name)
    }

    pub fn functions(&self) -> impl Iterator<Item = &ModuleFunc> {
        self.functions.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_tir_function(name: &str) -> tirx::Function {
        tirx::Function {
            name: name.into(),
            params: Vec::new(),
            buffers: Default::default(),
            attrs: Default::default(),
            body: tirx::Stmt::Seq(Vec::new()),
        }
    }

    fn empty_relax_function() -> relax::Function {
        relax::Function::new("relax_main", Vec::new(), relax::ValueType::Tuple(Vec::new()))
    }

    #[test]
    fn add_and_find_function() {
        let mut module = Module::new();
        module.add_tir(empty_tir_function("main")).unwrap();
        assert_eq!(module.get("main").unwrap().name, "main");
        module.set_entry("main").unwrap();
        assert_eq!(module.entry(), Some("main"));
    }

    #[test]
    fn duplicate_name_is_rejected() {
        let mut module = Module::new();
        module.add_tir(empty_tir_function("main")).unwrap();
        assert!(matches!(module.add_tir(empty_tir_function("main")), Err(ModuleError::DuplicateName(_))));
    }

    #[test]
    fn accepts_mixed_tir_and_relax_functions() {
        let mut module = Module::new();
        module.add_tir(empty_tir_function("tir_main")).unwrap();
        module.add_relax(empty_relax_function()).unwrap();
        assert_eq!(module.functions().count(), 2);
        assert!(matches!(module.get("tir_main").unwrap().body, FuncBody::Tir(_)));
        assert!(matches!(module.get("relax_main").unwrap().body, FuncBody::Relax(_)));
    }

    #[test]
    fn entry_is_set_and_unknown_entry_is_rejected() {
        let mut module = Module::new();
        module.add_tir(empty_tir_function("main")).unwrap();
        module.set_entry("main").unwrap();
        assert_eq!(module.entry(), Some("main"));
        assert!(matches!(module.set_entry("missing"), Err(ModuleError::UnknownFunction(_))));
    }

    #[test]
    fn empty_function_name_is_rejected() {
        let mut module = Module::new();
        assert!(matches!(module.add_tir(empty_tir_function("")), Err(ModuleError::EmptyFunctionName)));
    }
}
