mod error;
mod validate;
pub use crate::ir::FuncId;
use crate::ir::{relax, tir};
pub use error::{ModuleError, ModuleResult};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Module {
    functions: Vec<ModuleFunc>,
    entry: Option<FuncId>,
}

/// A function body stored in a [`crate::module::IRModule`].
#[derive(Clone, Debug, PartialEq)]
pub enum FuncBody {
    Tir(tir::Function),
    Relax(relax::Function),
}

/// A named function entry in an [`crate::module::IRModule`].
#[derive(Clone, Debug, PartialEq)]
pub struct ModuleFunc {
    pub id: FuncId,
    pub name: String,
    pub body: FuncBody,
}

impl Module {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_tir(&mut self, name: impl Into<String>, func: tir::Function) -> ModuleResult<FuncId> {
        self.add(name, FuncBody::Tir(func))
    }

    pub fn add_relax(&mut self, name: impl Into<String>, func: relax::Function) -> ModuleResult<FuncId> {
        self.add(name, FuncBody::Relax(func))
    }

    pub fn add(&mut self, name: impl Into<String>, body: FuncBody) -> ModuleResult<FuncId> {
        let name = name.into();
        if self.functions.iter().any(|func| func.name == name) {
            return Err(ModuleError::DuplicateName(name));
        }
        let id = FuncId::new();
        self.functions.push(ModuleFunc { id, name, body });
        Ok(id)
    }

    pub fn set_entry(&mut self, id: FuncId) -> ModuleResult<()> {
        if self.get(id).is_none() {
            return Err(ModuleError::UnknownFunction(id));
        }
        self.entry = Some(id);
        Ok(())
    }

    pub fn entry(&self) -> Option<FuncId> {
        self.entry
    }

    pub fn get(&self, id: FuncId) -> Option<&ModuleFunc> {
        self.functions.iter().find(|func| func.id == id)
    }

    pub fn find(&self, name: &str) -> Option<&ModuleFunc> {
        self.functions.iter().find(|func| func.name == name)
    }

    pub fn functions(&self) -> impl Iterator<Item = &ModuleFunc> {
        self.functions.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_tir_function() -> tir::Function {
        tir::Function { params: Vec::new(), buffers: Default::default(), attrs: Default::default(), body: tir::Stmt::Seq(Vec::new()) }
    }

    fn empty_relax_function() -> relax::Function {
        relax::Function::new("relax_main", Vec::new(), relax::ValueType::Tuple(Vec::new()))
    }

    #[test]
    fn add_and_find_function() {
        let mut module = Module::new();
        let id = module.add_tir("main", empty_tir_function()).unwrap();
        assert_eq!(module.find("main").unwrap().id, id);
        module.set_entry(id).unwrap();
        assert_eq!(module.entry(), Some(id));
    }

    #[test]
    fn duplicate_name_is_rejected() {
        let mut module = Module::new();
        module.add_tir("main", empty_tir_function()).unwrap();
        assert!(matches!(module.add_tir("main", empty_tir_function()), Err(ModuleError::DuplicateName(_))));
    }

    #[test]
    fn accepts_mixed_tir_and_relax_functions() {
        let mut module = Module::new();
        let tir_id = module.add_tir("tir_main", empty_tir_function()).unwrap();
        let relax_id = module.add_relax("relax_main", empty_relax_function()).unwrap();
        assert_eq!(module.functions().count(), 2);
        assert!(matches!(module.get(tir_id).unwrap().body, FuncBody::Tir(_)));
        assert!(matches!(module.get(relax_id).unwrap().body, FuncBody::Relax(_)));
    }

    #[test]
    fn entry_is_set_and_unknown_entry_is_rejected() {
        let mut module = Module::new();
        let id = module.add_tir("main", empty_tir_function()).unwrap();
        module.set_entry(id).unwrap();
        assert_eq!(module.entry(), Some(id));
        assert!(matches!(module.set_entry(FuncId::new()), Err(ModuleError::UnknownFunction(_))));
    }
}
