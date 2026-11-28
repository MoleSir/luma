use super::FuncId;

#[derive(Debug, thiserror::Error)]
pub enum ModuleError {
    #[error("duplicate function name `{0}`")]
    DuplicateName(String),

    #[error("entry function {0} is not in the module")]
    MissingEntry(FuncId),

    #[error("function {0} is not in the module")]
    UnknownFunction(FuncId),
}

pub type ModuleResult<T> = std::result::Result<T, ModuleError>;
