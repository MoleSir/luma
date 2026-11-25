pub mod c;
pub mod rust;
use luma_tensor::{Device, DynTensor};
use crate::tir::PrimFunc;

/// A compiled execution backend for a single [`PrimFunc`].
///
/// Implementations are device-specific: the C backend uses `Cpu`, while a
/// future GPU backend would use its own device type. The trait is deliberately
/// small — compilation produces `Self`, and `execute` runs one call.
pub trait CompileBackend: Sized {
    type Dev: Device;
    type Error: std::error::Error;

    /// Compile `func` for `device`. The backend instance is the compiled artifact.
    fn compile(func: &PrimFunc, device: &Self::Dev) -> Result<Self, Self::Error>;

    /// Run one call.
    ///
    /// Inputs follow the order of non-output buffer parameters in
    /// `PrimFunc::params`; the returned outputs follow the order of written
    /// buffer parameters.
    fn execute(&self, inputs: &[DynTensor<Self::Dev>]) -> Result<Vec<DynTensor<Self::Dev>>, Self::Error>;
}
