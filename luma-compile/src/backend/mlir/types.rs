//! luma `DType` → mlirs type mapping and row-major strides.

use super::{MlirError, MlirResult};
use luma_tensor::DType;
use mlirs::Ref;
use mlirs::ir::{Context, Type};

pub(super) fn mlir_type(ctx: &mut Context, dtype: DType) -> MlirResult<Ref<Type>> {
    Ok(match dtype {
        DType::F32 => ctx.type_f32(),
        DType::F64 => ctx.type_f64(),
        DType::F16 | DType::BF16 => return Err(MlirError::Unsupported(format!("{dtype:?} (M2)"))),
        DType::I32 | DType::U32 => ctx.type_i32(),
        DType::U8 => ctx.type_i8(),
        DType::Bool => ctx.type_i1(),
    })
}

pub(super) fn memref_type(ctx: &mut Context, shape: &[usize], dtype: DType) -> MlirResult<Ref<Type>> {
    let element = mlir_type(ctx, dtype)?;
    Ok(ctx.type_memref(element, shape.to_vec()))
}

pub(super) fn row_major(shape: &[usize]) -> Vec<usize> {
    let mut acc = 1usize;
    let mut strides = vec![0; shape.len()];
    for i in (0..shape.len()).rev() {
        strides[i] = acc;
        acc = acc.saturating_mul(shape[i]);
    }
    strides
}
