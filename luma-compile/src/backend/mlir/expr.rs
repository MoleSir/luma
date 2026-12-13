//! Elementwise expressions built as typed mlirs operations.
//!
//! The input values are `linalg.generic` body arguments; the returned value is
//! what the region yields.

use super::types::mlir_type;
use super::{MlirError, MlirResult};
use crate::{NodeOp, Scalar};
use luma_tensor::{BinaryOp, CmpOp, DType, FloatUnaryOp, UnaryOp};
use mlirs::Ref;
use mlirs::dialects::arith::{self, CmpFPredicate, CmpIPredicate};
use mlirs::dialects::math;
use mlirs::ir::{Context, Value};

pub(super) fn emit_expr(
    ctx: &mut Context,
    op: &NodeOp,
    inputs: &[Ref<Value>],
    input_dtypes: &[DType],
    out_dtype: DType,
) -> MlirResult<Ref<Value>> {
    match op {
        NodeOp::Binary(bin) => emit_binary(ctx, *bin, out_dtype, inputs[0].clone(), inputs[1].clone()),
        NodeOp::BinaryScalarRhs(scalar, bin) => {
            let lhs = inputs[0].clone();
            let rhs = emit_scalar(ctx, *scalar, input_dtypes[0])?;
            emit_binary(ctx, *bin, out_dtype, lhs, rhs)
        }
        NodeOp::BinaryScalarLhs(scalar, bin) => {
            let lhs = emit_scalar(ctx, *scalar, input_dtypes[0])?;
            let rhs = inputs[0].clone();
            emit_binary(ctx, *bin, out_dtype, lhs, rhs)
        }
        NodeOp::Cmp(cmp) => emit_cmp(ctx, *cmp, input_dtypes[0], inputs[0].clone(), inputs[1].clone()),
        NodeOp::CmpScalar(scalar, cmp) => {
            let lhs = inputs[0].clone();
            let rhs = emit_scalar(ctx, *scalar, input_dtypes[0])?;
            emit_cmp(ctx, *cmp, input_dtypes[0], lhs, rhs)
        }
        NodeOp::Cast(dtype) => emit_cast(ctx, input_dtypes[0], *dtype, inputs[0].clone()),
        NodeOp::Unary(unary) => emit_float_unary_op(ctx, *unary, out_dtype, inputs[0].clone()),
        NodeOp::UnaryI(unary) => emit_int_unary_op(ctx, *unary, out_dtype, inputs[0].clone()),
        NodeOp::FloatUnary(unary) => emit_float_unary(ctx, *unary, out_dtype, inputs[0].clone()),
        NodeOp::And => Ok(arith::andi(ctx, inputs[0].clone(), inputs[1].clone())?),
        NodeOp::Or => Ok(arith::ori(ctx, inputs[0].clone(), inputs[1].clone())?),
        NodeOp::Xor => Ok(arith::xori(ctx, inputs[0].clone(), inputs[1].clone())?),
        NodeOp::Not => {
            let one = int_const(ctx, 1, DType::Bool)?;
            Ok(arith::xori(ctx, inputs[0].clone(), one)?)
        }
        _ => Err(MlirError::Unsupported(format!("expression {op}"))),
    }
}

fn float_const(ctx: &mut Context, value: f64, dtype: DType) -> MlirResult<Ref<Value>> {
    let ty = mlir_type(ctx, dtype)?;
    let value = match dtype {
        DType::F32 => (value as f32) as f64,
        DType::F64 => value,
        _ => return Err(MlirError::Unsupported(format!("float constant of {dtype:?}"))),
    };
    Ok(arith::constant(ctx, ty, value)?)
}

fn int_const(ctx: &mut Context, value: i64, dtype: DType) -> MlirResult<Ref<Value>> {
    let ty = mlir_type(ctx, dtype)?;
    if dtype == DType::Bool {
        return Ok(arith::constant(ctx, ty, value != 0)?);
    }
    Ok(arith::constant(ctx, ty, value)?)
}

fn zero_const(ctx: &mut Context, dtype: DType) -> MlirResult<Ref<Value>> {
    if dtype.is_float() { float_const(ctx, 0.0, dtype) } else { int_const(ctx, 0, dtype) }
}

fn emit_scalar(ctx: &mut Context, scalar: Scalar, dtype: DType) -> MlirResult<Ref<Value>> {
    match (scalar, dtype) {
        (Scalar::F64(value), dt) if dt.is_float() => float_const(ctx, value, dt),
        (Scalar::I64(value), dt) if dt.is_int() => int_const(ctx, value, dt),
        (Scalar::Bool(value), DType::Bool) => int_const(ctx, value as i64, DType::Bool),
        (Scalar::F64(value), dt) if dt.is_int() => int_const(ctx, value as i64, dt),
        (Scalar::I64(value), dt) if dt.is_float() => float_const(ctx, value as f64, dt),
        _ => Err(MlirError::Unsupported(format!("scalar {scalar} for dtype {dtype:?}"))),
    }
}

fn emit_binary(ctx: &mut Context, op: BinaryOp, dtype: DType, lhs: Ref<Value>, rhs: Ref<Value>) -> MlirResult<Ref<Value>> {
    use luma_tensor::DTypeKindTag::{Float, Int};
    Ok(match (dtype.kind(), op) {
        (Float, BinaryOp::Add) => arith::addf(ctx, lhs, rhs)?,
        (Float, BinaryOp::Sub) => arith::subf(ctx, lhs, rhs)?,
        (Float, BinaryOp::Mul) => arith::mulf(ctx, lhs, rhs)?,
        (Float, BinaryOp::Div) => arith::divf(ctx, lhs, rhs)?,
        (Float, BinaryOp::Maximum) => arith::maxnumf(ctx, lhs, rhs)?,
        (Float, BinaryOp::Minimum) => arith::minnumf(ctx, lhs, rhs)?,
        (Int, BinaryOp::Add) => arith::addi(ctx, lhs, rhs)?,
        (Int, BinaryOp::Sub) => arith::subi(ctx, lhs, rhs)?,
        (Int, BinaryOp::Mul) => arith::muli(ctx, lhs, rhs)?,
        (Int, BinaryOp::Div) => {
            if int_signed(dtype) {
                arith::divsi(ctx, lhs, rhs)?
            } else {
                arith::divui(ctx, lhs, rhs)?
            }
        }
        (Int, BinaryOp::Maximum) => {
            if int_signed(dtype) {
                arith::maxsi(ctx, lhs, rhs)?
            } else {
                arith::maxui(ctx, lhs, rhs)?
            }
        }
        (Int, BinaryOp::Minimum) => {
            if int_signed(dtype) {
                arith::minsi(ctx, lhs, rhs)?
            } else {
                arith::minui(ctx, lhs, rhs)?
            }
        }
        _ => return Err(MlirError::Unsupported(format!("{op:?} on {dtype:?}"))),
    })
}

fn emit_cmp(ctx: &mut Context, op: CmpOp, dtype: DType, lhs: Ref<Value>, rhs: Ref<Value>) -> MlirResult<Ref<Value>> {
    use luma_tensor::DTypeKindTag::{Bool, Float, Int};
    Ok(match (dtype.kind(), op) {
        (Float, CmpOp::Eq) => arith::cmpf(ctx, CmpFPredicate::OEQ, lhs, rhs)?,
        (Float, CmpOp::Ne) => arith::cmpf(ctx, CmpFPredicate::ONE, lhs, rhs)?,
        (Float, CmpOp::Le) => arith::cmpf(ctx, CmpFPredicate::OLE, lhs, rhs)?,
        (Float, CmpOp::Ge) => arith::cmpf(ctx, CmpFPredicate::OGE, lhs, rhs)?,
        (Float, CmpOp::Lt) => arith::cmpf(ctx, CmpFPredicate::OLT, lhs, rhs)?,
        (Float, CmpOp::Gt) => arith::cmpf(ctx, CmpFPredicate::OGT, lhs, rhs)?,
        (Int, CmpOp::Eq) => arith::cmpi(ctx, CmpIPredicate::Eq, lhs, rhs)?,
        (Int, CmpOp::Ne) => arith::cmpi(ctx, CmpIPredicate::Ne, lhs, rhs)?,
        (Int, CmpOp::Le) => {
            let pred = if int_signed(dtype) { CmpIPredicate::Sle } else { CmpIPredicate::Ule };
            arith::cmpi(ctx, pred, lhs, rhs)?
        }
        (Int, CmpOp::Ge) => {
            let pred = if int_signed(dtype) { CmpIPredicate::Sge } else { CmpIPredicate::Uge };
            arith::cmpi(ctx, pred, lhs, rhs)?
        }
        (Int, CmpOp::Lt) => {
            let pred = if int_signed(dtype) { CmpIPredicate::Slt } else { CmpIPredicate::Ult };
            arith::cmpi(ctx, pred, lhs, rhs)?
        }
        (Int, CmpOp::Gt) => {
            let pred = if int_signed(dtype) { CmpIPredicate::Sgt } else { CmpIPredicate::Ugt };
            arith::cmpi(ctx, pred, lhs, rhs)?
        }
        (Bool, CmpOp::Eq) => arith::cmpi(ctx, CmpIPredicate::Eq, lhs, rhs)?,
        (Bool, CmpOp::Ne) => arith::cmpi(ctx, CmpIPredicate::Ne, lhs, rhs)?,
        _ => return Err(MlirError::Unsupported(format!("{op:?} on {dtype:?}"))),
    })
}

fn emit_cast(ctx: &mut Context, src: DType, dst: DType, input: Ref<Value>) -> MlirResult<Ref<Value>> {
    use luma_tensor::DTypeKindTag::{Bool, Float, Int};
    if src == dst {
        return Ok(input);
    }
    let dst_ty = mlir_type(ctx, dst)?;
    Ok(match (src.kind(), dst.kind()) {
        (Float, Float) => {
            if bit_width(dst) > bit_width(src) {
                arith::extf(ctx, input, dst_ty)?
            } else {
                arith::truncf(ctx, input, dst_ty)?
            }
        }
        (Int, Int) => {
            if bit_width(dst) > bit_width(src) {
                if int_signed(src) { arith::extsi(ctx, input, dst_ty)? } else { arith::extui(ctx, input, dst_ty)? }
            } else if bit_width(dst) < bit_width(src) {
                arith::trunci(ctx, input, dst_ty)?
            } else {
                input
            }
        }
        (Int, Float) => {
            if int_signed(src) {
                arith::sitofp(ctx, input, dst_ty)?
            } else {
                arith::uitofp(ctx, input, dst_ty)?
            }
        }
        (Float, Int) => {
            if int_signed(dst) {
                arith::fptosi(ctx, input, dst_ty)?
            } else {
                arith::fptoui(ctx, input, dst_ty)?
            }
        }
        (Bool, Int) => arith::extui(ctx, input, dst_ty)?,
        (Bool, Float) => arith::uitofp(ctx, input, dst_ty)?,
        (Float, Bool) => {
            let zero = zero_const(ctx, src)?;
            arith::cmpf(ctx, CmpFPredicate::ONE, input, zero)?
        }
        (Int, Bool) => {
            let zero = zero_const(ctx, src)?;
            arith::cmpi(ctx, CmpIPredicate::Ne, input, zero)?
        }
        (Bool, Bool) => input,
    })
}

fn emit_float_unary_op(ctx: &mut Context, op: UnaryOp<f64>, dtype: DType, x: Ref<Value>) -> MlirResult<Ref<Value>> {
    if !dtype.is_float() {
        return Err(MlirError::Unsupported(format!("{op:?} on {dtype:?}")));
    }
    Ok(match op {
        UnaryOp::Neg => arith::negf(ctx, x)?,
        UnaryOp::Abs => math::absf(ctx, x)?,
        UnaryOp::Sign => emit_sign_float(ctx, dtype, x)?,
        UnaryOp::Affine(mul, add) => {
            let m = float_const(ctx, mul, dtype)?;
            let a = float_const(ctx, add, dtype)?;
            let scaled = arith::mulf(ctx, x, m)?;
            arith::addf(ctx, scaled, a)?
        }
        UnaryOp::Pow(exp) => {
            let e = float_const(ctx, exp, dtype)?;
            math::powf(ctx, x, e)?
        }
        UnaryOp::Clamp(min, max) => {
            let mut cur = x;
            if let Some(min) = min {
                let c = float_const(ctx, min, dtype)?;
                cur = arith::maxnumf(ctx, cur, c)?;
            }
            if let Some(max) = max {
                let c = float_const(ctx, max, dtype)?;
                cur = arith::minnumf(ctx, cur, c)?;
            }
            cur
        }
    })
}

fn emit_int_unary_op(ctx: &mut Context, op: UnaryOp<i64>, dtype: DType, x: Ref<Value>) -> MlirResult<Ref<Value>> {
    if !dtype.is_int() {
        return Err(MlirError::Unsupported(format!("{op:?} on {dtype:?}")));
    }
    Ok(match op {
        UnaryOp::Neg => {
            let zero = int_const(ctx, 0, dtype)?;
            arith::subi(ctx, zero, x)?
        }
        UnaryOp::Abs => math::absi(ctx, x)?,
        UnaryOp::Sign => emit_sign_int(ctx, dtype, x)?,
        UnaryOp::Affine(mul, add) => {
            let m = int_const(ctx, mul, dtype)?;
            let a = int_const(ctx, add, dtype)?;
            let scaled = arith::muli(ctx, x, m)?;
            arith::addi(ctx, scaled, a)?
        }
        UnaryOp::Pow(exp) => {
            let e = int_const(ctx, exp, dtype)?;
            math::ipowi(ctx, x, e)?
        }
        UnaryOp::Clamp(min, max) => {
            let mut cur = x;
            if let Some(min) = min {
                let c = int_const(ctx, min, dtype)?;
                cur = if int_signed(dtype) { arith::maxsi(ctx, cur, c)? } else { arith::maxui(ctx, cur, c)? };
            }
            if let Some(max) = max {
                let c = int_const(ctx, max, dtype)?;
                cur = if int_signed(dtype) { arith::minsi(ctx, cur, c)? } else { arith::minui(ctx, cur, c)? };
            }
            cur
        }
    })
}

fn emit_sign_float(ctx: &mut Context, dtype: DType, x: Ref<Value>) -> MlirResult<Ref<Value>> {
    let one = float_const(ctx, 1.0, dtype)?;
    let sign = math::copysign(ctx, one, x.clone())?;
    let is_nan = arith::cmpf(ctx, CmpFPredicate::UNO, x.clone(), x.clone())?;
    Ok(arith::select(ctx, is_nan, x, sign)?)
}

fn emit_sign_int(ctx: &mut Context, dtype: DType, x: Ref<Value>) -> MlirResult<Ref<Value>> {
    let zero = int_const(ctx, 0, dtype)?;
    let one = int_const(ctx, 1, dtype)?;
    if int_signed(dtype) {
        let neg_one = int_const(ctx, -1, dtype)?;
        let pos = arith::cmpi(ctx, CmpIPredicate::Sgt, x.clone(), zero.clone())?;
        let neg = arith::cmpi(ctx, CmpIPredicate::Slt, x.clone(), zero.clone())?;
        let pos_or_zero = arith::select(ctx, pos, one, zero)?;
        Ok(arith::select(ctx, neg, neg_one, pos_or_zero)?)
    } else {
        let pos = arith::cmpi(ctx, CmpIPredicate::Ugt, x, zero.clone())?;
        Ok(arith::select(ctx, pos, one, zero)?)
    }
}

fn emit_float_unary(ctx: &mut Context, op: FloatUnaryOp, dtype: DType, x: Ref<Value>) -> MlirResult<Ref<Value>> {
    if !dtype.is_float() {
        return Err(MlirError::Unsupported(format!("{op:?} on {dtype:?}")));
    }
    Ok(match op {
        FloatUnaryOp::Exp => math::exp(ctx, x)?,
        FloatUnaryOp::Ln => math::log(ctx, x)?,
        FloatUnaryOp::Sin => math::sin(ctx, x)?,
        FloatUnaryOp::Cos => math::cos(ctx, x)?,
        FloatUnaryOp::Tanh => math::tanh(ctx, x)?,
        FloatUnaryOp::Sqr => arith::mulf(ctx, x.clone(), x)?,
        FloatUnaryOp::Sqrt => math::sqrt(ctx, x)?,
        FloatUnaryOp::Recip => {
            let one = float_const(ctx, 1.0, dtype)?;
            arith::divf(ctx, one, x)?
        }
        FloatUnaryOp::Relu => {
            let zero = float_const(ctx, 0.0, dtype)?;
            arith::maxnumf(ctx, x, zero)?
        }
        FloatUnaryOp::LeakyRelu(slope) => {
            let zero = float_const(ctx, 0.0, dtype)?;
            let slope = float_const(ctx, slope, dtype)?;
            let pos = arith::cmpf(ctx, CmpFPredicate::OGT, x.clone(), zero)?;
            let neg = arith::mulf(ctx, x.clone(), slope)?;
            arith::select(ctx, pos, x, neg)?
        }
        FloatUnaryOp::Sigmoid => {
            let one = float_const(ctx, 1.0, dtype)?;
            let neg = arith::negf(ctx, x)?;
            let exp = math::exp(ctx, neg)?;
            let den = arith::addf(ctx, one.clone(), exp)?;
            arith::divf(ctx, one, den)?
        }
        FloatUnaryOp::Silu => {
            let one = float_const(ctx, 1.0, dtype)?;
            let neg = arith::negf(ctx, x.clone())?;
            let exp = math::exp(ctx, neg)?;
            let den = arith::addf(ctx, one, exp)?;
            arith::divf(ctx, x, den)?
        }
        FloatUnaryOp::Gelu => emit_gelu(ctx, dtype, x, false)?,
        FloatUnaryOp::GeluErf => emit_gelu(ctx, dtype, x, true)?,
        FloatUnaryOp::Erf => math::erf(ctx, x)?,
        FloatUnaryOp::Floor => math::floor(ctx, x)?,
        FloatUnaryOp::Ceil => math::ceil(ctx, x)?,
        FloatUnaryOp::Round => math::round(ctx, x)?,
    })
}

fn emit_gelu(ctx: &mut Context, dtype: DType, x: Ref<Value>, erf: bool) -> MlirResult<Ref<Value>> {
    let half = float_const(ctx, 0.5, dtype)?;
    let one = float_const(ctx, 1.0, dtype)?;
    let inner = if erf {
        let frac = float_const(ctx, std::f64::consts::FRAC_1_SQRT_2, dtype)?;
        let scaled = arith::mulf(ctx, x.clone(), frac)?;
        math::erf(ctx, scaled)?
    } else {
        let coef = float_const(ctx, 0.044715, dtype)?;
        let sqrt_2_over_pi = float_const(ctx, 0.797_884_560_802_865_4, dtype)?;
        let x2 = arith::mulf(ctx, x.clone(), x.clone())?;
        let x3 = arith::mulf(ctx, x2, x.clone())?;
        let cx3 = arith::mulf(ctx, coef, x3)?;
        let sum = arith::addf(ctx, x.clone(), cx3)?;
        let scaled = arith::mulf(ctx, sqrt_2_over_pi, sum)?;
        math::tanh(ctx, scaled)?
    };
    let one_plus = arith::addf(ctx, one, inner)?;
    let half_x = arith::mulf(ctx, half, x)?;
    Ok(arith::mulf(ctx, half_x, one_plus)?)
}

fn int_signed(dtype: DType) -> bool {
    matches!(dtype, DType::I32)
}

fn bit_width(dtype: DType) -> u32 {
    match dtype {
        DType::F32 | DType::I32 | DType::U32 => 32,
        DType::F64 => 64,
        DType::F16 | DType::BF16 => 16,
        DType::U8 => 8,
        DType::Bool => 1,
    }
}
