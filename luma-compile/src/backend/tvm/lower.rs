use super::{TvmCompileError, TvmCompileResult};
use crate::{Node, NodeOp, ConstData, Graph, ValueId, Scalar};
use luma_tensor::{BinaryOp, DType, FloatDType, IntDType, ReduceOp, Shape};
use luma_tvm::ir::{self, TensorType, relax, te, tirx};
use std::collections::HashMap;

pub(crate) struct ConstSpec {
    pub(crate)dtype: DType,
    pub(crate)shape: Shape,
    pub(crate)data: ConstData,
}

pub(crate) fn graph_to_module(graph: &Graph) -> TvmCompileResult<(luma_tvm::Module, Vec<ConstSpec>)> {
    // 收集计算图中的常量
    // 过滤计算图中的 Value，取出其中有数据（模型参数）的 value id
    let mut constant_ids: Vec<ValueId> = graph.values.iter().filter(|value| value.data.is_some()).map(|value| value.id).collect();
    // 按照 id 顺序排列
    constant_ids.sort_unstable();

    // 收集常量
    let mut constant_specs = Vec::with_capacity(constant_ids.len());
    for &id in &constant_ids {
        let value = graph.value(id);
        constant_specs.push(ConstSpec {
            dtype: value.dtype,
            shape: value.shape.clone(),
            data: value.data.as_ref().expect("filtered constant").clone(),
        });
    }

    // 新建 Module 对象、顶层 relax Function
    let mut module = luma_tvm::Module::new();
    let mut main = relax::FunctionBuilder::new("main", output_type(graph)?);
    // 图使用 ValueId 记录计算的传播，上一个 Node 会计算出下一个 Node 要使用的 Value
    // 记录 ValueId 到 relax::Value 的映射。
    let mut env: HashMap<ValueId, relax::Value> = HashMap::new();

    // 收集计算图的输入参数
    for (i, &id) in graph.inputs.iter().enumerate() {
        // 计算图的输入，作为顶层函数的输入，插入到 relax 函数
        let value = graph.value(id);
        let ty = tensor_type(value)?;
        let v = main.param_tensor(format!("input{i}"), ty.shape, ty.dtype);
        // 记录输入参数的 id 是什么 relax::Value
        env.insert(id, v);
    }
    // 收集计算图的常量
    for &id in &constant_ids {
        let value = graph.value(id);
        let ty = tensor_type(value)?;
        let v = main.param_tensor(format!("const{id}"), ty.shape, ty.dtype);
        env.insert(id, v);
    }

    // 遍历计算图的结点，每个结点是一个 tir::Function
    for (i, node) in graph.nodes.iter().enumerate() {
        // Node -> tir::Function 插入到 module
        let name = format!("node{i}");
        let func = lower_node(graph, i, &name, node)?;
        module.add_tir(func)?;

        // func 只是函数，需要收集 node 输入 value -> 到 relax::Value
        let args = node
            .inputs
            .iter()
            // 根据拓扑排序，一定是可以 get 的
            .map(|id| env.get(id).cloned().ok_or(TvmCompileError::MissingValue(*id)))
            .collect::<TvmCompileResult<Vec<_>>>()?;
        // 当前只能支持一个输出
        let out_id = *node.outputs.first().ok_or(TvmCompileError::NoOutputs)?;
        // 推理输出 shape
        let out_ty = tensor_type(graph.value(out_id))?;
        // 插入 call_tir 表达式，指定被调函数名 + 输入参数 values + 输出目标的 value
        let result = main.call_tir(format!("v{out_id}"), name, args, vec![out_ty])?;
        env.insert(out_id, result);
    }

    main.ret(build_ret(&graph.outputs, &env)?);
    module.add_relax(main.build()?)?;
    module.set_entry("main")?;
    module.validate()?;

    Ok((module, constant_specs))
}


fn lower_node(graph: &Graph, index: usize, name: &str, node: &Node) -> TvmCompileResult<tirx::Function> {
    let out_id = *node.outputs.first().ok_or(TvmCompileError::NoOutputs)?;
    let out_value = graph.value(out_id);

    let inputs = node
        .inputs
        .iter()
        .enumerate()
        .map(|(i, &id)| -> TvmCompileResult<te::Tensor> {
            let value = graph.value(id);
            let dtype = to_data_type(value.dtype)?;
            Ok(te::placeholder(value.shape.dims().to_vec(), dtype, format!("in{i}"))?)
        })
        .collect::<TvmCompileResult<Vec<_>>>()?;

    let out = match &node.op {
        NodeOp::Binary(op) => {
            require_arity(&inputs, 2, index, &node.op)?;
            te::ops::binary(&inputs[0], &inputs[1], to_binary_op(*op))?
        }
        NodeOp::BinaryScalarRhs(scalar, op) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::binary_scalar_rhs(&inputs[0], to_scalar_expr(*scalar)?, to_binary_op(*op))?
        }
        NodeOp::BinaryScalarLhs(scalar, op) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::binary_scalar_lhs(to_scalar_expr(*scalar)?, &inputs[0], to_binary_op(*op))?
        }
        NodeOp::Cmp(op) => {
            require_arity(&inputs, 2, index, &node.op)?;
            te::ops::cmp(&inputs[0], &inputs[1], *op)?
        }
        NodeOp::CmpScalar(scalar, op) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::cmp_scalar(&inputs[0], to_scalar_expr(*scalar)?, *op)?
        }
        NodeOp::Cast(dtype) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::cast(&inputs[0], to_data_type(*dtype)?)?
        }
        NodeOp::FloatUnary(op) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::float_unary(&inputs[0], *op)?
        }
        NodeOp::And => {
            require_arity(&inputs, 2, index, &node.op)?;
            te::ops::and(&inputs[0], &inputs[1])?
        }
        NodeOp::Or => {
            require_arity(&inputs, 2, index, &node.op)?;
            te::ops::or(&inputs[0], &inputs[1])?
        }
        NodeOp::Xor => {
            require_arity(&inputs, 2, index, &node.op)?;
            te::ops::xor(&inputs[0], &inputs[1])?
        }
        NodeOp::Not => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::not(&inputs[0])?
        }
        NodeOp::Matmul => {
            require_arity(&inputs, 2, index, &node.op)?;
            te::ops::matmul(&inputs[0], &inputs[1])?
        }
        NodeOp::Reduce(op, dims) => {
            require_arity(&inputs, 1, index, &node.op)?;
            let kind = match op {
                ReduceOp::Sum => te::ReduceKind::Sum,
                ReduceOp::Max => te::ReduceKind::Max,
                ReduceOp::Min => te::ReduceKind::Min,
                ReduceOp::Mean | ReduceOp::Prod => {
                    return Err(TvmCompileError::UnsupportedNode { node: index, op: node.op.to_string() });
                }
            };
            if dims.len() != 1 {
                return Err(TvmCompileError::UnsupportedNode { node: index, op: format!("{} only supports one reduce axis", node.op) });
            }
            let keepdim = out_value.shape.rank() == inputs[0].shape().rank();
            te::ops::reduce(&inputs[0], kind, dims[0], keepdim)?
        }
        NodeOp::Reshape => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::reshape(&inputs[0], out_value.shape.dims().to_vec())?
        }
        NodeOp::Transpose(d1, d2) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::transpose(&inputs[0], *d1, *d2)?
        }
        NodeOp::Permute(dims) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::permute(&inputs[0], dims)?
        }
        NodeOp::Broadcast => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::broadcast(&inputs[0], out_value.shape.dims().to_vec())?
        }
        NodeOp::Squeeze(dim) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::squeeze(&inputs[0], *dim)?
        }
        NodeOp::Unsqueeze(dim) => {
            require_arity(&inputs, 1, index, &node.op)?;
            te::ops::unsqueeze(&inputs[0], *dim)?
        }
        other => return Err(TvmCompileError::UnsupportedNode { node: index, op: other.to_string() }),
    };

    if out.shape() != out_value.shape.dims() {
        return Err(TvmCompileError::UnsupportedNode { node: index, op: format!("{} output shape mismatch", node.op) });
    }
    if out.dtype()? != to_data_type(out_value.dtype)? {
        return Err(TvmCompileError::UnsupportedNode { node: index, op: format!("{} output dtype mismatch", node.op) });
    }

    te::lower_named(name, &out).map_err(Into::into)
}

fn require_arity(inputs: &[te::Tensor], expected: usize, index: usize, op: &NodeOp) -> TvmCompileResult<()> {
    if inputs.len() == expected {
        Ok(())
    } else {
        Err(TvmCompileError::UnsupportedNode { node: index, op: format!("{op} with {} inputs, expected {expected}", inputs.len()) })
    }
}

fn to_binary_op(op: BinaryOp) -> ir::BinaryOp {
    match op {
        BinaryOp::Add => ir::BinaryOp::Add,
        BinaryOp::Mul => ir::BinaryOp::Mul,
        BinaryOp::Sub => ir::BinaryOp::Sub,
        BinaryOp::Div => ir::BinaryOp::Div,
        BinaryOp::Maximum => ir::BinaryOp::Max,
        BinaryOp::Minimum => ir::BinaryOp::Min,
    }
}

fn to_scalar_expr(scalar: Scalar) -> TvmCompileResult<te::Expr> {
    Ok(match scalar {
        Scalar::F64(value) => te::Expr::FloatImm { dtype: FloatDType::F32, value },
        Scalar::I64(value) => te::Expr::IntImm {
            dtype: IntDType::I32,
            value: i32::try_from(value).map_err(|_| TvmCompileError::ScalarOutOfRange(value))? as i64,
        },
        Scalar::Bool(value) => te::Expr::BoolImm(value),
    })
}

fn to_data_type(dtype: DType) -> TvmCompileResult<DType> {
    match dtype {
        DType::F32 => Ok(DType::F32),
        DType::I32 => Ok(DType::I32),
        DType::Bool => Ok(DType::Bool),
        other => Err(TvmCompileError::UnsupportedDType(other)),
    }
}

fn tensor_type(value: &crate::Value) -> TvmCompileResult<TensorType> {
    Ok(TensorType::new(value.shape.dims().to_vec(), to_data_type(value.dtype)?))
}

fn output_type(graph: &Graph) -> TvmCompileResult<relax::ValueType> {
    if graph.outputs.is_empty() {
        return Err(TvmCompileError::NoOutputs);
    }
    let types = graph
        .outputs
        .iter()
        .map(|&id| tensor_type(graph.value(id)).map(relax::ValueType::Tensor))
        .collect::<TvmCompileResult<Vec<_>>>()?;
    Ok(if types.len() == 1 { types.into_iter().next().expect("one output") } else { relax::ValueType::Tuple(types) })
}

fn build_ret(outputs: &[ValueId], env: &HashMap<ValueId, relax::Value>) -> TvmCompileResult<relax::Expr> {
    if outputs.is_empty() {
        return Err(TvmCompileError::NoOutputs);
    }
    let values = outputs
        .iter()
        .map(|id| env.get(id).map(|value| value.expr()).ok_or(TvmCompileError::MissingValue(*id)))
        .collect::<TvmCompileResult<Vec<_>>>()?;
    Ok(if values.len() == 1 { values.into_iter().next().expect("one output") } else { relax::Expr::Tuple(values) })
}
