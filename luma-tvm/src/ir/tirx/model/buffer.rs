use crate::ir::tirx::{Error, Expr, Result, Stmt, StoreStmt};
use crate::ir::{DType, Layout, Shape, TensorType};
use std::fmt::Display;
use std::hash::{Hash, Hasher};
use std::ops::Deref;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug)]
pub struct BufferImpl {
    pub name: String,
    pub layout: Layout,
    pub dtype: DType,
    pub kind: BufferKind,
    pub data_ptr: BufferDataPtr,
}

#[derive(Clone, Debug)]
pub struct Buffer(pub(crate) Arc<BufferImpl>);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferDataPtr(pub(crate) u64);

impl BufferDataPtr {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

impl Display for BufferDataPtr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Display for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferKind {
    Param,
    Local,
    Shared,
}

impl Buffer {
    pub fn new(name: impl Into<String>, shape: impl Into<Shape>, dtype: DType, kind: BufferKind) -> Self {
        Self::from_layout(name, Layout::contiguous(shape.into()), dtype, kind)
    }

    pub fn new_with_layout(name: impl Into<String>, layout: Layout, dtype: DType, kind: BufferKind) -> Result<Self> {
        let buffer = Self::from_layout(name, layout, dtype, kind);
        buffer.validate()?;
        Ok(buffer)
    }

    pub fn new_strided(
        name: impl Into<String>,
        shape: impl Into<Shape>,
        dtype: DType,
        kind: BufferKind,
        strides: Vec<usize>,
        start_offset: usize,
    ) -> Result<Self> {
        Self::new_with_layout(name, Layout::new(shape, strides, start_offset), dtype, kind)
    }

    pub fn new_param(name: impl Into<String>, shape: impl Into<Shape>, dtype: DType) -> Self {
        Buffer::new(name, shape, dtype, BufferKind::Param)
    }

    pub fn new_local(name: impl Into<String>, shape: impl Into<Shape>, dtype: DType) -> Self {
        Buffer::new(name, shape, dtype, BufferKind::Local)
    }

    pub fn new_shared(name: impl Into<String>, shape: impl Into<Shape>, dtype: DType) -> Self {
        Buffer::new(name, shape, dtype, BufferKind::Shared)
    }

    pub fn ty(&self) -> TensorType {
        TensorType { shape: self.shape().clone(), dtype: self.dtype }
    }

    pub fn shape(&self) -> &Shape {
        self.layout.shape()
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn rank(&self) -> usize {
        self.layout.shape().rank()
    }

    pub fn strides(&self) -> &[usize] {
        self.layout.stride()
    }

    pub fn offset(&self) -> usize {
        self.layout.start_offset()
    }

    pub fn element_count(&self) -> usize {
        self.layout.element_count()
    }

    pub fn data_ptr(&self) -> BufferDataPtr {
        self.data_ptr
    }

    pub fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous()
    }

    /// Number of storage elements needed to cover this layout, including the
    /// start offset.
    pub fn storage_len(&self) -> Result<usize> {
        let dims = self.layout.dims();
        let strides = self.layout.stride();
        if dims.len() != strides.len() {
            return Err(Error::MalformedIr(format!("buffer `{}` has {} dimensions but {} strides", self.name, dims.len(), strides.len())));
        }
        if dims.contains(&0) {
            return Ok(0);
        }

        let mut len = self
            .layout
            .start_offset()
            .checked_add(1)
            .ok_or_else(|| Error::MalformedIr(format!("buffer `{}` storage size overflow", self.name)))?;
        for (&dim, &stride) in dims.iter().zip(strides) {
            let extent = (dim - 1)
                .checked_mul(stride)
                .ok_or_else(|| Error::MalformedIr(format!("buffer `{}` storage size overflow", self.name)))?;
            len = len.checked_add(extent).ok_or_else(|| Error::MalformedIr(format!("buffer `{}` storage size overflow", self.name)))?;
        }
        Ok(len)
    }

    fn validate(&self) -> Result<()> {
        self.storage_len()?;
        Ok(())
    }

    /// Create a new buffer view over the same storage.
    pub fn view(&self, layout: Layout) -> Result<Self> {
        self.view_named(format!("{}_view", self.name), layout)
    }

    pub fn view_named(&self, name: impl Into<String>, layout: Layout) -> Result<Self> {
        let buffer = Self::from_layout_with_data(name, layout, self.dtype, self.kind, self.data_ptr);
        buffer.validate()?;
        Ok(buffer)
    }

    /// Reshape a contiguous buffer as a view over the same storage.
    pub fn reshape(&self, shape: impl Into<Shape>) -> Result<Self> {
        self.reshape_named(format!("{}_reshape", self.name), shape)
    }

    pub fn reshape_named(&self, name: impl Into<String>, shape: impl Into<Shape>) -> Result<Self> {
        if !self.is_contiguous() {
            return Err(Error::Unsupported(format!("cannot reshape non-contiguous buffer `{}`", self.name)));
        }
        let shape = shape.into();
        if self.element_count() != shape.element_count() {
            return Err(Error::Unsupported(format!("reshape cannot change element count: {:?} -> {:?}", self.layout.dims(), shape.dims())));
        }
        let layout = Layout::contiguous_with_offset(shape, self.layout.start_offset());
        self.view_named(name, layout)
    }

    fn layout_view(&self, suffix: &str, layout: Layout) -> Result<Self> {
        self.view_named(format!("{}_{}", self.name, suffix), layout)
    }

    /// Swap two axes and return a view over the same storage.
    pub fn transpose(&self, dim1: usize, dim2: usize) -> Result<Self> {
        if dim1 == dim2 {
            return Ok(self.clone());
        }
        let layout = self.layout.transpose(dim1, dim2).map_err(layout_error)?;
        self.layout_view("transpose", layout)
    }

    /// Swap the last two axes.
    pub fn transpose_last(&self) -> Result<Self> {
        let rank = self.rank();
        if rank < 2 {
            return Err(Error::Unsupported(format!("transpose_last requires rank >= 2, buffer `{}` has rank {rank}", self.name)));
        }
        self.transpose(rank - 2, rank - 1)
    }

    /// Permute all axes.
    pub fn permute(&self, dims: &[usize]) -> Result<Self> {
        let layout = self.layout.permute(dims).map_err(layout_error)?;
        self.layout_view("permute", layout)
    }

    /// Narrow one axis to `[start, start + len)`.
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<Self> {
        let layout = self.layout.narrow(dim, start, len).map_err(layout_error)?;
        self.layout_view("narrow", layout)
    }

    /// Slice one axis with an explicit step.
    pub fn slice(&self, dim: usize, start: usize, end: usize, step: usize) -> Result<Self> {
        let layout = self.layout.slice(dim, start, end, step).map_err(layout_error)?;
        self.layout_view("slice", layout)
    }

    /// Broadcast to `shape`, right-aligning dimensions.
    ///
    /// The result contains zero strides and should be treated as read-only.
    pub fn broadcast_as(&self, shape: impl Into<Shape>) -> Result<Self> {
        let layout = self.layout.broadcast_as(shape).map_err(layout_error)?;
        self.layout_view("broadcast", layout)
    }

    /// Remove a size-one axis.
    pub fn squeeze(&self, dim: usize) -> Result<Self> {
        let dims = self.layout.dims();
        if dim >= dims.len() || dims[dim] != 1 {
            return Err(Error::Unsupported(format!("cannot squeeze dim {dim} of buffer `{}` with shape {:?}", self.name, dims)));
        }
        let mut new_dims = dims.to_vec();
        let mut strides = self.layout.stride().to_vec();
        new_dims.remove(dim);
        strides.remove(dim);
        let layout = Layout::new(new_dims, strides, self.layout.start_offset());
        self.layout_view("squeeze", layout)
    }

    /// Insert a size-one axis.
    pub fn unsqueeze(&self, dim: usize) -> Result<Self> {
        let dims = self.layout.dims();
        if dim > dims.len() {
            return Err(Error::Unsupported(format!("cannot unsqueeze dim {dim} of buffer `{}` with rank {}", self.name, dims.len())));
        }
        let mut new_dims = dims.to_vec();
        let mut strides = self.layout.stride().to_vec();
        new_dims.insert(dim, 1);
        let stride = if dim < strides.len() { strides[dim] } else { 1 };
        strides.insert(dim, stride);
        let layout = Layout::new(new_dims, strides, self.layout.start_offset());
        self.layout_view("unsqueeze", layout)
    }

    /// Flatten dimensions `start..=end` into one axis.
    pub fn flatten(&self, start: usize, end: usize) -> Result<Self> {
        let dims = self.layout.dims();
        if start > end || end >= dims.len() {
            return Err(Error::Unsupported(format!("cannot flatten dims {start}..={end} of buffer `{}` with shape {:?}", self.name, dims)));
        }
        let merged = dims[start..=end]
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| Error::Unsupported(format!("flatten shape overflow for buffer `{}`", self.name)))?;
        let mut new_dims = dims.to_vec();
        new_dims.splice(start..=end, [merged]);
        self.reshape(Shape::from(new_dims))
    }

    pub fn flatten_all(&self) -> Result<Self> {
        self.reshape(Shape::from(self.element_count()))
    }

    pub fn load(&self, indices: impl IntoIterator<Item = impl Into<Expr>>) -> Expr {
        Expr::BufferLoad { buffer: self.clone(), indices: indices.into_iter().map(Into::into).collect() }
    }

    pub fn store(&self, indices: impl IntoIterator<Item = impl Into<Expr>>, value: impl Into<Expr>) -> Stmt {
        Stmt::Store(StoreStmt { buffer: self.clone(), indices: indices.into_iter().map(Into::into).collect(), value: value.into() })
    }

    /// Convert multi-dimensional indices to a linear storage offset:
    ///
    /// ```text
    /// start_offset + sum(index[i] * stride[i])
    /// ```
    pub fn linearize(&self, indices: &[Expr]) -> Result<Expr> {
        let dims = self.layout.dims();
        let strides = self.layout.stride();
        if indices.len() != dims.len() {
            return Err(Error::IndexCountMismatch { buffer: self.name.clone(), expected: dims.len(), got: indices.len() });
        }
        if strides.len() != dims.len() {
            return Err(Error::MalformedIr(format!("buffer `{}` has {} dimensions but {} strides", self.name, dims.len(), strides.len())));
        }

        let mut terms = Vec::new();
        if self.layout.start_offset() != 0 {
            terms.push(Expr::index(self.layout.start_offset()));
        }
        for (index, &stride) in indices.iter().zip(strides) {
            match stride {
                0 => {}
                1 => terms.push(index.clone()),
                stride => terms.push(index.clone() * stride),
            }
        }

        Ok(match terms.len() {
            0 => Expr::index(0),
            1 => terms.pop().expect("one term"),
            _ => {
                let first = terms.remove(0);
                terms.into_iter().fold(first, |lhs, rhs| lhs + rhs)
            }
        })
    }
}

impl Buffer {
    fn from_layout(name: impl Into<String>, layout: Layout, dtype: DType, kind: BufferKind) -> Self {
        Self(Arc::new(BufferImpl { name: name.into(), layout, dtype, kind, data_ptr: BufferDataPtr::new() }))
    }

    fn from_layout_with_data(name: impl Into<String>, layout: Layout, dtype: DType, kind: BufferKind, data_ptr: BufferDataPtr) -> Self {
        Self(Arc::new(BufferImpl { name: name.into(), layout, dtype, kind, data_ptr }))
    }
}

fn layout_error(err: luma_tensor::Error) -> Error {
    Error::Unsupported(err.to_string())
}

impl BufferKind {
    pub fn as_str(self) -> &'static str {
        match self {
            BufferKind::Param => "param",
            BufferKind::Local => "local",
            BufferKind::Shared => "shared",
        }
    }
}

impl Display for BufferKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl PartialEq for Buffer {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Buffer {}

impl Hash for Buffer {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let ptr = Arc::as_ptr(&self.0);
        ptr.hash(state)
    }
}

impl Deref for Buffer {
    type Target = BufferImpl;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::tirx::Var;

    #[test]
    fn linearize_contiguous_buffer() {
        let buffer = Buffer::new_param("A", [2, 3], DType::F32);
        let i = Var::index("i");
        let j = Var::index("j");

        assert_eq!(buffer.linearize(&[i.expr(), j.expr()]).unwrap(), i.expr() * Expr::index(3) + j.expr());
    }

    #[test]
    fn linearize_uses_strides_and_offset() {
        let buffer = Buffer::new_with_layout("A", Layout::new([2, 3], vec![4, 1], 5), DType::F32, BufferKind::Local).unwrap();
        let i = Var::index("i");
        let j = Var::index("j");

        assert_eq!(buffer.linearize(&[i.expr(), j.expr()]).unwrap(), Expr::index(5) + i.expr() * Expr::index(4) + j.expr());
    }

    #[test]
    fn linearize_checks_rank() {
        let buffer = Buffer::new_param("A", [2, 3], DType::F32);
        let i = Var::index("i");

        assert!(matches!(buffer.linearize(&[i.expr()]), Err(Error::IndexCountMismatch { expected: 2, got: 1, .. })));
    }
}

#[cfg(test)]
mod data_ptr_tests {
    use super::*;

    #[test]
    fn buffers_have_distinct_data_ptrs() {
        let a = Buffer::new_local("A", [2, 3], DType::F32);
        let b = Buffer::new_local("B", [2, 3], DType::F32);
        assert_ne!(a.data_ptr(), b.data_ptr());
        assert_eq!(a.clone().data_ptr(), a.data_ptr());
        assert_eq!(a, a.clone());
    }

    #[test]
    fn views_share_data_ptr_but_not_identity() {
        let base = Buffer::new_local("A", [2, 3], DType::F32);
        let view = base.view(Layout::new([3, 2], vec![1, 3], 0)).unwrap();

        assert_eq!(base.data_ptr(), view.data_ptr());
        assert_ne!(base, view);
        assert_eq!(view.shape().dims(), &[3, 2]);
    }

    #[test]
    fn reshape_is_zero_copy() {
        let base = Buffer::new_local("A", [2, 3], DType::F32);
        let view = base.reshape([3, 2]).unwrap();

        assert_eq!(base.data_ptr(), view.data_ptr());
        assert_eq!(view.shape().dims(), &[3, 2]);
        assert!(view.is_contiguous());
    }

    #[test]
    fn reshape_rejects_element_count_change() {
        let base = Buffer::new_local("A", [2, 3], DType::F32);
        assert!(matches!(base.reshape([4, 2]), Err(Error::Unsupported(_))));
    }

    #[test]
    fn reshape_rejects_non_contiguous_layout() {
        let base = Buffer::new_strided("A", [2, 3], DType::F32, BufferKind::Local, vec![4, 1], 0).unwrap();
        assert!(matches!(base.reshape([3, 2]), Err(Error::Unsupported(_))));
    }

    #[test]
    fn storage_len_includes_strides_and_offset() {
        let dense = Buffer::new_local("A", [2, 3], DType::F32);
        assert_eq!(dense.storage_len().unwrap(), 6);
        assert!(dense.is_contiguous());

        let padded = Buffer::new_strided("P", [16, 16], DType::F32, BufferKind::Shared, vec![17, 1], 0).unwrap();
        assert_eq!(padded.storage_len().unwrap(), 271);
        assert!(!padded.is_contiguous());

        let offset = Buffer::new_strided("O", [2, 3], DType::F32, BufferKind::Local, vec![4, 1], 5).unwrap();
        assert_eq!(offset.storage_len().unwrap(), 12);
    }
}

#[cfg(test)]
mod view_tests {
    use super::*;

    fn buffer() -> Buffer {
        Buffer::new_local("A", [2, 3], DType::F32)
    }

    #[test]
    fn transpose_is_a_view() {
        let base = buffer();
        let view = base.transpose(0, 1).unwrap();

        assert_eq!(base.data_ptr(), view.data_ptr());
        assert_eq!(view.shape().dims(), &[3, 2]);
        assert_eq!(view.strides(), &[1, 3]);
        assert_ne!(base, view);
    }

    #[test]
    fn transpose_last_swaps_last_two_axes() {
        let base = Buffer::new_local("A", [2, 3, 4], DType::F32);
        let view = base.transpose_last().unwrap();
        assert_eq!(view.shape().dims(), &[2, 4, 3]);
        assert_eq!(view.strides(), &[12, 1, 4]);
    }

    #[test]
    fn permute_is_a_view() {
        let base = Buffer::new_local("A", [2, 3, 4], DType::F32);
        let view = base.permute(&[2, 0, 1]).unwrap();
        assert_eq!(view.shape().dims(), &[4, 2, 3]);
        assert_eq!(view.strides(), &[1, 12, 4]);
        assert_eq!(base.data_ptr(), view.data_ptr());
    }

    #[test]
    fn narrow_sets_offset_and_slice_sets_stride() {
        let base = buffer();
        let narrowed = base.narrow(1, 1, 2).unwrap();
        assert_eq!(narrowed.shape().dims(), &[2, 2]);
        assert_eq!(narrowed.offset(), 1);
        assert_eq!(narrowed.strides(), &[3, 1]);

        let sliced = base.slice(1, 0, 3, 2).unwrap();
        assert_eq!(sliced.shape().dims(), &[2, 2]);
        assert_eq!(sliced.strides(), &[3, 2]);
    }

    #[test]
    fn broadcast_uses_zero_stride() {
        let base = Buffer::new_local("A", [3], DType::F32);
        let view = base.broadcast_as([2, 3]).unwrap();
        assert_eq!(view.shape().dims(), &[2, 3]);
        assert_eq!(view.strides(), &[0, 1]);
        assert_eq!(base.data_ptr(), view.data_ptr());
    }

    #[test]
    fn squeeze_and_unsqueeze() {
        let base = Buffer::new_local("A", [2, 3], DType::F32);
        let unsqueezed = base.unsqueeze(1).unwrap();
        assert_eq!(unsqueezed.shape().dims(), &[2, 1, 3]);
        assert_eq!(unsqueezed.strides(), &[3, 1, 1]);

        let squeezed = unsqueezed.squeeze(1).unwrap();
        assert_eq!(squeezed.shape().dims(), &[2, 3]);
        assert_eq!(squeezed.strides(), &[3, 1]);
        assert!(base.squeeze(0).is_err());
    }

    #[test]
    fn flatten_contiguous_buffer() {
        let base = buffer();
        let flat = base.flatten(0, 1).unwrap();
        assert_eq!(flat.shape().dims(), &[6]);
        assert_eq!(flat.strides(), &[1]);
        assert_eq!(base.data_ptr(), flat.data_ptr());
    }

    #[test]
    fn flatten_rejects_non_contiguous_buffer() {
        let base = buffer();
        let transposed = base.transpose(0, 1).unwrap();
        assert!(transposed.flatten(0, 1).is_err());
    }
}
