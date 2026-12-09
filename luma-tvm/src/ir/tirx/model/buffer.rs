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
