/// Define a globally allocated, monotonically increasing id newtype.
///
/// The counter is per-type: each expansion has its own `static`. Invoke this
/// at the definition site of the id (`VarId` next to `Var`, `TensorId` next to
/// `Tensor`, ...), not here.
macro_rules! define_id {
    ($name:ident) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub(crate) u64);

        impl $name {
            pub(crate) fn new() -> Self {
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                Self(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "{}", self.0)
            }
        }
    };
}

pub(crate) use define_id;
