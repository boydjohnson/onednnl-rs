use {
    crate::error::DnnlError,
    std::{
        alloc::{alloc, alloc_zeroed, dealloc, Layout},
        ptr::NonNull,
    },
};

/// A heap buffer of `T`s, aligned for `T`.
///
/// An empty buffer (or one of a zero-size `T`) allocates nothing: the
/// allocator mustn't be asked for zero bytes.
#[derive(Debug)]
pub struct AlignedBuffer<T> {
    pub(crate) ptr: NonNull<T>,
    size: usize,
    layout: Layout,
}

impl<T> AlignedBuffer<T> {
    /// Allocates room for `length` `T`s with `allocate`, which gets a layout
    /// of non-zero size.
    fn allocate(length: usize, allocate: unsafe fn(Layout) -> *mut u8) -> Result<Self, DnnlError> {
        let layout = Layout::array::<T>(length).map_err(|_| DnnlError::InvalidLayout)?;
        let ptr = if layout.size() == 0 {
            NonNull::dangling()
        } else {
            NonNull::new(unsafe { allocate(layout) } as *mut T).ok_or(DnnlError::OutOfMemory)?
        };
        Ok(Self {
            ptr,
            size: length,
            layout,
        })
    }

    /// Allocates a buffer holding a copy of `data`.
    pub fn new(data: &[T]) -> Result<Self, DnnlError>
    where
        T: Copy,
    {
        let buffer = Self::allocate(data.len(), alloc)?;
        // `buffer` has room for `data.len()` `T`s, and is a fresh allocation
        // (or dangling with nothing to copy).
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), buffer.ptr.as_ptr(), data.len());
        }
        Ok(buffer)
    }

    /// Allocates a buffer of `length` `T`s with every byte zero.
    ///
    /// For the element types of [`Element`](crate::element::Element), zero
    /// bytes are the value zero.
    pub fn zeroed(length: usize) -> Result<Self, DnnlError>
    where
        T: crate::element::Element,
    {
        Self::allocate(length, alloc_zeroed)
    }

    /// Number of `T`s in the buffer.
    pub fn len(&self) -> usize {
        self.size
    }

    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Returns an immutable slice to the buffer's data.
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.size) }
    }

    /// Returns a mutable slice to the buffer's data.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.size) }
    }
}

impl<T> Drop for AlignedBuffer<T> {
    fn drop(&mut self) {
        if self.layout.size() != 0 {
            unsafe { dealloc(self.ptr.as_ptr() as *mut u8, self.layout) };
        }
    }
}
