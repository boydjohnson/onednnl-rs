#![allow(non_snake_case)]
use {
    crate::{
        element::Element,
        engine::Engine,
        error::{check, DnnlError},
    },
    buffer::AlignedBuffer,
    descriptor::{DataTypeQuery, MemoryDescriptor},
    onednnl_sys::{
        dnnl_data_type_size, dnnl_data_type_t, dnnl_engine_kind_t, dnnl_memory, dnnl_memory_create,
        dnnl_memory_destroy, dnnl_memory_get_data_handle, dnnl_memory_t, dnnl_status_t,
        DNNL_GPU_RUNTIME, DNNL_RUNTIME_OCL, DNNL_RUNTIME_SYCL,
    },
    std::{ffi::c_void, sync::Arc},
};

/// Get the size for a data type.
pub fn data_type_size(ty: dnnl_data_type_t::Type) -> usize {
    unsafe { dnnl_data_type_size(ty) }
}

/// Memory without an underlying buffer
pub const DNNL_MEMORY_NONE: *mut c_void = std::ptr::null_mut();

/// Memory with library allocated buffer
pub const DNNL_MEMORY_ALLOCATE: *mut c_void = (usize::MAX) as *mut c_void;

pub mod buffer;
pub mod descriptor;
pub mod format_tag;

/// Where a memory's data lives. Private: the handle points into it, so
/// swapping it out would leave oneDNN writing to a freed buffer.
#[derive(Debug)]
enum Buffer<T> {
    /// A buffer the memory owns.
    User(AlignedBuffer<T>),
    /// A buffer oneDNN allocated and frees with the handle.
    Library,
    /// No buffer.
    None,
}

/// A oneDNN memory object holding elements of type `T`.
///
/// `T` must be the [`Element`] type of the descriptor's data type: the
/// constructors return [`DnnlError::InvalidDataType`] otherwise. For a data
/// type without an element type (such as `bf16` without the `half` feature)
/// there is no `Memory`.
///
/// One [`Primitive::execute`](crate::primitive::Primitive::execute) call can
/// take memories of different element types, through [`ExecArg`](crate::primitive::ExecArg).
///
/// The descriptor and buffer can't be swapped out from under the handle:
///
/// ```compile_fail,E0616
/// use {
///     onednnl::{
///         engine::Engine,
///         memory::{descriptor::MemoryDescriptor, format_tag::FormatTag, Memory},
///     },
///     onednnl_sys::dnnl_data_type_t::dnnl_f32,
/// };
///
/// let engine = Engine::new(Engine::CPU, 0).unwrap();
/// let mut memory = Memory::<f32>::new_with_library_buffer(
///     engine,
///     MemoryDescriptor::new([3], dnnl_f32, FormatTag::x).unwrap(),
/// )
/// .unwrap();
/// memory.desc = MemoryDescriptor::new([1000], dnnl_f32, FormatTag::x).unwrap();
/// ```
#[derive(Debug)]
pub struct Memory<T: Element> {
    pub(crate) handle: dnnl_memory_t,
    engine: Arc<Engine>,
    buffer: Buffer<T>,
    desc: MemoryDescriptor,
}

/// Checks that `T` is the element type of `desc`'s data type.
fn check_element<T: Element>(desc: &MemoryDescriptor) -> Result<(), DnnlError> {
    if desc.query::<DataTypeQuery>()? == T::DATA_TYPE {
        Ok(())
    } else {
        Err(DnnlError::InvalidDataType)
    }
}

impl<T: Element> Memory<T> {
    /// Creates a new memory object with a user-allocated buffer.
    ///
    /// The memory takes ownership of `buffer` and frees it on drop.
    ///
    /// # Errors
    ///
    /// - [`DnnlError::InvalidDataType`] when `T` isn't the element type of
    ///   `desc`'s data type.
    /// - [`DnnlError::InvalidArguments`] when `buffer` is smaller than `desc`
    ///   needs ([`MemoryDescriptor::get_size`] bytes).
    ///
    /// # Example
    ///
    /// ```
    /// use {
    ///     onednnl::{
    ///         engine::Engine,
    ///         error::DnnlError,
    ///         memory::{
    ///             buffer::AlignedBuffer, data_type_size, descriptor::MemoryDescriptor,
    ///             format_tag::FormatTag, Memory,
    ///         },
    ///     },
    ///     onednnl_sys::dnnl_data_type_t::dnnl_f32,
    ///     std::{ffi::c_void, sync::Arc},
    /// };
    ///
    /// let engine = Arc::new(Engine::new(Engine::CPU, 0).unwrap());
    ///
    /// let dims = [1, 3, 224, 224, 112, 112];
    ///
    /// let mem_desc = MemoryDescriptor::new(dims, dnnl_f32, FormatTag::abcdef).unwrap();
    /// let mut buffer =
    ///     AlignedBuffer::<f32>::zeroed(mem_desc.get_size() / data_type_size(dnnl_f32)).unwrap();
    /// let memory = Memory::new_with_user_buffer(Arc::clone(&engine), mem_desc, buffer);
    /// assert!(memory.is_ok());
    /// ```
    pub fn new_with_user_buffer(
        engine: Arc<Engine>,
        desc: MemoryDescriptor,
        buffer: AlignedBuffer<T>,
    ) -> Result<Self, DnnlError> {
        check_element::<T>(&desc)?;
        if std::mem::size_of_val(buffer.as_slice()) < desc.get_size() {
            return Err(DnnlError::InvalidArguments);
        }

        let mut handle = std::ptr::null_mut::<dnnl_memory>();

        let status = match engine.get_kind() {
            Ok(dnnl_engine_kind_t::dnnl_cpu) => unsafe {
                dnnl_memory_create(
                    &mut handle,
                    desc.handle,
                    engine.handle,
                    buffer.ptr.as_ptr() as *mut c_void,
                )
            },
            Ok(dnnl_engine_kind_t::dnnl_gpu) => {
                if DNNL_GPU_RUNTIME == DNNL_RUNTIME_SYCL {
                    todo!("Add SYCL interop")
                } else if DNNL_GPU_RUNTIME == DNNL_RUNTIME_OCL {
                    todo!("Add OCL interop")
                } else {
                    todo!("Return Error for lack of a GPU Runtime")
                }
            }
            Ok(dnnl_engine_kind_t::dnnl_any_engine) => {
                todo!("Add DNNL ANY interop")
            }
            Ok(_) => {
                panic!("Unexpected engine kind type type")
            }
            Err(e) => return Err(e),
        };

        if status == dnnl_status_t::dnnl_success {
            Ok(Memory {
                handle,
                engine,
                buffer: Buffer::User(buffer),
                desc,
            })
        } else {
            Err(status.into())
        }
    }

    /// Creates a new memory object with a library-allocated buffer.
    ///
    /// Returns [`DnnlError::InvalidDataType`] when `T` isn't the element type
    /// of `desc`'s data type.
    ///
    /// # Example
    ///
    /// ```
    /// use {
    ///     onednnl::{
    ///         engine::Engine,
    ///         error::DnnlError,
    ///         memory::{descriptor::MemoryDescriptor, format_tag::FormatTag, Memory},
    ///     },
    ///     onednnl_sys::dnnl_data_type_t::dnnl_f32,
    ///     std::{ffi::c_void, sync::Arc},
    /// };
    ///
    /// let engine = Arc::new(Engine::new(Engine::CPU, 0).unwrap());
    ///
    /// let dims = [1, 3, 224, 224];
    ///
    /// let mem_desc = MemoryDescriptor::new(dims, dnnl_f32, FormatTag::abcd).unwrap();
    ///
    /// let memory = Memory::<f32>::new_with_library_buffer(Arc::clone(&engine), mem_desc);
    /// assert!(memory.is_ok());
    /// ```
    pub fn new_with_library_buffer(
        engine: Arc<Engine>,
        desc: MemoryDescriptor,
    ) -> Result<Self, DnnlError> {
        check_element::<T>(&desc)?;
        let mut handle = std::ptr::null_mut::<dnnl_memory>();
        let status = unsafe {
            dnnl_memory_create(
                &mut handle,
                desc.handle,
                engine.handle,
                DNNL_MEMORY_ALLOCATE,
            )
        };

        if status == dnnl_status_t::dnnl_success {
            Ok(Self {
                handle,
                buffer: Buffer::Library,
                engine,
                desc,
            })
        } else {
            Err(status.into())
        }
    }

    /// Creates a new memory object without an underlying buffer.
    ///
    /// Returns [`DnnlError::InvalidDataType`] when `T` isn't the element type
    /// of `desc`'s data type.
    ///
    /// # Example
    ///
    /// ```
    /// use {
    ///     onednnl::{
    ///         engine::Engine,
    ///         error::DnnlError,
    ///         memory::{descriptor::MemoryDescriptor, format_tag::FormatTag, Memory},
    ///     },
    ///     onednnl_sys::dnnl_data_type_t::dnnl_f32,
    ///     std::{ffi::c_void, sync::Arc},
    /// };
    ///
    /// let engine = Arc::new(Engine::new(Engine::CPU, 0).unwrap());
    ///
    /// let dims = [1, 3, 224, 224, 112, 112];
    ///
    /// let mem_desc = MemoryDescriptor::new(dims, dnnl_f32, FormatTag::abcdef).unwrap();
    ///
    /// let memory = Memory::<f32>::new_without_buffer(Arc::clone(&engine), mem_desc);
    /// assert!(memory.is_ok());
    /// ```
    pub fn new_without_buffer(
        engine: Arc<Engine>,
        desc: MemoryDescriptor,
    ) -> Result<Self, DnnlError> {
        check_element::<T>(&desc)?;
        let mut handle = std::ptr::null_mut::<dnnl_memory>();
        let status = unsafe {
            dnnl_memory_create(&mut handle, desc.handle, engine.handle, DNNL_MEMORY_NONE)
        };

        if status == dnnl_status_t::dnnl_success {
            Ok(Self {
                handle,
                buffer: Buffer::None,
                engine,
                desc,
            })
        } else {
            Err(status.into())
        }
    }

    /// The engine the memory was created on.
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// The memory's descriptor.
    pub fn desc(&self) -> &MemoryDescriptor {
        &self.desc
    }

    /// The start and length of the memory's data, on a CPU engine.
    fn data(&self) -> Result<(*mut T, usize), DnnlError> {
        if self.engine.get_kind()? != Engine::CPU {
            return Err(DnnlError::Unsupported);
        }
        match &self.buffer {
            Buffer::User(buffer) => Ok((buffer.ptr.as_ptr(), buffer.len())),
            Buffer::Library => {
                let len = self.desc.get_size() / std::mem::size_of::<T>();
                let mut ptr: *mut c_void = std::ptr::null_mut();
                check(unsafe { dnnl_memory_get_data_handle(self.handle, &mut ptr) })?;
                if ptr.is_null() && len > 0 {
                    return Err(DnnlError::NonNullViolated);
                }
                Ok((ptr as *mut T, len))
            }
            Buffer::None => Err(DnnlError::InvalidArguments),
        }
    }

    /// The memory's data.
    ///
    /// For a user buffer this is the whole buffer, which may be longer than
    /// the descriptor needs. For a library buffer it's the descriptor's
    /// [`get_size`](MemoryDescriptor::get_size) bytes.
    ///
    /// Returns [`DnnlError::InvalidArguments`] for a memory without a buffer,
    /// and [`DnnlError::Unsupported`] on an engine other than the CPU.
    pub fn as_slice(&self) -> Result<&[T], DnnlError> {
        let (ptr, len) = self.data()?;
        if len == 0 {
            return Ok(&[]);
        }
        // `ptr` holds `len` `T`s: it's the owned buffer, or oneDNN's buffer of
        // the descriptor's size. No primitive writes it while `self` is
        // borrowed, since outputs take `&mut Memory`.
        Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
    }

    /// The memory's data, mutably. See [`as_slice`](Memory::as_slice).
    pub fn as_mut_slice(&mut self) -> Result<&mut [T], DnnlError> {
        let (ptr, len) = self.data()?;
        if len == 0 {
            return Ok(&mut []);
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
    }

    /// Copies the memory's data out. See [`as_slice`](Memory::as_slice).
    pub fn to_vec(&self) -> Result<Vec<T>, DnnlError> {
        Ok(self.as_slice()?.to_vec())
    }
}

impl<T: Element> Drop for Memory<T> {
    fn drop(&mut self) {
        unsafe { dnnl_memory_destroy(self.handle) };
    }
}

unsafe impl<T: Element> Sync for Memory<T> {}
unsafe impl<T: Element> Send for Memory<T> {}

mod sealed {
    pub trait Sealed {
        fn raw_handle(&self) -> onednnl_sys::dnnl_memory_t;

        /// Bytes oneDNN may read or write through the memory's data handle.
        fn capacity_bytes(&self) -> usize;
    }
}

/// A [`Memory`] of any element type, for passing memories of different types
/// to one [`Primitive::execute`](crate::primitive::Primitive::execute) call.
pub trait AnyMemory: sealed::Sealed {
    /// The memory's descriptor.
    fn desc(&self) -> &MemoryDescriptor;

    /// The descriptor's data type.
    fn data_type(&self) -> dnnl_data_type_t::Type;
}

impl<T: Element> sealed::Sealed for Memory<T> {
    fn raw_handle(&self) -> dnnl_memory_t {
        self.handle
    }

    fn capacity_bytes(&self) -> usize {
        match &self.buffer {
            Buffer::User(buffer) => std::mem::size_of_val(buffer.as_slice()),
            Buffer::Library => self.desc.get_size(),
            Buffer::None => 0,
        }
    }
}

impl<T: Element> AnyMemory for Memory<T> {
    fn desc(&self) -> &MemoryDescriptor {
        &self.desc
    }

    fn data_type(&self) -> dnnl_data_type_t::Type {
        T::DATA_TYPE
    }
}

/// The raw handle of any memory.
pub(crate) fn raw_handle(memory: &dyn AnyMemory) -> dnnl_memory_t {
    sealed::Sealed::raw_handle(memory)
}

/// Bytes oneDNN may read or write through any memory's data handle.
pub(crate) fn capacity_bytes(memory: &dyn AnyMemory) -> usize {
    sealed::Sealed::capacity_bytes(memory)
}
