use {
    super::{
        logical::LogicalTensor,
        sealed::{Sealed, TensorInfo},
        tensor::mem_size,
        AnyTensor,
    },
    crate::{
        element::Element,
        engine::Engine,
        error::{check, DnnlError},
        memory::{data_type_size, descriptor::new_plain_descriptor, DNNL_MEMORY_ALLOCATE},
    },
    onednnl_sys::{
        dnnl_data_type_t, dnnl_graph_tensor_create, dnnl_graph_tensor_destroy,
        dnnl_graph_tensor_get_data_handle, dnnl_graph_tensor_t, dnnl_memory_create,
        dnnl_memory_destroy, dnnl_memory_map_data, dnnl_memory_t, dnnl_memory_unmap_data,
    },
    std::{
        ffi::c_void,
        marker::PhantomData,
        mem::ManuallyDrop,
        ops::{Deref, DerefMut},
        ptr::NonNull,
        sync::Arc,
    },
};

/// A graph tensor whose buffer oneDNN allocates on the tensor's engine:
/// device memory on a GPU engine, host memory on a CPU engine.
///
/// It's how a compiled partition runs on a GPU, where a
/// [`Tensor`](super::tensor::Tensor)'s host memory can't be used. Pass it to
/// [`CompiledPartition::execute`](crate::graph::compiled_partition::CompiledPartition::execute)
/// on a stream of the same engine.
///
/// The buffer isn't host memory, so there are no slice views. Read and write
/// it through [`map`](DeviceTensor::map), which on a GPU copies the data to the
/// host and back.
///
/// ```
/// use onednnl::{
///     engine::Engine,
///     graph::tensor::{device::DeviceTensor, logical::LogicalTensor},
///     onednnl_sys::{
///         dnnl_data_type_t::dnnl_f32, dnnl_graph_layout_type_t::dnnl_graph_layout_type_strided,
///         dnnl_graph_tensor_property_t::dnnl_graph_tensor_property_variable,
///     },
/// };
///
/// // Works the same with `Engine::GPU`.
/// let engine = Engine::new(Engine::CPU, 0).unwrap();
/// let lt = LogicalTensor::new_with_dims(
///     0,
///     dnnl_f32,
///     &[3],
///     dnnl_graph_layout_type_strided,
///     dnnl_graph_tensor_property_variable,
/// )
/// .unwrap();
///
/// let mut tensor = DeviceTensor::new(&lt, &engine).unwrap();
/// tensor
///     .map::<f32>()
///     .unwrap()
///     .copy_from_slice(&[1.0, 2.0, 3.0]);
/// assert_eq!(*tensor.map::<f32>().unwrap(), [1.0, 2.0, 3.0]);
/// ```
///
/// A mapping borrows the tensor mutably, so it can't be mapped twice or run
/// while mapped:
///
/// ```compile_fail,E0499
/// # use onednnl::{
/// #     engine::Engine,
/// #     graph::tensor::{device::DeviceTensor, logical::LogicalTensor},
/// #     onednnl_sys::{
/// #         dnnl_data_type_t::dnnl_f32, dnnl_graph_layout_type_t::dnnl_graph_layout_type_strided,
/// #         dnnl_graph_tensor_property_t::dnnl_graph_tensor_property_variable,
/// #     },
/// # };
/// # let engine = Engine::new(Engine::CPU, 0).unwrap();
/// # let lt = LogicalTensor::new_with_dims(
/// #     0,
/// #     dnnl_f32,
/// #     &[3],
/// #     dnnl_graph_layout_type_strided,
/// #     dnnl_graph_tensor_property_variable,
/// # )
/// # .unwrap();
/// let mut tensor = DeviceTensor::new(&lt, &engine).unwrap();
/// let first = tensor.map::<f32>().unwrap();
/// let second = tensor.map::<f32>().unwrap(); // already mapped
/// # drop((first, second));
/// ```
#[derive(Debug)]
pub struct DeviceTensor {
    handle: dnnl_graph_tensor_t,
    /// A memory object over the same buffer, used only to map it: the graph
    /// API has no map of its own.
    memory: dnnl_memory_t,
    /// Bytes the logical tensor takes, all of them allocated.
    bytes: usize,
    id: usize,
    data_type: dnnl_data_type_t::Type,
    /// oneDNN's tensor points at the engine without owning it, and frees the
    /// buffer through it.
    engine: Arc<Engine>,
}

impl DeviceTensor {
    /// Creates a tensor whose buffer oneDNN allocates on `engine`, zeroed.
    /// Works for any data type; [`map`](DeviceTensor::map) needs a matching
    /// [`Element`] type.
    ///
    /// Returns [`DnnlError::InvalidArguments`] when the logical tensor doesn't
    /// have known dims and a strided or opaque layout, or takes no bytes.
    pub fn new(logical_tensor: &LogicalTensor, engine: &Arc<Engine>) -> Result<Self, DnnlError> {
        let bytes = mem_size(logical_tensor)?;
        if bytes == 0 {
            return Err(DnnlError::InvalidArguments);
        }
        let mut handle = std::ptr::null_mut();
        check(unsafe {
            dnnl_graph_tensor_create(
                &mut handle,
                &logical_tensor.handle,
                engine.handle,
                DNNL_MEMORY_ALLOCATE,
            )
        })?;
        // From here on, dropping `tensor` destroys what's been created.
        let mut tensor = Self {
            handle,
            memory: std::ptr::null_mut(),
            bytes,
            id: logical_tensor.id(),
            data_type: logical_tensor.handle.data_type,
            engine: engine.clone(),
        };

        let mut data: *mut c_void = std::ptr::null_mut();
        check(unsafe { dnnl_graph_tensor_get_data_handle(handle, &mut data) })?;
        if data.is_null() {
            return Err(DnnlError::NonNullViolated);
        }
        // `bytes` bytes over the same buffer, on the same engine: on a GPU
        // oneDNN takes the device pointer and maps it by copying.
        let desc = new_plain_descriptor([bytes as i64], dnnl_data_type_t::dnnl_u8)?;
        check(unsafe { dnnl_memory_create(&mut tensor.memory, desc.handle, engine.handle, data) })?;

        // oneDNN doesn't initialize the buffer, and `map` reads it.
        let mut host: *mut c_void = std::ptr::null_mut();
        check(unsafe { dnnl_memory_map_data(tensor.memory, &mut host) })?;
        if host.is_null() {
            return Err(DnnlError::NonNullViolated);
        }
        unsafe { std::ptr::write_bytes(host as *mut u8, 0, bytes) };
        check(unsafe { dnnl_memory_unmap_data(tensor.memory, host) })?;
        Ok(tensor)
    }

    /// Maps the tensor's data into host memory as `T`s.
    ///
    /// The returned [`MappedTensor`] derefs to `[T]`. Dropping it, or calling
    /// [`unmap`](MappedTensor::unmap), copies writes back to the device.
    ///
    /// Returns [`DnnlError::InvalidDataType`] when `T` isn't the tensor's
    /// element type.
    pub fn map<T: Element>(&mut self) -> Result<MappedTensor<'_, T>, DnnlError> {
        if T::DATA_TYPE != self.data_type {
            return Err(DnnlError::InvalidDataType);
        }
        let len = self.bytes / std::mem::size_of::<T>();
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check(unsafe { dnnl_memory_map_data(self.memory, &mut ptr) })?;
        let ptr = NonNull::new(ptr).ok_or(DnnlError::NonNullViolated)?;
        let mapped = MappedTensor {
            tensor: self,
            ptr,
            len,
            _element: PhantomData,
        };
        if !ptr.cast::<T>().is_aligned() {
            // Dropping `mapped` unmaps.
            return Err(DnnlError::InvalidLayout);
        }
        Ok(mapped)
    }

    /// The engine the tensor's buffer is on.
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// The logical tensor's data type.
    pub fn data_type(&self) -> dnnl_data_type_t::Type {
        self.data_type
    }

    /// Number of elements of the tensor's data type.
    pub fn len(&self) -> usize {
        match data_type_size(self.data_type) {
            0 => 0,
            size => self.bytes / size,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
}

impl Drop for DeviceTensor {
    fn drop(&mut self) {
        unsafe {
            // No mapping is alive: it borrows the tensor.
            if !self.memory.is_null() {
                dnnl_memory_destroy(self.memory);
            }
            dnnl_graph_tensor_destroy(self.handle);
        }
    }
}

impl Sealed for DeviceTensor {
    fn info(&self) -> TensorInfo<'_> {
        TensorInfo {
            handle: self.handle,
            id: self.id,
            data_type: self.data_type,
            capacity_bytes: self.bytes,
            engine: &self.engine,
            host: false,
        }
    }
}

impl AnyTensor for DeviceTensor {}

/// Host access to a [`DeviceTensor`]'s data, from [`DeviceTensor::map`].
///
/// Derefs to `[T]`. Dropping it unmaps the data, copying it back to the device
/// on a GPU engine; [`unmap`](MappedTensor::unmap) does the same and reports
/// an error.
#[derive(Debug)]
pub struct MappedTensor<'a, T: Element> {
    tensor: &'a mut DeviceTensor,
    ptr: NonNull<c_void>,
    len: usize,
    _element: PhantomData<T>,
}

impl<T: Element> MappedTensor<'_, T> {
    /// Unmaps the data, returning oneDNN's error if copying it back fails.
    pub fn unmap(self) -> Result<(), DnnlError> {
        let this = ManuallyDrop::new(self);
        this.unmap_raw()
    }

    fn unmap_raw(&self) -> Result<(), DnnlError> {
        check(unsafe { dnnl_memory_unmap_data(self.tensor.memory, self.ptr.as_ptr()) })
    }
}

impl<T: Element> Deref for MappedTensor<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        // `ptr` is aligned for `T` (checked in `map`) and holds the tensor's
        // `len` `T`s until it's unmapped in `drop`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr() as *const T, self.len) }
    }
}

impl<T: Element> DerefMut for MappedTensor<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr() as *mut T, self.len) }
    }
}

impl<T: Element> Drop for MappedTensor<'_, T> {
    fn drop(&mut self) {
        let _ = self.unmap_raw();
    }
}
