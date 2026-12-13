use {
    crate::{
        element::{with_element_type, Element},
        engine,
        error::{check, DnnlError},
        graph::tensor::{
            logical::LogicalTensor,
            sealed::{Sealed, TensorInfo},
            AnyTensor,
        },
        memory::{data_type_size, DNNL_MEMORY_ALLOCATE},
    },
    onednnl_sys::{
        dnnl_data_type_t, dnnl_engine_get_kind, dnnl_engine_kind_t, dnnl_graph_layout_type_t,
        dnnl_graph_logical_tensor_get_mem_size, dnnl_graph_tensor_create,
        dnnl_graph_tensor_destroy, dnnl_graph_tensor_get_data_handle, dnnl_graph_tensor_t,
    },
    std::{any::Any, fmt, marker::PhantomData, mem::size_of, os::raw::c_void, sync::Arc},
};

/// A graph tensor: a logical tensor bound to a buffer.
///
/// The buffer is one of:
/// - owned by the tensor: [`Tensor::from_vec`] and [`Tensor::zeroed`], giving
///   a `Tensor<'static>`;
/// - a caller's buffer, borrowed mutably for `'a` without copying:
///   [`Tensor::from_mut_slice`];
/// - allocated and freed by oneDNN: [`Tensor::new_library_allocated`], also a
///   `Tensor<'static>`.
///
/// A tensor isn't generic over its element type, so one
/// [`execute`](crate::graph::compiled_partition::CompiledPartition::execute)
/// call can mix data types (say `u8` activations and `f32` scales). The typed
/// constructors and views take an [`Element`] type and check it against the
/// logical tensor's data type, returning [`DnnlError::InvalidDataType`] on a
/// mismatch.
///
/// The logical tensor must have known dims and a strided or opaque layout;
/// otherwise the constructors return [`DnnlError::InvalidArguments`].
///
/// Tensors live on the CPU: every constructor returns
/// [`DnnlError::Unsupported`] for an engine other than the CPU. On a GPU
/// engine oneDNN takes a host pointer without complaint but its kernels can't
/// use it, and a buffer it allocates is device memory the views can't read.
/// Use a [`DeviceTensor`](crate::graph::tensor::device::DeviceTensor) there.
///
/// ```
/// use onednnl::{
///     engine::Engine,
///     error::DnnlError,
///     graph::tensor::{logical::LogicalTensor, tensor::Tensor},
///     onednnl_sys::{
///         dnnl_data_type_t::dnnl_f32, dnnl_graph_layout_type_t::dnnl_graph_layout_type_strided,
///         dnnl_graph_tensor_property_t::dnnl_graph_tensor_property_variable,
///     },
/// };
///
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
/// let mut tensor = Tensor::from_vec(&lt, &engine, vec![1.0f32, 2.0, 3.0]).unwrap();
/// tensor.as_mut_slice::<f32>().unwrap()[0] = 10.0;
/// assert_eq!(tensor.as_slice::<f32>().unwrap(), &[10.0, 2.0, 3.0]);
/// assert_eq!(
///     tensor.as_slice::<i32>().err(),
///     Some(DnnlError::InvalidDataType)
/// );
/// assert_eq!(tensor.into_vec::<f32>().unwrap(), vec![10.0, 2.0, 3.0]);
/// ```
///
/// A borrowing tensor can't outlive its buffer:
///
/// ```compile_fail,E0597
/// use onednnl::{
///     engine::Engine,
///     graph::tensor::{logical::LogicalTensor, tensor::Tensor},
///     onednnl_sys::{
///         dnnl_data_type_t::dnnl_f32,
///         dnnl_graph_layout_type_t::dnnl_graph_layout_type_strided,
///         dnnl_graph_tensor_property_t::dnnl_graph_tensor_property_variable,
///     },
/// };
///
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
/// let tensor = {
///     let mut data = vec![0.0f32; 3];
///     Tensor::from_mut_slice(&lt, &engine, &mut data).unwrap()
/// };
/// drop(tensor);
/// ```
///
/// and no tensor is `Clone`, since each copy would destroy the same handle:
///
/// ```compile_fail,E0599
/// use onednnl::{
///     engine::Engine,
///     graph::tensor::{logical::LogicalTensor, tensor::Tensor},
///     onednnl_sys::{
///         dnnl_data_type_t::dnnl_f32,
///         dnnl_graph_layout_type_t::dnnl_graph_layout_type_strided,
///         dnnl_graph_tensor_property_t::dnnl_graph_tensor_property_variable,
///     },
/// };
///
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
/// let tensor = Tensor::zeroed(&lt, &engine).unwrap();
/// let copy = tensor.clone();
/// ```
#[derive(Debug)]
pub struct Tensor<'a> {
    pub(crate) handle: dnnl_graph_tensor_t,
    /// Start of the buffer oneDNN reads and writes.
    ptr: *mut u8,
    /// Bytes the logical tensor takes.
    bytes: usize,
    /// Id of the logical tensor, checked against the partition's port.
    pub(crate) id: usize,
    /// Data type of the logical tensor, checked against views and ports.
    pub(crate) data_type: dnnl_data_type_t::Type,
    /// Size of the buffer at `ptr`, in bytes; at least `bytes`.
    pub(crate) capacity_bytes: usize,
    storage: Storage,
    /// oneDNN's tensor points at the engine without owning it, and frees a
    /// library-allocated buffer through it.
    engine: Arc<engine::Engine>,
    _data: PhantomData<&'a mut [u8]>,
}

enum Storage {
    /// A `Vec<T>` for the [`Element`] type `T` of the tensor's data type;
    /// `ptr` points into its heap buffer, which doesn't move with it.
    Owned(Box<dyn Any>),
    /// `ptr` is a caller's buffer, borrowed for `'a`.
    Borrowed,
    /// oneDNN allocated `ptr` and frees it with the handle.
    Library,
}

impl fmt::Debug for Storage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Storage::Owned(_) => "Owned",
            Storage::Borrowed => "Borrowed",
            Storage::Library => "Library",
        })
    }
}

/// The bytes `logical_tensor` takes in memory.
///
/// oneDNN reports 0 for unknown dims and garbage for an `any` or `undef`
/// layout, so those are rejected first.
pub(crate) fn mem_size(logical_tensor: &LogicalTensor) -> Result<usize, DnnlError> {
    let lt = &logical_tensor.handle;
    let dims = usize::try_from(lt.ndims)
        .ok()
        .and_then(|ndims| lt.dims.get(..ndims))
        .ok_or(DnnlError::InvalidArguments)?;
    if dims.iter().any(|&dim| dim < 0) {
        return Err(DnnlError::InvalidArguments);
    }
    if lt.layout_type != dnnl_graph_layout_type_t::dnnl_graph_layout_type_strided
        && lt.layout_type != dnnl_graph_layout_type_t::dnnl_graph_layout_type_opaque
    {
        return Err(DnnlError::InvalidArguments);
    }

    let mut bytes = 0;
    check(unsafe { dnnl_graph_logical_tensor_get_mem_size(lt, &mut bytes) })?;
    Ok(bytes)
}

fn check_element<T: Element>(logical_tensor: &LogicalTensor) -> Result<(), DnnlError> {
    if logical_tensor.handle.data_type == T::DATA_TYPE {
        Ok(())
    } else {
        Err(DnnlError::InvalidDataType)
    }
}

/// Returns [`DnnlError::Unsupported`] unless `engine` is a CPU engine, the
/// only kind whose buffers are host memory a tensor can hand out as slices.
pub(crate) fn check_cpu(engine: &engine::Engine) -> Result<(), DnnlError> {
    let mut kind = dnnl_engine_kind_t::dnnl_any_engine;
    check(unsafe { dnnl_engine_get_kind(engine.handle, &mut kind) })?;
    if kind == engine::Engine::CPU {
        Ok(())
    } else {
        Err(DnnlError::Unsupported)
    }
}

fn create_handle(
    logical_tensor: &LogicalTensor,
    engine: &engine::Engine,
    data: *mut c_void,
) -> Result<dnnl_graph_tensor_t, DnnlError> {
    check_cpu(engine)?;
    let mut handle = std::ptr::null_mut();
    check(unsafe {
        dnnl_graph_tensor_create(&mut handle, &logical_tensor.handle, engine.handle, data)
    })?;
    Ok(handle)
}

impl Tensor<'static> {
    /// Creates a tensor that owns `data`, without copying it.
    ///
    /// Returns [`DnnlError::InvalidDataType`] when `T` isn't the logical
    /// tensor's data type, [`DnnlError::InvalidArguments`] when `data` is
    /// shorter than the logical tensor needs, and [`DnnlError::Unsupported`]
    /// on an engine other than the CPU.
    pub fn from_vec<T: Element>(
        logical_tensor: &LogicalTensor,
        engine: &Arc<engine::Engine>,
        mut data: Vec<T>,
    ) -> Result<Self, DnnlError> {
        check_element::<T>(logical_tensor)?;
        let bytes = mem_size(logical_tensor)?;
        let capacity_bytes = std::mem::size_of_val(data.as_slice());
        if capacity_bytes < bytes {
            return Err(DnnlError::InvalidArguments);
        }

        let ptr = data.as_mut_ptr() as *mut u8;
        let handle = create_handle(logical_tensor, engine, ptr as *mut c_void)?;
        Ok(Self {
            handle,
            ptr,
            bytes,
            id: logical_tensor.id(),
            data_type: T::DATA_TYPE,
            capacity_bytes,
            storage: Storage::Owned(Box::new(data)),
            engine: engine.clone(),
            _data: PhantomData,
        })
    }

    /// Creates a tensor that owns a zero-filled buffer of the right size and
    /// element type.
    ///
    /// Returns [`DnnlError::InvalidDataType`] when no [`Element`] type matches
    /// the logical tensor's data type, and [`DnnlError::Unsupported`] on an
    /// engine other than the CPU.
    pub fn zeroed(
        logical_tensor: &LogicalTensor,
        engine: &Arc<engine::Engine>,
    ) -> Result<Self, DnnlError> {
        check_cpu(engine)?;
        let bytes = mem_size(logical_tensor)?;
        with_element_type!(
            logical_tensor.handle.data_type,
            T => {
                let len = bytes.div_ceil(size_of::<T>());
                Self::from_vec(logical_tensor, engine, vec![T::default(); len])
            },
            _ => Err(DnnlError::InvalidDataType)
        )
    }

    /// Creates a tensor whose buffer oneDNN allocates and frees, zeroed. Works
    /// for any data type; views need a matching [`Element`] type.
    ///
    /// oneDNN fails to allocate a zero-size buffer
    /// ([`DnnlError::OutOfMemory`]); use [`zeroed`](Tensor::zeroed) for that.
    /// Returns [`DnnlError::Unsupported`] on an engine other than the CPU,
    /// where the buffer would be device memory.
    pub fn new_library_allocated(
        logical_tensor: &LogicalTensor,
        engine: &Arc<engine::Engine>,
    ) -> Result<Self, DnnlError> {
        let bytes = mem_size(logical_tensor)?;
        let handle = create_handle(logical_tensor, engine, DNNL_MEMORY_ALLOCATE)?;
        // From here on, dropping `tensor` destroys the handle.
        let mut tensor = Self {
            handle,
            ptr: std::ptr::null_mut(),
            bytes,
            id: logical_tensor.id(),
            data_type: logical_tensor.handle.data_type,
            capacity_bytes: bytes,
            storage: Storage::Library,
            engine: engine.clone(),
            _data: PhantomData,
        };

        let mut data: *mut c_void = std::ptr::null_mut();
        check(unsafe { dnnl_graph_tensor_get_data_handle(handle, &mut data) })?;
        if data.is_null() && bytes > 0 {
            return Err(DnnlError::NonNullViolated);
        }
        tensor.ptr = data as *mut u8;
        // oneDNN doesn't initialize the buffer, and the views read it.
        unsafe { std::ptr::write_bytes(tensor.ptr, 0, bytes) };
        Ok(tensor)
    }
}

impl<'a> Tensor<'a> {
    /// Creates a tensor over a caller's buffer, without copying it. The tensor
    /// borrows `data` mutably, since oneDNN may write to it.
    ///
    /// Returns [`DnnlError::InvalidDataType`] when `T` isn't the logical
    /// tensor's data type, [`DnnlError::InvalidArguments`] when `data` is
    /// shorter than the logical tensor needs, and [`DnnlError::Unsupported`]
    /// on an engine other than the CPU.
    pub fn from_mut_slice<T: Element>(
        logical_tensor: &LogicalTensor,
        engine: &Arc<engine::Engine>,
        data: &'a mut [T],
    ) -> Result<Self, DnnlError> {
        check_element::<T>(logical_tensor)?;
        let bytes = mem_size(logical_tensor)?;
        let capacity_bytes = std::mem::size_of_val(data);
        if capacity_bytes < bytes {
            return Err(DnnlError::InvalidArguments);
        }

        let ptr = data.as_mut_ptr() as *mut u8;
        let handle = create_handle(logical_tensor, engine, ptr as *mut c_void)?;
        Ok(Self {
            handle,
            ptr,
            bytes,
            id: logical_tensor.id(),
            data_type: T::DATA_TYPE,
            capacity_bytes,
            storage: Storage::Borrowed,
            engine: engine.clone(),
            _data: PhantomData,
        })
    }

    /// The number of `T`s in the tensor, if `T` is its element type.
    fn view_len<T: Element>(&self) -> Result<usize, DnnlError> {
        if self.data_type == T::DATA_TYPE {
            Ok(self.bytes / size_of::<T>())
        } else {
            Err(DnnlError::InvalidDataType)
        }
    }

    /// The tensor's data, as `T`s.
    ///
    /// Returns [`DnnlError::InvalidDataType`] when `T` isn't the tensor's
    /// element type.
    pub fn as_slice<T: Element>(&self) -> Result<&[T], DnnlError> {
        let len = self.view_len::<T>()?;
        if len == 0 {
            return Ok(&[]);
        }
        // `ptr` holds `len` `T`s and is aligned for `T`: it came from a
        // `Vec<T>`, a `&mut [T]`, or oneDNN's allocator.
        Ok(unsafe { std::slice::from_raw_parts(self.ptr as *const T, len) })
    }

    /// The tensor's data, as mutable `T`s.
    ///
    /// Returns [`DnnlError::InvalidDataType`] when `T` isn't the tensor's
    /// element type.
    pub fn as_mut_slice<T: Element>(&mut self) -> Result<&mut [T], DnnlError> {
        let len = self.view_len::<T>()?;
        if len == 0 {
            return Ok(&mut []);
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, len) })
    }

    /// Returns the data as a `Vec<T>`. For a tensor from
    /// [`from_vec`](Tensor::from_vec) or [`zeroed`](Tensor::zeroed) this is the
    /// owned vec, uncopied and as long as it was passed in; otherwise it's a
    /// copy of [`as_slice`](Tensor::as_slice).
    ///
    /// Gives the tensor back when `T` isn't its element type.
    pub fn into_vec<T: Element>(mut self) -> Result<Vec<T>, Self> {
        if self.view_len::<T>().is_err() {
            return Err(self);
        }
        if let Storage::Owned(data) = std::mem::replace(&mut self.storage, Storage::Borrowed) {
            match data.downcast::<Vec<T>>() {
                Ok(data) => return Ok(*data),
                // An owned buffer is always the `Vec` of the tensor's element
                // type; if it somehow isn't, fall back to copying.
                Err(data) => self.storage = Storage::Owned(data),
            }
        }
        Ok(self.as_slice::<T>().map(<[T]>::to_vec).unwrap_or_default())
    }

    /// The engine the tensor was created on.
    pub fn engine(&self) -> &Arc<engine::Engine> {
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

impl Sealed for Tensor<'_> {
    fn info(&self) -> TensorInfo<'_> {
        TensorInfo {
            handle: self.handle,
            id: self.id,
            data_type: self.data_type,
            capacity_bytes: self.capacity_bytes,
            engine: &self.engine,
            host: true,
        }
    }
}

impl AnyTensor for Tensor<'_> {}

impl Drop for Tensor<'_> {
    fn drop(&mut self) {
        unsafe { dnnl_graph_tensor_destroy(self.handle) };
    }
}
