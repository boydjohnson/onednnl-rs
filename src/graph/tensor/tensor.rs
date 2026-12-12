use {
    crate::{
        engine,
        error::{check, DnnlError},
        graph::tensor::logical::LogicalTensor,
        memory::DNNL_MEMORY_ALLOCATE,
    },
    onednnl_sys::{
        dnnl_data_type_t, dnnl_graph_layout_type_t, dnnl_graph_logical_tensor_get_mem_size,
        dnnl_graph_tensor_create, dnnl_graph_tensor_destroy, dnnl_graph_tensor_get_data_handle,
        dnnl_graph_tensor_t,
    },
    std::{marker::PhantomData, os::raw::c_void},
};

/// A graph tensor: an `f32` logical tensor bound to a buffer of `f32`s.
///
/// The logical tensor must have known dims and a strided or opaque layout;
/// otherwise the constructors return [`DnnlError::InvalidArguments`] (or
/// [`DnnlError::InvalidDataType`] for a type other than `f32`).
///
/// The buffer is one of:
/// - owned by the tensor: [`Tensor::from_vec`] and [`Tensor::zeroed`], giving
///   a `Tensor<'static>`;
/// - a caller's buffer, borrowed mutably for `'a` without copying:
///   [`Tensor::from_mut_slice`];
/// - allocated and freed by oneDNN: [`Tensor::new_library_allocated`], also a
///   `Tensor<'static>`.
///
/// Read or change the data with [`as_slice`](Tensor::as_slice) and
/// [`as_mut_slice`](Tensor::as_mut_slice). The same tensor can be the output
/// of one partition and the input of the next.
///
/// ```
/// use onednnl::{
///     engine::Engine,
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
/// let mut tensor = Tensor::from_vec(&lt, &engine, vec![1.0, 2.0, 3.0]).unwrap();
/// tensor.as_mut_slice()[0] = 10.0;
/// assert_eq!(tensor.as_slice(), &[10.0, 2.0, 3.0]);
/// assert_eq!(tensor.into_vec(), vec![10.0, 2.0, 3.0]);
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
    ptr: *mut f32,
    /// Number of `f32`s the logical tensor takes.
    len: usize,
    /// Id of the logical tensor, checked against the partition's port.
    pub(crate) id: usize,
    /// Size of the buffer at `ptr`, in bytes; at least `len` `f32`s.
    pub(crate) capacity_bytes: usize,
    storage: Storage,
    _data: PhantomData<&'a mut [f32]>,
}

#[derive(Debug)]
enum Storage {
    /// `ptr` points into this vec's heap buffer, which doesn't move with it.
    Owned(Vec<f32>),
    /// `ptr` is a caller's buffer, borrowed for `'a`.
    Borrowed,
    /// oneDNN allocated `ptr` and frees it with the handle.
    Library,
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

/// The number of `f32`s an `f32` `logical_tensor` takes.
fn f32_len(logical_tensor: &LogicalTensor) -> Result<usize, DnnlError> {
    if logical_tensor.handle.data_type != dnnl_data_type_t::dnnl_f32 {
        return Err(DnnlError::InvalidDataType);
    }
    Ok(mem_size(logical_tensor)? / std::mem::size_of::<f32>())
}

/// Size of `len` `f32`s, in bytes.
fn f32_bytes(len: usize) -> usize {
    len * std::mem::size_of::<f32>()
}

fn create_handle(
    logical_tensor: &LogicalTensor,
    engine: &engine::Engine,
    data: *mut c_void,
) -> Result<dnnl_graph_tensor_t, DnnlError> {
    let mut handle = std::ptr::null_mut();
    check(unsafe {
        dnnl_graph_tensor_create(&mut handle, &logical_tensor.handle, engine.handle, data)
    })?;
    Ok(handle)
}

impl Tensor<'static> {
    /// Creates a tensor that owns `data`, without copying it.
    ///
    /// Returns [`DnnlError::InvalidArguments`] when `data` is shorter than
    /// `logical_tensor` needs.
    pub fn from_vec(
        logical_tensor: &LogicalTensor,
        engine: &engine::Engine,
        mut data: Vec<f32>,
    ) -> Result<Self, DnnlError> {
        let len = f32_len(logical_tensor)?;
        if data.len() < len {
            return Err(DnnlError::InvalidArguments);
        }

        let ptr = data.as_mut_ptr();
        let handle = create_handle(logical_tensor, engine, ptr as *mut c_void)?;
        Ok(Self {
            handle,
            ptr,
            len,
            id: logical_tensor.id(),
            capacity_bytes: f32_bytes(data.len()),
            storage: Storage::Owned(data),
            _data: PhantomData,
        })
    }

    /// Creates a tensor that owns a zero-filled buffer of the right size.
    pub fn zeroed(
        logical_tensor: &LogicalTensor,
        engine: &engine::Engine,
    ) -> Result<Self, DnnlError> {
        let len = f32_len(logical_tensor)?;
        Self::from_vec(logical_tensor, engine, vec![0.0; len])
    }

    /// Creates a tensor whose buffer oneDNN allocates and frees.
    ///
    /// oneDNN fails to allocate a zero-size buffer
    /// ([`DnnlError::OutOfMemory`]); use [`zeroed`](Tensor::zeroed) for that.
    pub fn new_library_allocated(
        logical_tensor: &LogicalTensor,
        engine: &engine::Engine,
    ) -> Result<Self, DnnlError> {
        let len = f32_len(logical_tensor)?;
        let handle = create_handle(logical_tensor, engine, DNNL_MEMORY_ALLOCATE)?;
        // From here on, dropping `tensor` destroys the handle.
        let mut tensor = Self {
            handle,
            ptr: std::ptr::null_mut(),
            len,
            id: logical_tensor.id(),
            capacity_bytes: f32_bytes(len),
            storage: Storage::Library,
            _data: PhantomData,
        };

        let mut data: *mut c_void = std::ptr::null_mut();
        check(unsafe { dnnl_graph_tensor_get_data_handle(handle, &mut data) })?;
        if data.is_null() && len > 0 {
            return Err(DnnlError::NonNullViolated);
        }
        tensor.ptr = data as *mut f32;
        Ok(tensor)
    }
}

impl<'a> Tensor<'a> {
    /// Creates a tensor over a caller's buffer, without copying it. The tensor
    /// borrows `data` mutably, since oneDNN may write to it.
    ///
    /// Returns [`DnnlError::InvalidArguments`] when `data` is shorter than
    /// `logical_tensor` needs.
    pub fn from_mut_slice(
        logical_tensor: &LogicalTensor,
        engine: &engine::Engine,
        data: &'a mut [f32],
    ) -> Result<Self, DnnlError> {
        let len = f32_len(logical_tensor)?;
        if data.len() < len {
            return Err(DnnlError::InvalidArguments);
        }

        let ptr = data.as_mut_ptr();
        let handle = create_handle(logical_tensor, engine, ptr as *mut c_void)?;
        Ok(Self {
            handle,
            ptr,
            len,
            id: logical_tensor.id(),
            capacity_bytes: f32_bytes(data.len()),
            storage: Storage::Borrowed,
            _data: PhantomData,
        })
    }

    /// The tensor's data: the first [`len`](Tensor::len) values of its buffer.
    pub fn as_slice(&self) -> &[f32] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// The tensor's data, mutably.
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    /// Returns the data. For a tensor from [`from_vec`](Tensor::from_vec) or
    /// [`zeroed`](Tensor::zeroed) this is the owned vec, uncopied and as long
    /// as it was passed in; otherwise it's a copy of
    /// [`as_slice`](Tensor::as_slice).
    pub fn into_vec(mut self) -> Vec<f32> {
        match std::mem::replace(&mut self.storage, Storage::Borrowed) {
            Storage::Owned(data) => data,
            Storage::Borrowed | Storage::Library => self.as_slice().to_vec(),
        }
    }

    /// Number of `f32`s the logical tensor takes.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for Tensor<'_> {
    fn drop(&mut self) {
        unsafe { dnnl_graph_tensor_destroy(self.handle) };
    }
}
