use {
    crate::{
        engine,
        error::{check, DnnlError},
        graph::tensor::logical::LogicalTensor,
        memory::DNNL_MEMORY_ALLOCATE,
    },
    onednnl_sys::{
        dnnl_graph_logical_tensor_get_mem_size, dnnl_graph_tensor_create,
        dnnl_graph_tensor_destroy, dnnl_graph_tensor_get_data_handle, dnnl_graph_tensor_t,
    },
    std::{marker::PhantomData, os::raw::c_void},
};

/// A graph tensor: a logical tensor bound to a buffer of `f32`s.
///
/// A tensor over a caller's buffer borrows it mutably for `'a`, since oneDNN
/// may write to it (it does for a partition's outputs). A library-allocated
/// tensor is `Tensor<'static>`.
///
/// A tensor can't outlive its buffer:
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
///     Tensor::new(&lt, &engine, &mut data).unwrap()
/// };
/// drop(tensor);
/// ```
///
/// and it isn't `Clone`, since each copy would destroy the same handle:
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
/// let tensor = Tensor::new_library_allocated(&lt, &engine).unwrap();
/// let copy = tensor.clone();
/// ```
#[derive(Debug)]
pub struct Tensor<'a> {
    pub(crate) handle: dnnl_graph_tensor_t,
    /// Number of `f32`s in the buffer.
    len: usize,
    _data: PhantomData<&'a mut [f32]>,
}

/// The number of `f32`s `logical_tensor` takes in memory.
fn f32_len(logical_tensor: &LogicalTensor) -> Result<usize, DnnlError> {
    let mut bytes = 0;
    check(unsafe { dnnl_graph_logical_tensor_get_mem_size(&logical_tensor.handle, &mut bytes) })?;
    Ok(bytes / std::mem::size_of::<f32>())
}

impl<'a> Tensor<'a> {
    /// Creates a tensor over `data`.
    ///
    /// Returns [`DnnlError::InvalidArguments`] when `data` is shorter than
    /// `logical_tensor` needs.
    pub fn new(
        logical_tensor: &LogicalTensor,
        engine: &engine::Engine,
        data: &'a mut [f32],
    ) -> Result<Self, DnnlError> {
        let len = f32_len(logical_tensor)?;
        if data.len() < len {
            return Err(DnnlError::InvalidArguments);
        }

        let mut handle = std::ptr::null_mut();
        check(unsafe {
            dnnl_graph_tensor_create(
                &mut handle,
                &logical_tensor.handle,
                engine.handle,
                data.as_mut_ptr() as *mut c_void,
            )
        })?;
        Ok(Self {
            handle,
            len,
            _data: PhantomData,
        })
    }

    /// Copies the first `size` values out of the tensor's buffer.
    ///
    /// Returns [`DnnlError::InvalidArguments`] when `size` is larger than the
    /// buffer.
    pub fn get_data_handle(&self, size: usize) -> Result<Vec<f32>, DnnlError> {
        if size > self.len {
            return Err(DnnlError::InvalidArguments);
        }

        let mut data_handle: *mut c_void = std::ptr::null_mut();
        check(unsafe { dnnl_graph_tensor_get_data_handle(self.handle, &mut data_handle) })?;
        if data_handle.is_null() {
            return Err(DnnlError::NonNullViolated);
        }

        Ok(unsafe { std::slice::from_raw_parts(data_handle as *const f32, size) }.to_vec())
    }

    /// Copies the whole buffer.
    pub fn to_vec(&self) -> Result<Vec<f32>, DnnlError> {
        self.get_data_handle(self.len)
    }

    /// Number of `f32`s in the buffer.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Tensor<'static> {
    /// Creates a tensor whose buffer oneDNN allocates and owns.
    pub fn new_library_allocated(
        logical_tensor: &LogicalTensor,
        engine: &engine::Engine,
    ) -> Result<Self, DnnlError> {
        let len = f32_len(logical_tensor)?;

        let mut handle = std::ptr::null_mut();
        check(unsafe {
            dnnl_graph_tensor_create(
                &mut handle,
                &logical_tensor.handle,
                engine.handle,
                DNNL_MEMORY_ALLOCATE,
            )
        })?;
        Ok(Self {
            handle,
            len,
            _data: PhantomData,
        })
    }
}

impl Drop for Tensor<'_> {
    fn drop(&mut self) {
        unsafe { dnnl_graph_tensor_destroy(self.handle) };
    }
}
