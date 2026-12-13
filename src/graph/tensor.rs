pub mod device;
pub mod logical;
// `tensor::tensor` is public API; renaming it would break users.
#[allow(clippy::module_inception)]
pub mod tensor;

pub(crate) mod sealed {
    use {
        crate::engine::Engine,
        onednnl_sys::{dnnl_data_type_t, dnnl_graph_tensor_t},
        std::sync::Arc,
    };

    /// What `execute` needs to check and pass a tensor.
    pub struct TensorInfo<'a> {
        pub handle: dnnl_graph_tensor_t,
        pub id: usize,
        pub data_type: dnnl_data_type_t::Type,
        /// Bytes oneDNN may read or write through the tensor's buffer.
        pub capacity_bytes: usize,
        pub engine: &'a Arc<Engine>,
        /// The buffer is host memory, which only a CPU stream can use.
        pub host: bool,
    }

    pub trait Sealed {
        fn info(&self) -> TensorInfo<'_>;
    }
}

/// A graph tensor of either kind, [`Tensor`](tensor::Tensor) (host memory) or
/// [`DeviceTensor`](device::DeviceTensor) (memory oneDNN allocates on the
/// engine), for passing both to one
/// [`execute`](crate::graph::compiled_partition::CompiledPartition::execute)
/// call.
pub trait AnyTensor: sealed::Sealed {}
