use {
    crate::{
        engine::Engine,
        error::DnnlError,
        graph::{
            partition::OneDNNGraphPartition,
            tensor::{
                logical::LogicalTensor,
                tensor::{check_cpu, mem_size, Tensor},
            },
        },
        stream::Stream,
    },
    onednnl_sys::{
        dnnl_data_type_t, dnnl_graph_compiled_partition_create,
        dnnl_graph_compiled_partition_destroy, dnnl_graph_compiled_partition_execute,
        dnnl_graph_compiled_partition_query_logical_tensor, dnnl_graph_compiled_partition_t,
        dnnl_status_t,
    },
    std::sync::Arc,
};

pub struct CompiledPartition {
    pub(crate) handle: dnnl_graph_compiled_partition_t,
    pub(crate) partition: OneDNNGraphPartition,
    /// The engine it's compiled for. oneDNN's compiled partition points at it
    /// without owning it.
    engine: Arc<Engine>,
    /// The compiled input ports, in the order `execute` takes them.
    inputs: Vec<Port>,
    /// The compiled output ports, in the order `execute` takes them.
    outputs: Vec<Port>,
}

/// A compiled port: its logical tensor id, data type and size in bytes.
struct Port {
    id: usize,
    data_type: dnnl_data_type_t::Type,
    bytes: usize,
}

/// Checks that `tensors` match `ports` one to one: same id, same data type, and
/// a buffer at least as large as the port. oneDNN matches tensors to ports by
/// position and checks neither type nor size, so without this a small buffer
/// would be overrun and a mistyped one silently misread.
fn check_tensors<'t>(
    ports: &[Port],
    tensors: impl ExactSizeIterator<Item = &'t Tensor<'t>>,
) -> Result<(), DnnlError> {
    if tensors.len() != ports.len() {
        return Err(DnnlError::InvalidArguments);
    }
    for (port, tensor) in ports.iter().zip(tensors) {
        if tensor.id != port.id {
            return Err(DnnlError::InvalidArguments);
        }
        if tensor.data_type != port.data_type {
            return Err(DnnlError::InvalidDataType);
        }
        if tensor.capacity_bytes < port.bytes {
            return Err(DnnlError::InvalidArguments);
        }
    }
    Ok(())
}

impl CompiledPartition {
    /// An uncompiled partition for `engine`; [`OneDNNGraphPartition::compile`]
    /// compiles it.
    pub(crate) fn create(
        partition: OneDNNGraphPartition,
        engine: Arc<Engine>,
    ) -> Result<Self, DnnlError> {
        let mut handle = std::ptr::null_mut();
        let status = unsafe { dnnl_graph_compiled_partition_create(&mut handle, partition.handle) };
        if status != dnnl_status_t::dnnl_success {
            return Err(status.into());
        }
        Ok(CompiledPartition {
            handle,
            partition,
            engine,
            inputs: Vec::new(),
            outputs: Vec::new(),
        })
    }

    /// Records the compiled id and size of each port, once compiled.
    pub(crate) fn record_ports(
        &mut self,
        inputs: &[LogicalTensor],
        outputs: &[LogicalTensor],
    ) -> Result<(), DnnlError> {
        let port = |lt: &LogicalTensor| -> Result<Port, DnnlError> {
            let compiled = self.query_logical_tensor(lt.id())?;
            Ok(Port {
                id: lt.id(),
                data_type: compiled.handle.data_type,
                bytes: mem_size(&compiled)?,
            })
        };
        let inputs = inputs.iter().map(port).collect::<Result<_, _>>()?;
        let outputs = outputs.iter().map(port).collect::<Result<_, _>>()?;
        self.inputs = inputs;
        self.outputs = outputs;
        Ok(())
    }

    /// Runs the partition on `stream`.
    ///
    /// `inputs` and `outputs` must match the partition's input and output ports
    /// in order, with the same logical tensor ids and data types, and buffers at
    /// least as large as the compiled ports need. Otherwise this returns
    /// [`DnnlError::InvalidDataType`] for a data type mismatch, or
    /// [`DnnlError::InvalidArguments`], without running anything.
    ///
    /// Inputs and outputs are references, so the same tensor can be the output
    /// of one partition and the input of the next; a tensor can't be both an
    /// input and an output of one call.
    ///
    /// Returns [`DnnlError::Unsupported`] when `stream` isn't on a CPU engine:
    /// [`Tensor`]s hold host memory, which a GPU kernel can't use. Returns
    /// [`DnnlError::InvalidArguments`] when `stream` is on an engine other than
    /// the one the partition was compiled for: oneDNN throws a C++ exception
    /// there, which would abort the process.
    ///
    /// Waits for the work to finish before returning: oneDNN may only queue
    /// it (with the SYCL CPU runtime), and the tensors are free to be read,
    /// changed or dropped once the borrows end.
    pub fn execute(
        &self,
        stream: &Stream,
        inputs: &[&Tensor<'_>],
        outputs: &[&mut Tensor<'_>],
    ) -> Result<(), DnnlError> {
        let stream_engine = stream.get_engine();
        check_cpu(&stream_engine)?;
        if stream_engine.handle != self.engine.handle {
            return Err(DnnlError::InvalidArguments);
        }
        check_tensors(&self.inputs, inputs.iter().copied())?;
        check_tensors(&self.outputs, outputs.iter().map(|t| &**t))?;

        // Collect the input tensor handles into a vector. This ensures the collection
        // of pointers has a stable memory location that lives long enough for the C call.
        let mut input_handles: Vec<_> = inputs.iter().map(|t| t.handle as *const _).collect();

        // Do the same for the output tensor handles.
        let mut output_handles: Vec<_> = outputs.iter().map(|t| t.handle as *const _).collect();

        // The C API expects the number of inputs/outputs as an integer type.
        let num_inputs = input_handles.len();
        let num_outputs = output_handles.len();

        let status = unsafe {
            // Now, we pass pointers to our vectors' data, which are guaranteed to be
            // valid for the duration of this call.
            dnnl_graph_compiled_partition_execute(
                self.handle,
                stream.handle,
                num_inputs,
                input_handles.as_mut_ptr(),
                num_outputs,
                output_handles.as_mut_ptr(), // The C API uses these handles to find the output buffers
            )
        };

        // Wait even when the call failed, in case some of the work was queued.
        let waited = stream.wait();
        if status != dnnl_status_t::dnnl_success {
            return Err(status.into());
        }
        waited
    }

    /// The engine the partition is compiled for.
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    pub fn query_logical_tensor(&self, index: usize) -> Result<LogicalTensor, DnnlError> {
        let mut logical_tensor = std::mem::MaybeUninit::uninit();
        let status = unsafe {
            dnnl_graph_compiled_partition_query_logical_tensor(
                self.handle,
                index,
                logical_tensor.as_mut_ptr(),
            )
        };

        if status != dnnl_status_t::dnnl_success {
            return Err(status.into());
        }

        let lt = unsafe {
            LogicalTensor {
                handle: logical_tensor.assume_init(),
            }
        };
        Ok(lt)
    }
}

impl Drop for CompiledPartition {
    fn drop(&mut self) {
        unsafe {
            dnnl_graph_compiled_partition_destroy(self.handle);
        }
    }
}
