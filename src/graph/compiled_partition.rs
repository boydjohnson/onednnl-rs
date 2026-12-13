use {
    crate::{
        engine::Engine,
        error::DnnlError,
        graph::{
            partition::OneDNNGraphPartition,
            tensor::{
                logical::LogicalTensor,
                sealed::TensorInfo,
                tensor::{check_cpu, mem_size},
                AnyTensor,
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
///
/// Also checks each buffer can be used on `engine`, which runs the partition:
/// host memory only on a CPU engine, and memory oneDNN allocated only on the
/// engine it was allocated on.
fn check_tensors(
    ports: &[Port],
    tensors: &[TensorInfo<'_>],
    engine: &Engine,
    on_cpu: bool,
) -> Result<(), DnnlError> {
    if tensors.len() != ports.len() {
        return Err(DnnlError::InvalidArguments);
    }
    for tensor in tensors {
        if tensor.host && !on_cpu {
            return Err(DnnlError::Unsupported);
        }
        if !tensor.host && tensor.engine.handle != engine.handle {
            return Err(DnnlError::InvalidArguments);
        }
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
    /// Tensors are [`Tensor`](crate::graph::tensor::tensor::Tensor)s or
    /// [`DeviceTensor`](crate::graph::tensor::device::DeviceTensor)s. To mix
    /// the two in one call, pass `&[&dyn AnyTensor]`.
    ///
    /// Returns [`DnnlError::Unsupported`] for a `Tensor` when `stream` isn't on
    /// a CPU engine: it holds host memory, which a GPU kernel can't use. Use
    /// `DeviceTensor`s on a GPU. Returns [`DnnlError::InvalidArguments`] for a
    /// `DeviceTensor` allocated on another engine, and when `stream` is on an
    /// engine other than the one the partition was compiled for: oneDNN throws
    /// a C++ exception there, which would abort the process.
    ///
    /// Waits for the work to finish before returning: oneDNN may only queue
    /// it (with the SYCL CPU runtime), and the tensors are free to be read,
    /// changed or dropped once the borrows end.
    pub fn execute<I, O>(
        &self,
        stream: &Stream,
        inputs: &[&I],
        outputs: &[&mut O],
    ) -> Result<(), DnnlError>
    where
        I: AnyTensor + ?Sized,
        O: AnyTensor + ?Sized,
    {
        if stream.get_engine().handle != self.engine.handle {
            return Err(DnnlError::InvalidArguments);
        }
        let on_cpu = check_cpu(&self.engine).is_ok();
        let inputs: Vec<_> = inputs.iter().map(|t| t.info()).collect();
        let outputs: Vec<_> = outputs.iter().map(|t| t.info()).collect();
        check_tensors(&self.inputs, &inputs, &self.engine, on_cpu)?;
        check_tensors(&self.outputs, &outputs, &self.engine, on_cpu)?;

        // oneDNN reads the handle arrays during the call; the tensors stay
        // borrowed until it returns.
        let mut input_handles: Vec<_> = inputs.iter().map(|t| t.handle as *const _).collect();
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
