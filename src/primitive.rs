use {
    crate::{
        engine::Engine,
        error::{check, DnnlError},
        memory::{capacity_bytes, raw_handle, AnyMemory},
        stream::Stream,
    },
    config::PrimitiveConfig,
    descriptor::PrimitiveDescriptor,
    onednnl_sys::{
        dnnl_data_type_t, dnnl_exec_arg_t, dnnl_memory_desc_get_size, dnnl_memory_desc_query,
        dnnl_primitive_create, dnnl_primitive_desc_query_md, dnnl_primitive_destroy,
        dnnl_primitive_execute, dnnl_primitive_t, dnnl_prop_kind_t, dnnl_query_t,
    },
    std::{ffi::c_void, sync::Arc},
};

pub mod attributes;
pub mod config;
pub mod descriptor;

/// The propagation kind of a forward primitive.
///
/// Backward configs don't take one: each backward config already names its
/// kind (backward data, backward weights, …).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropKind {
    /// Forward pass whose results a backward pass will use; the usual kind for
    /// a backward config's forward hint.
    ForwardTraining,
    /// Forward pass for inference only.
    ForwardInference,
}

impl From<PropKind> for dnnl_prop_kind_t::Type {
    fn from(kind: PropKind) -> Self {
        match kind {
            PropKind::ForwardTraining => dnnl_prop_kind_t::dnnl_forward_training,
            PropKind::ForwardInference => dnnl_prop_kind_t::dnnl_forward_inference,
        }
    }
}

/// An executable oneDNN primitive, created from config `C`.
pub struct Primitive<C> {
    pub handle: dnnl_primitive_t,
    desc: PrimitiveDescriptor<C>,
    pub engine: Arc<Engine>,
}

impl<C: PrimitiveConfig> Primitive<C> {
    /// Creates a new `Primitive`.
    ///
    /// # Example
    ///
    /// ```
    /// use {
    ///     onednnl::{
    ///         engine::Engine,
    ///         memory::{descriptor::MemoryDescriptor, format_tag::x},
    ///         primitive::{attributes::PrimitiveAttributes, Primitive},
    ///         primitives::binary::{Binary, ForwardBinaryConfig},
    ///     },
    ///     onednnl_sys::dnnl_data_type_t::dnnl_f32,
    /// };
    ///
    /// let engine = Engine::new(Engine::CPU, 0).unwrap();
    ///
    /// let binary_config = ForwardBinaryConfig {
    ///     alg_kind: Binary::ADD,
    ///     src0_desc: MemoryDescriptor::new([15], dnnl_f32, x).unwrap(),
    ///     src1_desc: MemoryDescriptor::new([15], dnnl_f32, x).unwrap(),
    ///     dst_desc: MemoryDescriptor::new([15], dnnl_f32, x).unwrap(),
    ///     attr: PrimitiveAttributes::new().unwrap(),
    /// };
    ///
    /// let primitive = Primitive::new(binary_config, engine);
    ///
    /// assert!(primitive.is_ok());
    /// ```
    pub fn new(config: C, engine: Arc<Engine>) -> Result<Self, DnnlError> {
        let desc = PrimitiveDescriptor::new(config, Arc::clone(&engine))?;
        Self::from_descriptor(desc, engine)
    }

    pub fn from_descriptor(
        desc: PrimitiveDescriptor<C>,
        engine: Arc<Engine>,
    ) -> Result<Self, DnnlError> {
        let mut handle = std::ptr::null_mut();
        check(unsafe { dnnl_primitive_create(&mut handle, desc.handle) })?;
        Ok(Self {
            handle,
            desc,
            engine,
        })
    }

    /// The descriptor this primitive was created from, e.g. to use as the
    /// forward hint of a backward config.
    pub fn desc(&self) -> &PrimitiveDescriptor<C> {
        &self.desc
    }

    /// Checks `arg` against the memory the primitive expects for its index:
    /// oneDNN addresses an argument by the primitive's descriptor, not the
    /// memory's, and checks neither size nor type, so a smaller buffer would be
    /// overrun.
    ///
    /// An index the primitive descriptor doesn't describe (size 0) is one the
    /// primitive doesn't read or write, and passes unchecked. That holds while
    /// [`PrimitiveAttributes`](attributes::PrimitiveAttributes) can't add
    /// scales, zero points or post-ops, whose arguments oneDNN may not describe.
    fn check_arg(&self, arg: &ExecArg<'_>) -> Result<(), DnnlError> {
        let expected = unsafe {
            dnnl_primitive_desc_query_md(
                self.desc.handle,
                dnnl_query_t::dnnl_query_exec_arg_md,
                arg.index,
            )
        };
        if expected.is_null() {
            return Ok(());
        }
        let bytes = unsafe { dnnl_memory_desc_get_size(expected) };
        if bytes == 0 {
            return Ok(());
        }

        let mut data_type: dnnl_data_type_t::Type = dnnl_data_type_t::dnnl_data_type_undef;
        check(unsafe {
            dnnl_memory_desc_query(
                expected,
                dnnl_query_t::dnnl_query_data_type,
                &mut data_type as *mut _ as *mut c_void,
            )
        })?;
        if arg.mem.data_type() != data_type {
            return Err(DnnlError::InvalidDataType);
        }
        if capacity_bytes(arg.mem) < bytes {
            return Err(DnnlError::InvalidArguments);
        }
        Ok(())
    }

    /// Runs the primitive on `stream`. The arguments may be memories of
    /// different element types.
    ///
    /// Each memory must have the data type the primitive expects for its
    /// index, and a buffer at least as large; otherwise this returns
    /// [`DnnlError::InvalidDataType`] or [`DnnlError::InvalidArguments`]
    /// without running anything. A memory without a buffer has size 0.
    pub fn execute(&self, stream: &Stream, args: Vec<ExecArg<'_>>) -> Result<(), DnnlError> {
        for arg in &args {
            self.check_arg(arg)?;
        }

        let c_args: Vec<dnnl_exec_arg_t> = args
            .iter()
            .map(|arg| dnnl_exec_arg_t {
                arg: arg.index,
                memory: raw_handle(arg.mem),
            })
            .collect();

        check(unsafe {
            dnnl_primitive_execute(
                self.handle,
                stream.handle,
                c_args.len() as i32,
                c_args.as_ptr(),
            )
        })
    }
}

impl<C> Drop for Primitive<C> {
    fn drop(&mut self) {
        unsafe {
            dnnl_primitive_destroy(self.handle);
        }
    }
}

/// One argument of [`Primitive::execute`]: a memory and its argument index,
/// such as `DNNL_ARG_SRC`. `mem` takes a [`&Memory<T>`](crate::memory::Memory)
/// of any element type, as in `ExecArg { index, mem: &src_memory }`.
pub struct ExecArg<'a> {
    pub index: i32,
    pub mem: &'a dyn AnyMemory,
}
