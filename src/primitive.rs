use {
    crate::{
        engine::Engine,
        error::{check, DnnlError},
        memory::Memory,
        stream::Stream,
    },
    config::PrimitiveConfig,
    descriptor::PrimitiveDescriptor,
    onednnl_sys::{
        dnnl_exec_arg_t, dnnl_primitive_create, dnnl_primitive_destroy, dnnl_primitive_execute,
        dnnl_primitive_t, dnnl_prop_kind_t,
    },
    std::sync::Arc,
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

    pub fn execute<T>(&self, stream: &Stream, args: Vec<ExecArg<'_, T>>) -> Result<(), DnnlError> {
        let c_args: Vec<dnnl_exec_arg_t> = args
            .iter()
            .map(|arg| dnnl_exec_arg_t {
                arg: arg.index,
                memory: arg.mem.handle,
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

pub struct ExecArg<'a, T> {
    pub index: i32,
    pub mem: &'a Memory<T>,
}
