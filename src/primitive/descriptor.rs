use {
    super::config::PrimitiveConfig,
    crate::{engine::Engine, error::DnnlError},
    onednnl_sys::{dnnl_primitive_desc_destroy, dnnl_primitive_desc_t},
    std::sync::Arc,
};

/// A oneDNN primitive descriptor, together with the config it was created from.
///
/// It keeps its engine alive: oneDNN's descriptor points at the engine
/// without owning it.
pub struct PrimitiveDescriptor<C> {
    pub(crate) handle: dnnl_primitive_desc_t,
    pub config: C,
    engine: Arc<Engine>,
}

impl<C: PrimitiveConfig> PrimitiveDescriptor<C> {
    /// Creates a new `PrimitiveDescriptor`.
    ///
    /// # Example
    ///
    /// ```
    /// use {
    ///     onednnl::{
    ///         engine::Engine,
    ///         memory::{descriptor::MemoryDescriptor, format_tag::FormatTag},
    ///         primitive::{attributes::PrimitiveAttributes, descriptor::PrimitiveDescriptor},
    ///         primitives::binary::{Binary, ForwardBinaryConfig},
    ///     },
    ///     onednnl_sys::dnnl_data_type_t::dnnl_f32,
    /// };
    ///
    /// let engine = Engine::new(Engine::CPU, 0).unwrap();
    ///
    /// let binary_config = ForwardBinaryConfig {
    ///     alg_kind: Binary::ADD,
    ///     src0_desc: MemoryDescriptor::new([15], dnnl_f32, FormatTag::x).unwrap(),
    ///     src1_desc: MemoryDescriptor::new([15], dnnl_f32, FormatTag::x).unwrap(),
    ///     dst_desc: MemoryDescriptor::new([15], dnnl_f32, FormatTag::x).unwrap(),
    ///     attr: PrimitiveAttributes::new().unwrap(),
    /// };
    ///
    /// let primitive_descriptor = PrimitiveDescriptor::new(binary_config, engine);
    ///
    /// assert!(primitive_descriptor.is_ok());
    /// ```
    pub fn new(config: C, engine: Arc<Engine>) -> Result<Self, DnnlError> {
        let handle = config.create_primitive_desc(&engine)?;
        Ok(Self {
            handle,
            config,
            engine,
        })
    }

    /// The engine the descriptor was created on.
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }
}

impl<C> Drop for PrimitiveDescriptor<C> {
    fn drop(&mut self) {
        unsafe { dnnl_primitive_desc_destroy(self.handle) };
    }
}
