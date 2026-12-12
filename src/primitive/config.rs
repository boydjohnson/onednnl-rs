use {
    crate::{engine::Engine, error::DnnlError},
    onednnl_sys::dnnl_primitive_desc_t,
};

/// The parameters of one oneDNN primitive, such as
/// [`ForwardBinaryConfig`](crate::primitives::binary::ForwardBinaryConfig).
///
/// The config type alone picks the primitive: pass it to
/// [`Primitive::new`](super::Primitive::new) or
/// [`PrimitiveDescriptor::new`](super::descriptor::PrimitiveDescriptor::new).
pub trait PrimitiveConfig {
    /// Calls the oneDNN `*_primitive_desc_create` function for this config.
    ///
    /// The caller owns the returned handle;
    /// [`PrimitiveDescriptor`](super::descriptor::PrimitiveDescriptor) destroys
    /// it on drop.
    fn create_primitive_desc(&self, engine: &Engine) -> Result<dnnl_primitive_desc_t, DnnlError>;
}
