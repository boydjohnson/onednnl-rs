use {
    crate::{
        engine::Engine,
        error::{check, DnnlError},
        memory::descriptor::MemoryDescriptor,
        primitive::{attributes::PrimitiveAttributes, config::PrimitiveConfig, PropKind},
    },
    onednnl_sys::{dnnl_batch_normalization_forward_primitive_desc_create, dnnl_primitive_desc_t},
    std::ffi::c_uint,
};

pub struct ForwardBatchNormConfig {
    pub prop_kind: PropKind,
    pub src_desc: MemoryDescriptor,
    pub dst_desc: MemoryDescriptor,
    pub epsilon: f32,
    pub flags: c_uint,
    pub attr: PrimitiveAttributes,
}

impl PrimitiveConfig for ForwardBatchNormConfig {
    fn create_primitive_desc(&self, engine: &Engine) -> Result<dnnl_primitive_desc_t, DnnlError> {
        let mut handle = std::ptr::null_mut();
        check(unsafe {
            dnnl_batch_normalization_forward_primitive_desc_create(
                &mut handle,
                engine.handle,
                self.prop_kind.into(),
                self.src_desc.handle,
                self.dst_desc.handle,
                self.epsilon,
                self.flags,
                self.attr.handle,
            )
        })?;
        Ok(handle)
    }
}
