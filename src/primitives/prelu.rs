use {
    crate::{
        engine::Engine,
        error::{check, DnnlError},
        memory::descriptor::MemoryDescriptor,
        primitive::{attributes::PrimitiveAttributes, config::PrimitiveConfig, PropKind},
    },
    onednnl_sys::{dnnl_prelu_forward_primitive_desc_create, dnnl_primitive_desc_t},
};

pub struct ForwardPreluConfig {
    pub prop_kind: PropKind,
    pub src_desc: MemoryDescriptor,
    pub weights_desc: MemoryDescriptor,
    pub dst_desc: MemoryDescriptor,
    pub attr: PrimitiveAttributes,
}

impl PrimitiveConfig for ForwardPreluConfig {
    fn create_primitive_desc(&self, engine: &Engine) -> Result<dnnl_primitive_desc_t, DnnlError> {
        let mut handle = std::ptr::null_mut();
        check(unsafe {
            dnnl_prelu_forward_primitive_desc_create(
                &mut handle,
                engine.handle,
                self.prop_kind.into(),
                self.src_desc.handle,
                self.weights_desc.handle,
                self.dst_desc.handle,
                self.attr.handle,
            )
        })?;
        Ok(handle)
    }
}
