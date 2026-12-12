use {
    crate::{
        engine::Engine,
        error::{check, DnnlError},
        memory::descriptor::MemoryDescriptor,
        primitive::{attributes::PrimitiveAttributes, config::PrimitiveConfig},
    },
    onednnl_sys::{dnnl_matmul_primitive_desc_create, dnnl_primitive_desc_t},
};

pub struct ForwardMatMulConfig {
    pub src_desc: MemoryDescriptor,
    pub weights_desc: MemoryDescriptor,
    pub bias_desc: MemoryDescriptor,
    pub dst_desc: MemoryDescriptor,
    pub attr: PrimitiveAttributes,
}

impl PrimitiveConfig for ForwardMatMulConfig {
    fn create_primitive_desc(&self, engine: &Engine) -> Result<dnnl_primitive_desc_t, DnnlError> {
        let mut handle = std::ptr::null_mut();
        check(unsafe {
            dnnl_matmul_primitive_desc_create(
                &mut handle,
                engine.handle,
                self.src_desc.handle,
                self.weights_desc.handle,
                self.bias_desc.handle,
                self.dst_desc.handle,
                self.attr.handle,
            )
        })?;
        Ok(handle)
    }
}
