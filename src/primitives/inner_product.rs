use {
    crate::{
        engine::Engine,
        error::{check, DnnlError},
        memory::descriptor::MemoryDescriptor,
        primitive::{
            attributes::PrimitiveAttributes, config::PrimitiveConfig,
            descriptor::PrimitiveDescriptor, PropKind,
        },
    },
    onednnl_sys::{
        dnnl_inner_product_backward_data_primitive_desc_create,
        dnnl_inner_product_backward_weights_primitive_desc_create,
        dnnl_inner_product_forward_primitive_desc_create, dnnl_primitive_desc_t,
    },
};

pub struct ForwardInnerProductConfig {
    pub prop_kind: PropKind,
    pub src_desc: MemoryDescriptor,
    pub weights_desc: MemoryDescriptor,
    pub bias_desc: MemoryDescriptor,
    pub dst_desc: MemoryDescriptor,
    pub attr: PrimitiveAttributes,
}

impl PrimitiveConfig for ForwardInnerProductConfig {
    fn create_primitive_desc(&self, engine: &Engine) -> Result<dnnl_primitive_desc_t, DnnlError> {
        let mut handle = std::ptr::null_mut();
        check(unsafe {
            dnnl_inner_product_forward_primitive_desc_create(
                &mut handle,
                engine.handle,
                self.prop_kind.into(),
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

pub struct BackwardWeightsInnerProductConfig<'a> {
    pub src_desc: MemoryDescriptor,
    pub diff_weights_desc: MemoryDescriptor,
    pub diff_bias_desc: MemoryDescriptor,
    pub diff_dst_desc: MemoryDescriptor,
    /// The forward pass's descriptor, normally created with
    /// [`PropKind::ForwardTraining`].
    pub hint_fwd_pd: &'a PrimitiveDescriptor<ForwardInnerProductConfig>,
    pub attr: PrimitiveAttributes,
}

impl PrimitiveConfig for BackwardWeightsInnerProductConfig<'_> {
    fn create_primitive_desc(&self, engine: &Engine) -> Result<dnnl_primitive_desc_t, DnnlError> {
        let mut handle = std::ptr::null_mut();
        check(unsafe {
            dnnl_inner_product_backward_weights_primitive_desc_create(
                &mut handle,
                engine.handle,
                self.src_desc.handle,
                self.diff_weights_desc.handle,
                self.diff_bias_desc.handle,
                self.diff_dst_desc.handle,
                self.hint_fwd_pd.handle,
                self.attr.handle,
            )
        })?;
        Ok(handle)
    }
}

pub struct BackwardDataInnerProductConfig<'a> {
    pub diff_src_desc: MemoryDescriptor,
    pub weights_desc: MemoryDescriptor,
    pub diff_dst_desc: MemoryDescriptor,
    /// The forward pass's descriptor, normally created with
    /// [`PropKind::ForwardTraining`].
    pub hint_fwd_pd: &'a PrimitiveDescriptor<ForwardInnerProductConfig>,
    pub attr: PrimitiveAttributes,
}

impl PrimitiveConfig for BackwardDataInnerProductConfig<'_> {
    fn create_primitive_desc(&self, engine: &Engine) -> Result<dnnl_primitive_desc_t, DnnlError> {
        let mut handle = std::ptr::null_mut();
        check(unsafe {
            dnnl_inner_product_backward_data_primitive_desc_create(
                &mut handle,
                engine.handle,
                self.diff_src_desc.handle,
                self.weights_desc.handle,
                self.diff_dst_desc.handle,
                self.hint_fwd_pd.handle,
                self.attr.handle,
            )
        })?;
        Ok(handle)
    }
}
