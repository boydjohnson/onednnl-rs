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
        dnnl_augru_backward_primitive_desc_create, dnnl_augru_forward_primitive_desc_create,
        dnnl_primitive_desc_t, dnnl_prop_kind_t, dnnl_rnn_direction_t,
    },
    std::ffi::c_uint,
};

pub struct ForwardAuGruConfig {
    pub prop_kind: PropKind,
    pub direction: dnnl_rnn_direction_t::Type,
    pub src_layer_desc: MemoryDescriptor,
    pub src_iter_desc: MemoryDescriptor,
    pub attention_desc: MemoryDescriptor,
    pub weights_layer_desc: MemoryDescriptor,
    pub weights_iter_desc: MemoryDescriptor,
    pub bias_desc: MemoryDescriptor,
    pub dst_layer_desc: MemoryDescriptor,
    pub dst_iter_desc: MemoryDescriptor,
    pub flags: c_uint,
    pub attr: PrimitiveAttributes,
}

impl PrimitiveConfig for ForwardAuGruConfig {
    fn create_primitive_desc(&self, engine: &Engine) -> Result<dnnl_primitive_desc_t, DnnlError> {
        let mut handle = std::ptr::null_mut();
        check(unsafe {
            dnnl_augru_forward_primitive_desc_create(
                &mut handle,
                engine.handle,
                self.prop_kind.into(),
                self.direction,
                self.src_layer_desc.handle,
                self.src_iter_desc.handle,
                self.attention_desc.handle,
                self.weights_layer_desc.handle,
                self.weights_iter_desc.handle,
                self.bias_desc.handle,
                self.dst_layer_desc.handle,
                self.dst_iter_desc.handle,
                self.flags,
                self.attr.handle,
            )
        })?;
        Ok(handle)
    }
}

pub struct BackwardAuGruConfig<'a> {
    pub direction: dnnl_rnn_direction_t::Type,
    pub src_layer_desc: MemoryDescriptor,
    pub src_iter_desc: MemoryDescriptor,
    pub attention_desc: MemoryDescriptor,
    pub weights_layer_desc: MemoryDescriptor,
    pub weights_iter_desc: MemoryDescriptor,
    pub bias_desc: MemoryDescriptor,
    pub dst_layer_desc: MemoryDescriptor,
    pub dst_iter_desc: MemoryDescriptor,
    pub diff_src_layer_desc: MemoryDescriptor,
    pub diff_src_iter_desc: MemoryDescriptor,
    pub diff_attention_desc: MemoryDescriptor,
    pub diff_weights_layer_desc: MemoryDescriptor,
    pub diff_weights_iter_desc: MemoryDescriptor,
    pub diff_bias_desc: MemoryDescriptor,
    pub diff_dst_layer_desc: MemoryDescriptor,
    pub diff_dst_iter_desc: MemoryDescriptor,
    pub flags: c_uint,
    /// The forward pass's descriptor, normally created with
    /// [`PropKind::ForwardTraining`].
    pub hint_fwd_pd: &'a PrimitiveDescriptor<ForwardAuGruConfig>,
    pub attr: PrimitiveAttributes,
}

impl PrimitiveConfig for BackwardAuGruConfig<'_> {
    fn create_primitive_desc(&self, engine: &Engine) -> Result<dnnl_primitive_desc_t, DnnlError> {
        let mut handle = std::ptr::null_mut();
        check(unsafe {
            dnnl_augru_backward_primitive_desc_create(
                &mut handle,
                engine.handle,
                // The only prop kind oneDNN accepts for RNN backward.
                dnnl_prop_kind_t::dnnl_backward,
                self.direction,
                self.src_layer_desc.handle,
                self.src_iter_desc.handle,
                self.attention_desc.handle,
                self.weights_layer_desc.handle,
                self.weights_iter_desc.handle,
                self.bias_desc.handle,
                self.dst_layer_desc.handle,
                self.dst_iter_desc.handle,
                self.diff_src_layer_desc.handle,
                self.diff_src_iter_desc.handle,
                self.diff_attention_desc.handle,
                self.diff_weights_layer_desc.handle,
                self.diff_weights_iter_desc.handle,
                self.diff_bias_desc.handle,
                self.diff_dst_layer_desc.handle,
                self.diff_dst_iter_desc.handle,
                self.flags,
                self.hint_fwd_pd.handle,
                self.attr.handle,
            )
        })?;
        Ok(handle)
    }
}
