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
        dnnl_normalization_flags_t, dnnl_primitive_create, dnnl_primitive_desc_query,
        dnnl_primitive_desc_query_md, dnnl_primitive_destroy, dnnl_primitive_execute,
        dnnl_primitive_t, dnnl_prop_kind_t, dnnl_query_t, DNNL_ARG_BIAS, DNNL_ARG_DIFF_DST_0,
        DNNL_ARG_DIFF_DST_2, DNNL_ARG_DST_0, DNNL_ARG_DST_2, DNNL_ARG_MEAN, DNNL_ARG_MULTIPLE_DST,
        DNNL_ARG_MULTIPLE_SRC, DNNL_ARG_SCALE, DNNL_ARG_SHIFT, DNNL_ARG_SRC_0, DNNL_ARG_SRC_3,
        DNNL_ARG_VARIANCE, DNNL_ARG_WEIGHTS_0, DNNL_ARG_WEIGHTS_3, DNNL_ARG_WORKSPACE,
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
    pub(crate) handle: dnnl_primitive_t,
    desc: PrimitiveDescriptor<C>,
    engine: Arc<Engine>,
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
    ///         memory::{descriptor::MemoryDescriptor, format_tag::FormatTag},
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
    ///     src0_desc: MemoryDescriptor::new([15], dnnl_f32, FormatTag::x).unwrap(),
    ///     src1_desc: MemoryDescriptor::new([15], dnnl_f32, FormatTag::x).unwrap(),
    ///     dst_desc: MemoryDescriptor::new([15], dnnl_f32, FormatTag::x).unwrap(),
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

    /// The engine the primitive runs on.
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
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
        if arg.access == Access::Read && !self.reads_only(arg.index) {
            return Err(DnnlError::InvalidArguments);
        }

        let expected = unsafe {
            dnnl_primitive_desc_query_md(
                self.desc.handle,
                dnnl_query_t::dnnl_query_exec_arg_md,
                arg.index as i32,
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

    /// Queries an integer property of the primitive descriptor.
    fn query_s32(&self, what: dnnl_query_t::Type) -> Option<u32> {
        let mut value: u32 = 0;
        let status = unsafe {
            dnnl_primitive_desc_query(
                self.desc.handle,
                what,
                0,
                &mut value as *mut _ as *mut c_void,
            )
        };
        check(status).ok().map(|()| value)
    }

    /// Whether the primitive only reads argument `index`, so it may be passed
    /// as [`ExecArg::input`]. Indexes not known to be read-only count as
    /// written.
    fn reads_only(&self, index: u32) -> bool {
        let backward = self
            .query_s32(dnnl_query_t::dnnl_query_prop_kind)
            .is_some_and(|kind| kind >= dnnl_prop_kind_t::dnnl_backward);
        let read_by_any = matches!(
            index,
            DNNL_ARG_SRC_0..=DNNL_ARG_SRC_3
                | DNNL_ARG_WEIGHTS_0..=DNNL_ARG_WEIGHTS_3
                | DNNL_ARG_BIAS
                | DNNL_ARG_SCALE
                | DNNL_ARG_SHIFT
                | DNNL_ARG_MULTIPLE_SRC..DNNL_ARG_MULTIPLE_DST
        );
        if read_by_any {
            return true;
        }
        match index {
            // A backward pass reads the forward pass's results.
            DNNL_ARG_DST_0..=DNNL_ARG_DST_2
            | DNNL_ARG_WORKSPACE
            | DNNL_ARG_DIFF_DST_0..=DNNL_ARG_DIFF_DST_2 => backward,
            // Normalizations compute (and write) mean and variance unless told
            // to use given ones.
            DNNL_ARG_MEAN | DNNL_ARG_VARIANCE => {
                backward
                    || self
                        .query_s32(dnnl_query_t::dnnl_query_flags)
                        .is_some_and(|flags| {
                            flags & dnnl_normalization_flags_t::dnnl_use_global_stats != 0
                        })
            }
            _ => false,
        }
    }

    /// Runs the primitive on `stream`. The arguments may be memories of
    /// different element types.
    ///
    /// Each memory must have the data type the primitive expects for its
    /// index, and a buffer at least as large; otherwise this returns
    /// [`DnnlError::InvalidDataType`] or [`DnnlError::InvalidArguments`]
    /// without running anything. A memory without a buffer has size 0.
    ///
    /// An argument the primitive writes must be an [`ExecArg::output`] (or
    /// [`ExecArg::in_place`]); passing it as an [`ExecArg::input`] returns
    /// [`DnnlError::InvalidArguments`].
    ///
    /// Waits for the work to finish before returning: oneDNN may only queue
    /// it (on a GPU, or the SYCL CPU runtime), and the memories are free to be
    /// read, changed or dropped once the borrows end.
    pub fn execute(&self, stream: &Stream, args: Vec<ExecArg<'_>>) -> Result<(), DnnlError> {
        for arg in &args {
            self.check_arg(arg)?;
        }

        let c_args: Vec<dnnl_exec_arg_t> = args
            .iter()
            .map(|arg| dnnl_exec_arg_t {
                arg: arg.index as i32,
                memory: raw_handle(arg.mem),
            })
            .collect();

        let status = unsafe {
            dnnl_primitive_execute(
                self.handle,
                stream.handle,
                c_args.len() as i32,
                c_args.as_ptr(),
            )
        };
        // Wait even when the call failed, in case some of the work was queued.
        let waited = stream.wait();
        check(status)?;
        waited
    }
}

impl<C> Drop for Primitive<C> {
    fn drop(&mut self) {
        unsafe {
            dnnl_primitive_destroy(self.handle);
        }
    }
}

/// How a primitive uses an argument's memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Access {
    Read,
    Write,
}

/// One argument of [`Primitive::execute`]: a memory of any element type and
/// its argument index, such as `DNNL_ARG_SRC`.
///
/// A memory the primitive writes is borrowed mutably ([`output`](ExecArg::output)),
/// so nothing else can read it while the primitive runs; one it only reads is
/// borrowed shared ([`input`](ExecArg::input)), so it can be shared, for
/// example weights used by several primitives or threads.
///
/// ```
/// use {
///     onednnl::{
///         engine::Engine,
///         memory::{
///             buffer::AlignedBuffer, descriptor::MemoryDescriptor, format_tag::FormatTag, Memory,
///         },
///         primitive::{attributes::PrimitiveAttributes, ExecArg, Primitive},
///         primitives::binary::{Binary, ForwardBinaryConfig},
///         stream::Stream,
///     },
///     onednnl_sys::{dnnl_data_type_t::dnnl_f32, DNNL_ARG_DST, DNNL_ARG_SRC_0, DNNL_ARG_SRC_1},
/// };
///
/// let engine = Engine::new(Engine::CPU, 0).unwrap();
/// let desc = || MemoryDescriptor::new([3], dnnl_f32, FormatTag::x).unwrap();
/// let memory = |values: &[f32]| {
///     Memory::new_with_user_buffer(engine.clone(), desc(), AlignedBuffer::new(values).unwrap())
///         .unwrap()
/// };
/// let add = Primitive::new(
///     ForwardBinaryConfig {
///         alg_kind: Binary::ADD,
///         src0_desc: desc(),
///         src1_desc: desc(),
///         dst_desc: desc(),
///         attr: PrimitiveAttributes::new().unwrap(),
///     },
///     engine.clone(),
/// )
/// .unwrap();
/// let stream = Stream::new(engine.clone()).unwrap();
/// let a = memory(&[1.0, 2.0, 3.0]);
/// let b = memory(&[4.0, 5.0, 6.0]);
/// let mut sum = memory(&[0.0; 3]);
///
/// add.execute(
///     &stream,
///     vec![
///         ExecArg::input(DNNL_ARG_SRC_0, &a),
///         ExecArg::input(DNNL_ARG_SRC_1, &b),
///         ExecArg::output(DNNL_ARG_DST, &mut sum),
///     ],
/// )
/// .unwrap();
/// assert_eq!(sum.as_slice().unwrap(), &[5.0, 7.0, 9.0]);
/// ```
///
/// A view of an output can't be held across the call that writes it:
///
/// ```compile_fail,E0502
/// use {
///     onednnl::{
///         engine::Engine,
///         memory::{buffer::AlignedBuffer, descriptor::MemoryDescriptor, format_tag::FormatTag, Memory},
///         primitive::{attributes::PrimitiveAttributes, ExecArg, Primitive},
///         primitives::binary::{Binary, ForwardBinaryConfig},
///         stream::Stream,
///     },
///     onednnl_sys::{dnnl_data_type_t::dnnl_f32, DNNL_ARG_DST, DNNL_ARG_SRC_0, DNNL_ARG_SRC_1},
/// };
///
/// let engine = Engine::new(Engine::CPU, 0).unwrap();
/// let desc = || MemoryDescriptor::new([3], dnnl_f32, FormatTag::x).unwrap();
/// let memory = |values: &[f32]| {
///     Memory::new_with_user_buffer(engine.clone(), desc(), AlignedBuffer::new(values).unwrap())
///         .unwrap()
/// };
/// let add = Primitive::new(
///     ForwardBinaryConfig {
///         alg_kind: Binary::ADD,
///         src0_desc: desc(),
///         src1_desc: desc(),
///         dst_desc: desc(),
///         attr: PrimitiveAttributes::new().unwrap(),
///     },
///     engine.clone(),
/// )
/// .unwrap();
/// let stream = Stream::new(engine.clone()).unwrap();
/// let a = memory(&[1.0, 2.0, 3.0]);
/// let b = memory(&[4.0, 5.0, 6.0]);
/// let mut sum = memory(&[0.0; 3]);
///
/// let view = sum.as_slice().unwrap();
/// add.execute(
///     &stream,
///     vec![
///         ExecArg::input(DNNL_ARG_SRC_0, &a),
///         ExecArg::input(DNNL_ARG_SRC_1, &b),
///         ExecArg::output(DNNL_ARG_DST, &mut sum),
///     ],
/// )
/// .unwrap();
/// println!("{view:?}");
/// ```
pub struct ExecArg<'a> {
    index: u32,
    mem: &'a dyn AnyMemory,
    access: Access,
}

impl<'a> ExecArg<'a> {
    /// A memory the primitive only reads, such as `DNNL_ARG_SRC` or
    /// `DNNL_ARG_WEIGHTS`.
    pub fn input(index: u32, mem: &'a dyn AnyMemory) -> Self {
        Self {
            index,
            mem,
            access: Access::Read,
        }
    }

    /// A memory the primitive writes, such as `DNNL_ARG_DST`.
    pub fn output(index: u32, mem: &'a mut dyn AnyMemory) -> Self {
        Self {
            index,
            mem: &*mem,
            access: Access::Write,
        }
    }

    /// One memory passed for several indexes, for a primitive that runs in
    /// place, such as an eltwise with the same memory for `DNNL_ARG_SRC` and
    /// `DNNL_ARG_DST`.
    pub fn in_place<const N: usize>(indexes: [u32; N], mem: &'a mut dyn AnyMemory) -> [Self; N] {
        let mem = &*mem;
        indexes.map(|index| Self {
            index,
            mem,
            access: Access::Write,
        })
    }

    /// The argument index.
    pub fn index(&self) -> u32 {
        self.index
    }
}
