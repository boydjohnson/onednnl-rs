use {
    onednnl::{
        element::Element,
        engine::Engine,
        error::DnnlError,
        memory::{
            buffer::AlignedBuffer, descriptor::MemoryDescriptor, format_tag::x, AnyMemory, Memory,
        },
        primitive::{attributes::PrimitiveAttributes, ExecArg, Primitive},
        primitives::binary::{Binary, ForwardBinaryConfig},
        stream::Stream,
    },
    onednnl_sys::{
        dnnl_data_type_t::{self, dnnl_f32, dnnl_f64, dnnl_s32, dnnl_s8, dnnl_u8},
        DNNL_ARG_DST, DNNL_ARG_SRC_0, DNNL_ARG_SRC_1,
    },
    std::{fmt::Debug, sync::Arc},
};

fn desc(data_type: dnnl_data_type_t::Type, len: i64) -> MemoryDescriptor {
    MemoryDescriptor::new([len], data_type, x).unwrap()
}

/// Round-trips `values` through a user-buffer memory, and checks a library
/// buffer of the same descriptor has one element per value.
fn round_trip<T: Element + PartialEq + Debug>(
    engine: &Arc<Engine>,
    data_type: dnnl_data_type_t::Type,
    values: [T; 4],
) {
    let buffer = AlignedBuffer::new(&values).unwrap();
    let memory = Memory::new_with_user_buffer(engine.clone(), desc(data_type, 4), buffer).unwrap();
    assert_eq!(memory.data_type(), data_type);
    assert_eq!(memory.to_vec().unwrap(), values);

    let library = Memory::<T>::new_with_library_buffer(engine.clone(), desc(data_type, 4)).unwrap();
    assert_eq!(library.to_vec().unwrap().len(), 4, "{data_type}");
}

#[test]
fn test_memory_element_types() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    round_trip(&engine, dnnl_f32, [1.5f32, -2.0, 3.0, 4.0]);
    round_trip(&engine, dnnl_f64, [1.5f64, -2.0, 3.0, 4.0]);
    round_trip(&engine, dnnl_s32, [1i32, -2, 3, i32::MAX]);
    round_trip(&engine, dnnl_s8, [1i8, -2, 3, i8::MIN]);
    round_trip(&engine, dnnl_u8, [1u8, 2, 3, u8::MAX]);
}

#[cfg(feature = "half")]
#[test]
fn test_memory_half_element_types() {
    use half::{bf16, f16};
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    round_trip(
        &engine,
        dnnl_data_type_t::dnnl_bf16,
        [1.5, -2.0, 3.0, 4.0].map(bf16::from_f32),
    );
    round_trip(
        &engine,
        dnnl_data_type_t::dnnl_f16,
        [1.5, -2.0, 3.0, 4.0].map(f16::from_f32),
    );
}

#[test]
fn test_memory_rejects_wrong_element_type() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();

    // i32 has the size of f32, so only the type check can catch this.
    let buffer = AlignedBuffer::new(&[1i32, 2, 3, 4]).unwrap();
    assert_eq!(
        Memory::new_with_user_buffer(engine.clone(), desc(dnnl_f32, 4), buffer).err(),
        Some(DnnlError::InvalidDataType)
    );
    assert_eq!(
        Memory::<i32>::new_with_library_buffer(engine.clone(), desc(dnnl_f32, 4)).err(),
        Some(DnnlError::InvalidDataType)
    );
    assert_eq!(
        Memory::<i32>::new_without_buffer(engine.clone(), desc(dnnl_f32, 4)).err(),
        Some(DnnlError::InvalidDataType)
    );
}

#[test]
fn test_memory_rejects_short_user_buffer() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();

    let short = AlignedBuffer::new(&[1.0f32; 5]).unwrap();
    assert_eq!(
        Memory::new_with_user_buffer(engine.clone(), desc(dnnl_f32, 6), short).err(),
        Some(DnnlError::InvalidArguments)
    );

    // A longer buffer is fine; `to_vec` returns all of it.
    let long = AlignedBuffer::new(&[1.0f32; 7]).unwrap();
    let memory = Memory::new_with_user_buffer(engine.clone(), desc(dnnl_f32, 6), long).unwrap();
    assert_eq!(memory.to_vec().unwrap().len(), 7);
}

#[test]
fn test_memory_without_buffer_has_no_data() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let memory = Memory::<f32>::new_without_buffer(engine.clone(), desc(dnnl_f32, 4)).unwrap();
    assert_eq!(memory.to_vec(), Err(DnnlError::InvalidArguments));
}

#[test]
fn test_execute_mixes_element_types() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let config = ForwardBinaryConfig {
        alg_kind: Binary::ADD,
        src0_desc: desc(dnnl_u8, 3),
        src1_desc: desc(dnnl_f32, 3),
        dst_desc: desc(dnnl_s32, 3),
        attr: PrimitiveAttributes::new().unwrap(),
    };
    let primitive = Primitive::new(config, engine.clone()).unwrap();

    let src0 = Memory::new_with_user_buffer(
        engine.clone(),
        desc(dnnl_u8, 3),
        AlignedBuffer::new(&[1u8, 2, 3]).unwrap(),
    )
    .unwrap();
    let src1 = Memory::new_with_user_buffer(
        engine.clone(),
        desc(dnnl_f32, 3),
        AlignedBuffer::new(&[10.0f32, 20.0, 30.0]).unwrap(),
    )
    .unwrap();
    let dst = Memory::<i32>::new_with_library_buffer(engine.clone(), desc(dnnl_s32, 3)).unwrap();

    let stream = Stream::new(engine.clone()).unwrap();
    primitive
        .execute(
            &stream,
            vec![
                ExecArg {
                    index: DNNL_ARG_SRC_0 as i32,
                    mem: &src0,
                },
                ExecArg {
                    index: DNNL_ARG_SRC_1 as i32,
                    mem: &src1,
                },
                ExecArg {
                    index: DNNL_ARG_DST as i32,
                    mem: &dst,
                },
            ],
        )
        .unwrap();
    stream.wait().unwrap();

    assert_eq!(dst.to_vec().unwrap(), vec![11, 22, 33]);
}

/// An f32 binary add of two 8-element sources, with its sources.
fn add_8(engine: &Arc<Engine>) -> (Primitive<ForwardBinaryConfig>, Memory<f32>, Memory<f32>) {
    let config = ForwardBinaryConfig {
        alg_kind: Binary::ADD,
        src0_desc: desc(dnnl_f32, 8),
        src1_desc: desc(dnnl_f32, 8),
        dst_desc: desc(dnnl_f32, 8),
        attr: PrimitiveAttributes::new().unwrap(),
    };
    let primitive = Primitive::new(config, engine.clone()).unwrap();
    let src = |value: f32| {
        Memory::new_with_user_buffer(
            engine.clone(),
            desc(dnnl_f32, 8),
            AlignedBuffer::new(&[value; 8]).unwrap(),
        )
        .unwrap()
    };
    (primitive, src(1.0), src(2.0))
}

fn args<'a>(
    src0: &'a dyn AnyMemory,
    src1: &'a dyn AnyMemory,
    dst: &'a dyn AnyMemory,
) -> Vec<ExecArg<'a>> {
    vec![
        ExecArg {
            index: DNNL_ARG_SRC_0 as i32,
            mem: src0,
        },
        ExecArg {
            index: DNNL_ARG_SRC_1 as i32,
            mem: src1,
        },
        ExecArg {
            index: DNNL_ARG_DST as i32,
            mem: dst,
        },
    ]
}

#[test]
fn test_execute_rejects_small_memory() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let (add, src0, src1) = add_8(&engine);
    let stream = Stream::new(engine.clone()).unwrap();

    // oneDNN addresses dst by the primitive's descriptor: without the check it
    // writes all 8 sums into this 1-float buffer.
    let small = Memory::new_with_user_buffer(
        engine.clone(),
        desc(dnnl_f32, 1),
        AlignedBuffer::new(&[-1.0f32]).unwrap(),
    )
    .unwrap();
    assert_eq!(
        add.execute(&stream, args(&src0, &src1, &small)),
        Err(DnnlError::InvalidArguments)
    );
    assert_eq!(small.to_vec().unwrap(), vec![-1.0]);

    // A small source is rejected too.
    assert_eq!(
        add.execute(&stream, args(&small, &src1, &src0)),
        Err(DnnlError::InvalidArguments)
    );

    // A small descriptor over a big enough buffer is fine.
    let roomy = Memory::new_with_user_buffer(
        engine.clone(),
        desc(dnnl_f32, 1),
        AlignedBuffer::new(&[-1.0f32; 8]).unwrap(),
    )
    .unwrap();
    add.execute(&stream, args(&src0, &src1, &roomy)).unwrap();
    stream.wait().unwrap();
    assert_eq!(roomy.to_vec().unwrap(), vec![3.0; 8]);
}

#[test]
fn test_execute_rejects_memory_without_buffer() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let (add, src0, src1) = add_8(&engine);
    let stream = Stream::new(engine.clone()).unwrap();

    let no_buffer = Memory::<f32>::new_without_buffer(engine.clone(), desc(dnnl_f32, 8)).unwrap();
    assert_eq!(
        add.execute(&stream, args(&src0, &src1, &no_buffer)),
        Err(DnnlError::InvalidArguments)
    );
}

#[test]
fn test_execute_rejects_wrong_data_type() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let (add, src0, src1) = add_8(&engine);
    let stream = Stream::new(engine.clone()).unwrap();

    // The size of the f32 dst, the wrong type.
    let ints = Memory::new_with_user_buffer(
        engine.clone(),
        desc(dnnl_s32, 8),
        AlignedBuffer::new(&[0i32; 8]).unwrap(),
    )
    .unwrap();
    assert_eq!(
        add.execute(&stream, args(&src0, &src1, &ints)),
        Err(DnnlError::InvalidDataType)
    );
    assert_eq!(ints.to_vec().unwrap(), vec![0; 8]);
}
