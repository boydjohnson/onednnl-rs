//! `Memory::map`: host access to a memory's data on any engine. The GPU tests
//! skip when there's no GPU engine.

use {
    onednnl::{
        engine::Engine,
        error::DnnlError,
        memory::{buffer::AlignedBuffer, descriptor::new_plain_descriptor, Memory},
        primitive::{attributes::PrimitiveAttributes, ExecArg, Primitive},
        primitives::binary::{Binary, ForwardBinaryConfig},
        stream::Stream,
    },
    onednnl_sys::{dnnl_data_type_t::dnnl_f32, DNNL_ARG_DST, DNNL_ARG_SRC_0, DNNL_ARG_SRC_1},
    std::sync::Arc,
};

fn library_memory(engine: &Arc<Engine>, len: i64) -> Memory<f32> {
    Memory::new_with_library_buffer(
        engine.clone(),
        new_plain_descriptor([len], dnnl_f32).unwrap(),
    )
    .unwrap()
}

fn gpu() -> Option<Arc<Engine>> {
    if Engine::get_count(Engine::GPU) == 0 {
        eprintln!("skipping: no GPU engine");
        return None;
    }
    Some(Engine::new(Engine::GPU, 0).unwrap())
}

#[test]
fn test_map_writes_reach_the_user_buffer() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let mut memory = Memory::new_with_user_buffer(
        engine,
        new_plain_descriptor([4], dnnl_f32).unwrap(),
        AlignedBuffer::new(&[0.0f32; 4]).unwrap(),
    )
    .unwrap();

    memory.map().unwrap().copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(memory.as_slice().unwrap(), [1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn test_map_library_buffer_round_trip() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let mut memory = library_memory(&engine, 1000);

    let mut mapped = memory.map().unwrap();
    assert_eq!(mapped.len(), 1000);
    for (i, v) in mapped.iter_mut().enumerate() {
        *v = i as f32;
    }
    assert_eq!(mapped.unmap(), Ok(()));

    let expected: Vec<f32> = (0..1000).map(|i| i as f32).collect();
    assert_eq!(*memory.map().unwrap(), expected[..]);
    assert_eq!(memory.to_vec().unwrap(), expected);
}

#[test]
fn test_map_without_buffer_is_rejected() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let mut memory =
        Memory::<f32>::new_without_buffer(engine, new_plain_descriptor([4], dnnl_f32).unwrap())
            .unwrap();
    assert_eq!(memory.map().err(), Some(DnnlError::InvalidArguments));
}

#[test]
fn test_map_empty_memory() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let mut memory = library_memory(&engine, 0);
    let mapped = memory.map().unwrap();
    assert!(mapped.is_empty());
    assert_eq!(mapped.unmap(), Ok(()));
}

#[test]
fn test_user_buffer_on_gpu_is_unsupported() {
    let Some(engine) = gpu() else { return };
    let memory = Memory::new_with_user_buffer(
        engine,
        new_plain_descriptor([4], dnnl_f32).unwrap(),
        AlignedBuffer::new(&[0.0f32; 4]).unwrap(),
    );
    assert_eq!(memory.err(), Some(DnnlError::Unsupported));
}

#[test]
fn test_gpu_memory_is_not_a_host_slice() {
    let Some(engine) = gpu() else { return };
    let memory = library_memory(&engine, 4);
    assert_eq!(memory.as_slice().err(), Some(DnnlError::Unsupported));
}

#[test]
fn test_gpu_add_through_map() {
    let Some(engine) = gpu() else { return };
    const LEN: i64 = 1 << 20;
    let desc = || new_plain_descriptor([LEN], dnnl_f32).unwrap();

    let mut src0 = library_memory(&engine, LEN);
    let mut src1 = library_memory(&engine, LEN);
    let mut dst = library_memory(&engine, LEN);
    for (i, v) in src0.map().unwrap().iter_mut().enumerate() {
        *v = i as f32;
    }
    for (i, v) in src1.map().unwrap().iter_mut().enumerate() {
        *v = (2 * i) as f32;
    }

    let add = Primitive::new(
        ForwardBinaryConfig {
            alg_kind: Binary::ADD,
            src0_desc: desc(),
            src1_desc: desc(),
            dst_desc: desc(),
            attr: PrimitiveAttributes::new().unwrap(),
        },
        engine.clone(),
    )
    .unwrap();
    let stream = Stream::new(engine).unwrap();
    add.execute(
        &stream,
        vec![
            ExecArg::input(DNNL_ARG_SRC_0, &src0),
            ExecArg::input(DNNL_ARG_SRC_1, &src1),
            ExecArg::output(DNNL_ARG_DST, &mut dst),
        ],
    )
    .unwrap();

    let result = dst.map().unwrap();
    assert_eq!(result.len(), LEN as usize);
    let wrong = result
        .iter()
        .enumerate()
        .filter(|&(i, &v)| v != (3 * i) as f32)
        .count();
    assert_eq!(wrong, 0, "{wrong} wrong of {LEN}");
}
