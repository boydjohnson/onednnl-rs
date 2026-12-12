//! What `Primitive::execute` and `CompiledPartition::execute` guarantee to
//! safe code: the work is finished when they return, and memories a primitive
//! writes are borrowed mutably.

use {
    onednnl::{
        engine::Engine,
        error::DnnlError,
        graph::{
            graph::OneDNNGraph,
            ops_builders::AddOpBuilder,
            tensor::{logical::LogicalTensor, tensor::Tensor},
        },
        memory::{
            buffer::AlignedBuffer,
            descriptor::{new_plain_descriptor, DataType, MemoryDescriptor},
            format_tag::FormatTag,
            Memory,
        },
        primitive::{attributes::PrimitiveAttributes, ExecArg, Primitive, PropKind},
        primitives::{
            batch_norm::ForwardBatchNormConfig,
            binary::{Binary, ForwardBinaryConfig},
            eltwise::{ForwardEltwiseConfig, Unary},
        },
        stream::Stream,
    },
    onednnl_sys::{
        dnnl_data_type_t::dnnl_f32, dnnl_graph_layout_type_t::dnnl_graph_layout_type_strided,
        dnnl_graph_partition_policy_t::dnnl_graph_partition_policy_fusion,
        dnnl_graph_tensor_property_t::dnnl_graph_tensor_property_variable,
        dnnl_normalization_flags_t::dnnl_use_global_stats, DNNL_ARG_DST, DNNL_ARG_MEAN,
        DNNL_ARG_SRC, DNNL_ARG_SRC_0, DNNL_ARG_SRC_1, DNNL_ARG_VARIANCE,
    },
    std::sync::Arc,
};

/// Long enough that oneDNN is still writing for a while after queuing it.
const LEN: usize = 1 << 22;

fn desc(len: usize) -> MemoryDescriptor {
    MemoryDescriptor::new([len as i64], dnnl_f32, FormatTag::x).unwrap()
}

fn memory(engine: &Arc<Engine>, values: &[f32]) -> Memory<f32> {
    Memory::new_with_user_buffer(
        engine.clone(),
        desc(values.len()),
        AlignedBuffer::new(values).unwrap(),
    )
    .unwrap()
}

fn add(engine: &Arc<Engine>, len: usize) -> Primitive<ForwardBinaryConfig> {
    let config = ForwardBinaryConfig {
        alg_kind: Binary::ADD,
        src0_desc: desc(len),
        src1_desc: desc(len),
        dst_desc: desc(len),
        attr: PrimitiveAttributes::new().unwrap(),
    };
    Primitive::new(config, engine.clone()).unwrap()
}

#[test]
fn test_execute_returns_when_done() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let add = add(&engine, LEN);
    let src0 = memory(&engine, &vec![1.0; LEN]);
    let src1 = memory(&engine, &vec![2.0; LEN]);
    let stream = Stream::new(engine.clone()).unwrap();

    // With the SYCL CPU runtime oneDNN only queues the work; reading before
    // it finished used to see a partly written buffer.
    let mut dst = memory(&engine, &vec![0.0; LEN]);
    add.execute(
        &stream,
        vec![
            ExecArg::input(DNNL_ARG_SRC_0, &src0),
            ExecArg::input(DNNL_ARG_SRC_1, &src1),
            ExecArg::output(DNNL_ARG_DST, &mut dst),
        ],
    )
    .unwrap();
    assert!(dst.as_slice().unwrap().iter().all(|&v| v == 3.0));
}

#[test]
fn test_graph_execute_returns_when_done() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let lt = |id| {
        LogicalTensor::new_with_dims(
            id,
            dnnl_f32,
            &[LEN as i64],
            dnnl_graph_layout_type_strided,
            dnnl_graph_tensor_property_variable,
        )
        .unwrap()
    };
    let mut graph = OneDNNGraph::new(Engine::CPU).unwrap();
    let op = AddOpBuilder::new(0)
        .with_input(lt(0))
        .with_input(lt(1))
        .with_output(lt(2))
        .build("add")
        .unwrap();
    graph.add_op(op).unwrap();
    graph.finalize().unwrap();
    graph.filter(dnnl_graph_partition_policy_fusion).unwrap();
    let compiled = graph
        .get_partitions()
        .unwrap()
        .pop()
        .unwrap()
        .compile(&engine)
        .unwrap();

    let a = Tensor::from_vec(&lt(0), &engine, vec![1.0f32; LEN]).unwrap();
    let b = Tensor::from_vec(&lt(1), &engine, vec![2.0f32; LEN]).unwrap();
    let mut out = Tensor::zeroed(&lt(2), &engine).unwrap();
    let stream = Stream::new(engine.clone()).unwrap();
    compiled.execute(&stream, &[&a, &b], &[&mut out]).unwrap();
    assert!(out.as_slice::<f32>().unwrap().iter().all(|&v| v == 3.0));
}

#[test]
fn test_execute_rejects_written_memory_as_input() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let add = add(&engine, 4);
    let src0 = memory(&engine, &[1.0; 4]);
    let src1 = memory(&engine, &[2.0; 4]);
    let dst = memory(&engine, &[0.0; 4]);
    let stream = Stream::new(engine.clone()).unwrap();

    // A shared borrow of a memory the primitive writes.
    assert_eq!(
        add.execute(
            &stream,
            vec![
                ExecArg::input(DNNL_ARG_SRC_0, &src0),
                ExecArg::input(DNNL_ARG_SRC_1, &src1),
                ExecArg::input(DNNL_ARG_DST, &dst),
            ],
        ),
        Err(DnnlError::InvalidArguments)
    );
    assert_eq!(dst.as_slice().unwrap(), &[0.0; 4]);
}

#[test]
fn test_execute_in_place() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let dims = [6];
    let config = ForwardEltwiseConfig {
        prop_kind: PropKind::ForwardInference,
        alg_kind: Unary::RELU,
        src_desc: new_plain_descriptor(dims, DataType::F32).unwrap(),
        dst_desc: new_plain_descriptor(dims, DataType::F32).unwrap(),
        alpha: 0.0,
        beta: 0.0,
        attr: PrimitiveAttributes::new().unwrap(),
    };
    let relu = Primitive::new(config, engine.clone()).unwrap();
    let mut data = memory(&engine, &[-1.0, 2.0, -3.0, 4.0, 0.0, 5.0]);
    let stream = Stream::new(engine.clone()).unwrap();

    relu.execute(
        &stream,
        ExecArg::in_place([DNNL_ARG_SRC, DNNL_ARG_DST], &mut data).into(),
    )
    .unwrap();
    assert_eq!(data.as_slice().unwrap(), &[0.0, 2.0, 0.0, 4.0, 0.0, 5.0]);
}

#[test]
fn test_execute_shares_inputs_across_threads() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let src0 = memory(&engine, &[1.0; 4]);
    let src1 = memory(&engine, &[2.0; 4]);

    // Inputs are shared borrows, so threads can read the same memories.
    let sums: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..4)
            .map(|_| {
                let (engine, src0, src1) = (engine.clone(), &src0, &src1);
                scope.spawn(move || {
                    let add = add(&engine, 4);
                    let stream = Stream::new(engine.clone()).unwrap();
                    let mut dst = memory(&engine, &[0.0; 4]);
                    add.execute(
                        &stream,
                        vec![
                            ExecArg::input(DNNL_ARG_SRC_0, src0),
                            ExecArg::input(DNNL_ARG_SRC_1, src1),
                            ExecArg::output(DNNL_ARG_DST, &mut dst),
                        ],
                    )
                    .unwrap();
                    dst.to_vec().unwrap()
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    assert_eq!(sums, vec![vec![3.0; 4]; 4]);
}

/// Batch norm over 2 channels of 2 values each: channel 0 is [1, 3], channel
/// 1 is [2, 6].
fn batch_norm(
    engine: &Arc<Engine>,
    prop_kind: PropKind,
    flags: u32,
) -> Primitive<ForwardBatchNormConfig> {
    let config = ForwardBatchNormConfig {
        prop_kind,
        src_desc: new_plain_descriptor([2, 2], DataType::F32).unwrap(),
        dst_desc: new_plain_descriptor([2, 2], DataType::F32).unwrap(),
        epsilon: 0.0,
        flags,
        attr: PrimitiveAttributes::new().unwrap(),
    };
    Primitive::new(config, engine.clone()).unwrap()
}

fn matrix(engine: &Arc<Engine>, values: [f32; 4]) -> Memory<f32> {
    Memory::new_with_user_buffer(
        engine.clone(),
        new_plain_descriptor([2, 2], DataType::F32).unwrap(),
        AlignedBuffer::new(&values).unwrap(),
    )
    .unwrap()
}

#[test]
fn test_batch_norm_mean_and_variance_direction() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let stream = Stream::new(engine.clone()).unwrap();
    let src = matrix(&engine, [1.0, 2.0, 3.0, 6.0]);

    // Training computes mean and variance, so they're outputs.
    let training = batch_norm(&engine, PropKind::ForwardTraining, 0);
    let mut dst = matrix(&engine, [0.0; 4]);
    let mut mean = memory(&engine, &[0.0; 2]);
    let mut variance = memory(&engine, &[0.0; 2]);
    assert_eq!(
        training.execute(
            &stream,
            vec![
                ExecArg::input(DNNL_ARG_SRC, &src),
                ExecArg::output(DNNL_ARG_DST, &mut dst),
                ExecArg::input(DNNL_ARG_MEAN, &mean),
                ExecArg::output(DNNL_ARG_VARIANCE, &mut variance),
            ],
        ),
        Err(DnnlError::InvalidArguments)
    );
    training
        .execute(
            &stream,
            vec![
                ExecArg::input(DNNL_ARG_SRC, &src),
                ExecArg::output(DNNL_ARG_DST, &mut dst),
                ExecArg::output(DNNL_ARG_MEAN, &mut mean),
                ExecArg::output(DNNL_ARG_VARIANCE, &mut variance),
            ],
        )
        .unwrap();
    assert_eq!(mean.as_slice().unwrap(), &[2.0, 4.0]);
    assert_eq!(variance.as_slice().unwrap(), &[1.0, 4.0]);

    // With global stats they're given, so they can be inputs.
    let inference = batch_norm(&engine, PropKind::ForwardInference, dnnl_use_global_stats);
    let mut dst = matrix(&engine, [0.0; 4]);
    inference
        .execute(
            &stream,
            vec![
                ExecArg::input(DNNL_ARG_SRC, &src),
                ExecArg::output(DNNL_ARG_DST, &mut dst),
                ExecArg::input(DNNL_ARG_MEAN, &mean),
                ExecArg::input(DNNL_ARG_VARIANCE, &variance),
            ],
        )
        .unwrap();
    assert_eq!(dst.as_slice().unwrap(), &[-1.0, -1.0, 1.0, 1.0]);
}

#[test]
fn test_memory_slices() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();

    let mut user = memory(&engine, &[1.0, 2.0, 3.0]);
    user.as_mut_slice().unwrap()[0] = 10.0;
    assert_eq!(user.as_slice().unwrap(), &[10.0, 2.0, 3.0]);

    let mut library = Memory::<f32>::new_with_library_buffer(engine.clone(), desc(3)).unwrap();
    library
        .as_mut_slice()
        .unwrap()
        .copy_from_slice(&[4.0, 5.0, 6.0]);
    assert_eq!(library.to_vec().unwrap(), vec![4.0, 5.0, 6.0]);

    let none = Memory::<f32>::new_without_buffer(engine.clone(), desc(3)).unwrap();
    assert_eq!(none.as_slice().err(), Some(DnnlError::InvalidArguments));
}

#[test]
fn test_zero_size_buffers() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();

    // Neither allocates: the allocator mustn't be asked for zero bytes.
    let empty = AlignedBuffer::<f32>::new(&[]).unwrap();
    assert!(empty.is_empty());
    assert!(empty.as_slice().is_empty());
    let mut zeroed = AlignedBuffer::<f32>::zeroed(0).unwrap();
    assert_eq!(zeroed.len(), 0);
    assert!(zeroed.as_mut_slice().is_empty());

    let memory = Memory::new_with_user_buffer(engine.clone(), desc(0), empty).unwrap();
    assert!(memory.to_vec().unwrap().is_empty());
}
