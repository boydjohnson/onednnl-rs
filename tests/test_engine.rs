//! An engine shared across threads, and objects that outlive every `Arc` the
//! caller holds to their engine. oneDNN's memories, streams, primitive
//! descriptors, graph tensors and compiled partitions point at their engine
//! without owning it, so each wrapper keeps an `Arc<Engine>`; before that, the
//! outlives tests crashed.

use {
    onednnl::{
        engine::Engine,
        error::DnnlError,
        graph::{
            compiled_partition::CompiledPartition,
            graph::OneDNNGraph,
            ops_builders::AddOpBuilder,
            tensor::{logical::LogicalTensor, tensor::Tensor},
        },
        memory::{descriptor::new_plain_descriptor, Memory},
        primitive::{
            attributes::PrimitiveAttributes, descriptor::PrimitiveDescriptor, ExecArg, Primitive,
        },
        primitives::binary::{Binary, ForwardBinaryConfig},
        stream::Stream,
    },
    onednnl_sys::{
        dnnl_data_type_t::dnnl_f32, dnnl_graph_layout_type_t::dnnl_graph_layout_type_strided,
        dnnl_graph_partition_policy_t::dnnl_graph_partition_policy_fusion,
        dnnl_graph_tensor_property_t::dnnl_graph_tensor_property_variable, DNNL_ARG_DST,
        DNNL_ARG_SRC_0, DNNL_ARG_SRC_1,
    },
    std::sync::Arc,
};

fn add_config(len: i64) -> ForwardBinaryConfig {
    let desc = || new_plain_descriptor([len], dnnl_f32).unwrap();
    ForwardBinaryConfig {
        alg_kind: Binary::ADD,
        src0_desc: desc(),
        src1_desc: desc(),
        dst_desc: desc(),
        attr: PrimitiveAttributes::new().unwrap(),
    }
}

/// Runs `add` on its own engine and returns how many results are wrong.
fn run_add(add: &Primitive<ForwardBinaryConfig>, len: i64) -> usize {
    let engine = add.engine();
    let memory = || {
        Memory::<f32>::new_with_library_buffer(
            engine.clone(),
            new_plain_descriptor([len], dnnl_f32).unwrap(),
        )
        .unwrap()
    };
    let (mut a, mut b, mut c) = (memory(), memory(), memory());
    for (i, v) in a.map().unwrap().iter_mut().enumerate() {
        *v = i as f32;
    }
    for (i, v) in b.map().unwrap().iter_mut().enumerate() {
        *v = (2 * i) as f32;
    }
    let stream = Stream::new(engine.clone()).unwrap();
    add.execute(
        &stream,
        vec![
            ExecArg::input(DNNL_ARG_SRC_0, &a),
            ExecArg::input(DNNL_ARG_SRC_1, &b),
            ExecArg::output(DNNL_ARG_DST, &mut c),
        ],
    )
    .unwrap();
    let wrong = c
        .map()
        .unwrap()
        .iter()
        .enumerate()
        .filter(|&(i, &v)| v != (3 * i) as f32)
        .count();
    wrong
}

fn lt(id: usize, len: i64) -> LogicalTensor {
    LogicalTensor::new_with_dims(
        id,
        dnnl_f32,
        &[len],
        dnnl_graph_layout_type_strided,
        dnnl_graph_tensor_property_variable,
    )
    .unwrap()
}

fn compiled_add(engine: &Arc<Engine>, len: i64) -> CompiledPartition {
    let mut graph = OneDNNGraph::new(Engine::CPU).unwrap();
    let op = AddOpBuilder::new(0)
        .with_input(lt(0, len))
        .with_input(lt(1, len))
        .with_output(lt(2, len))
        .build("add")
        .unwrap();
    graph.add_op(op).unwrap();
    graph.finalize().unwrap();
    graph.filter(dnnl_graph_partition_policy_fusion).unwrap();
    graph
        .get_partitions()
        .unwrap()
        .pop()
        .unwrap()
        .compile(engine)
        .unwrap()
}

/// Runs `cp` with tensors and a stream on `engine`; returns how many results
/// are wrong.
fn run_compiled_add(cp: &CompiledPartition, engine: &Arc<Engine>, len: i64) -> usize {
    let a = Tensor::from_vec(&lt(0, len), engine, vec![1.0f32; len as usize]).unwrap();
    let b = Tensor::from_vec(&lt(1, len), engine, vec![2.0f32; len as usize]).unwrap();
    let mut out = Tensor::zeroed(&lt(2, len), engine).unwrap();
    let stream = Stream::new(engine.clone()).unwrap();
    cp.execute(&stream, &[&a, &b], &[&mut out]).unwrap();
    let wrong = out
        .as_slice::<f32>()
        .unwrap()
        .iter()
        .filter(|&&v| v != 3.0)
        .count();
    wrong
}

/// Reuses freed heap memory, so code still pointing at a freed engine reads
/// garbage rather than stale but intact data.
fn churn_heap() -> Vec<Vec<u8>> {
    (0..20_000).map(|i| vec![0xAB; 8 + (i % 64) * 8]).collect()
}

fn shared_across_threads(kind: u32) {
    if Engine::get_count(kind) == 0 {
        eprintln!("skipping: no engine of kind {kind}");
        return;
    }
    let engine = Engine::new(kind, 0).unwrap();
    let wrong: usize = std::thread::scope(|s| {
        let threads: Vec<_> = (0..8)
            .map(|t| {
                let engine = engine.clone();
                s.spawn(move || {
                    let mut wrong = 0;
                    for i in 0..50 {
                        // Vary the size so threads create primitives
                        // concurrently instead of all hitting the cache.
                        let len = 1000 + ((t * 50 + i) % 32) as i64 * 37;
                        let add = Primitive::new(add_config(len), engine.clone()).unwrap();
                        wrong += run_add(&add, len);
                        if kind == Engine::CPU && i % 5 == 0 {
                            wrong += run_compiled_add(&compiled_add(&engine, len), &engine, len);
                        }
                    }
                    wrong
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).sum()
    });
    assert_eq!(wrong, 0);
}

#[test]
fn test_cpu_engine_shared_across_threads() {
    shared_across_threads(Engine::CPU);
}

#[test]
fn test_gpu_engine_shared_across_threads() {
    shared_across_threads(Engine::GPU);
}

#[test]
fn test_primitive_runs_on_its_descriptors_engine() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let desc = PrimitiveDescriptor::new(add_config(4), engine.clone()).unwrap();
    assert!(Arc::ptr_eq(desc.engine(), &engine));
    let add = Primitive::from_descriptor(desc).unwrap();
    assert!(Arc::ptr_eq(add.engine(), &engine));
}

#[test]
fn test_primitive_descriptor_outlives_engine() {
    // The descriptor takes the only `Arc`.
    let desc =
        PrimitiveDescriptor::new(add_config(1000), Engine::new(Engine::CPU, 0).unwrap()).unwrap();
    let _junk = churn_heap();
    let add = Primitive::from_descriptor(desc).unwrap();
    assert_eq!(run_add(&add, 1000), 0);
}

#[test]
fn test_library_tensor_outlives_engine() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let mut tensor = Tensor::new_library_allocated(&lt(0, 1000), &engine).unwrap();
    drop(engine);
    let _junk = churn_heap();
    tensor.as_mut_slice::<f32>().unwrap().fill(1.5);
    assert!(tensor.as_slice::<f32>().unwrap().iter().all(|&v| v == 1.5));
    // Dropping frees the buffer through the engine's allocator.
    drop(tensor);
}

#[test]
fn test_compiled_partition_outlives_engine() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let cp = compiled_add(&engine, 1000);
    drop(engine);
    let _junk = churn_heap();
    let engine = cp.engine().clone();
    assert_eq!(run_compiled_add(&cp, &engine, 1000), 0);
}

#[test]
fn test_compiled_partition_rejects_another_engines_stream() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let other = Engine::new(Engine::CPU, 0).unwrap();
    let cp = compiled_add(&engine, 4);
    let a = Tensor::from_vec(&lt(0, 4), &engine, vec![1.0f32; 4]).unwrap();
    let b = Tensor::from_vec(&lt(1, 4), &engine, vec![2.0f32; 4]).unwrap();
    let mut out = Tensor::zeroed(&lt(2, 4), &engine).unwrap();

    // oneDNN throws a C++ exception here, which aborted the process.
    let stream = Stream::new(other).unwrap();
    assert_eq!(
        cp.execute(&stream, &[&a, &b], &[&mut out]).err(),
        Some(DnnlError::InvalidArguments)
    );
    assert_eq!(out.as_slice::<f32>().unwrap(), [0.0; 4]);

    let stream = Stream::new(engine).unwrap();
    cp.execute(&stream, &[&a, &b], &[&mut out]).unwrap();
    assert_eq!(out.as_slice::<f32>().unwrap(), [3.0; 4]);
}
