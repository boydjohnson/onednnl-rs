//! `DeviceTensor`: graph tensors whose buffer oneDNN allocates on the engine,
//! which is how a compiled partition runs on a GPU. Every test runs on the CPU
//! engine and, when there is one, on a GPU engine.

use {
    onednnl::{
        engine::Engine,
        error::DnnlError,
        graph::{
            compiled_partition::CompiledPartition,
            graph::OneDNNGraph,
            ops_builders::{clamp::ClampAttrs, AddOpBuilder, ClampOpBuilder},
            tensor::{device::DeviceTensor, logical::LogicalTensor, tensor::Tensor, AnyTensor},
        },
        stream::Stream,
    },
    onednnl_sys::{
        dnnl_data_type_t::{dnnl_f32, dnnl_s32},
        dnnl_graph_layout_type_t::dnnl_graph_layout_type_strided,
        dnnl_graph_partition_policy_t::dnnl_graph_partition_policy_fusion,
        dnnl_graph_tensor_property_t::dnnl_graph_tensor_property_variable,
    },
    std::sync::Arc,
};

const LEN: usize = 1000;

/// The CPU engine, and a GPU engine when there is one.
fn engines() -> Vec<Arc<Engine>> {
    let mut engines = vec![Engine::new(Engine::CPU, 0).unwrap()];
    if Engine::get_count(Engine::GPU) > 0 {
        engines.push(Engine::new(Engine::GPU, 0).unwrap());
    } else {
        eprintln!("no GPU engine: testing the CPU only");
    }
    engines
}

fn gpu() -> Option<Arc<Engine>> {
    if Engine::get_count(Engine::GPU) == 0 {
        eprintln!("skipping: no GPU engine");
        return None;
    }
    Some(Engine::new(Engine::GPU, 0).unwrap())
}

fn lt(id: usize) -> LogicalTensor {
    LogicalTensor::new_with_dims(
        id,
        dnnl_f32,
        &[LEN as i64],
        dnnl_graph_layout_type_strided,
        dnnl_graph_tensor_property_variable,
    )
    .unwrap()
}

fn compile(graph: OneDNNGraph, engine: &Arc<Engine>) -> CompiledPartition {
    graph.finalize().unwrap();
    graph.filter(dnnl_graph_partition_policy_fusion).unwrap();
    let mut partitions = graph.get_partitions().unwrap();
    assert_eq!(partitions.len(), 1);
    partitions.pop().unwrap().compile(engine).unwrap()
}

fn kind(engine: &Arc<Engine>) -> u32 {
    engine.get_kind().unwrap()
}

/// `2 = 0 + 1`.
fn compiled_add(engine: &Arc<Engine>) -> CompiledPartition {
    let mut graph = OneDNNGraph::new(kind(engine)).unwrap();
    let op = AddOpBuilder::new(0)
        .with_input(lt(0))
        .with_input(lt(1))
        .with_output(lt(2))
        .build("add")
        .unwrap();
    graph.add_op(op).unwrap();
    compile(graph, engine)
}

/// `3 = clamp(2, 0, 100)`.
fn compiled_clamp(engine: &Arc<Engine>) -> CompiledPartition {
    let mut graph = OneDNNGraph::new(kind(engine)).unwrap();
    let op = ClampOpBuilder::new(1)
        .required(ClampAttrs {
            min: 0.0,
            max: 100.0,
        })
        .with_input(lt(2))
        .with_output(lt(3))
        .build("clamp")
        .unwrap();
    graph.add_op(op).unwrap();
    compile(graph, engine)
}

fn device_tensor(id: usize, engine: &Arc<Engine>, value: impl Fn(usize) -> f32) -> DeviceTensor {
    let mut tensor = DeviceTensor::new(&lt(id), engine).unwrap();
    for (i, v) in tensor.map::<f32>().unwrap().iter_mut().enumerate() {
        *v = value(i);
    }
    tensor
}

#[test]
fn test_map_round_trips() {
    for engine in engines() {
        let mut tensor = DeviceTensor::new(&lt(0), &engine).unwrap();
        assert_eq!(tensor.len(), LEN);
        assert_eq!(tensor.data_type(), dnnl_f32);
        assert!(Arc::ptr_eq(tensor.engine(), &engine));

        let mut mapped = tensor.map::<f32>().unwrap();
        assert_eq!(mapped.len(), LEN);
        for (i, v) in mapped.iter_mut().enumerate() {
            *v = i as f32;
        }
        mapped.unmap().unwrap();

        let mapped = tensor.map::<f32>().unwrap();
        assert!(mapped.iter().enumerate().all(|(i, &v)| v == i as f32));
    }
}

#[test]
fn test_library_buffers_start_zeroed() {
    for engine in engines() {
        // Allocate and free a few dirty buffers first, so a fresh one is
        // likely to reuse dirty memory.
        for _ in 0..4 {
            device_tensor(0, &engine, |_| f32::NAN);
        }
        let mut tensor = DeviceTensor::new(&lt(0), &engine).unwrap();
        assert_eq!(*tensor.map::<f32>().unwrap(), [0.0; LEN]);
    }
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    for _ in 0..4 {
        let mut dirty = Tensor::new_library_allocated(&lt(0), &engine).unwrap();
        dirty.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
    }
    let tensor = Tensor::new_library_allocated(&lt(0), &engine).unwrap();
    assert_eq!(tensor.as_slice::<f32>().unwrap(), [0.0; LEN]);
}

#[test]
fn test_map_rejects_wrong_element_type() {
    for engine in engines() {
        let mut tensor = DeviceTensor::new(&lt(0), &engine).unwrap();
        assert_eq!(tensor.map::<i32>().err(), Some(DnnlError::InvalidDataType));
        assert_eq!(tensor.map::<u8>().err(), Some(DnnlError::InvalidDataType));
        // A failed map leaves nothing mapped.
        tensor.map::<f32>().unwrap();
    }
}

#[test]
fn test_new_rejects_unknown_dims() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let unknown = LogicalTensor::new_with_dims(
        0,
        dnnl_f32,
        &[-1],
        dnnl_graph_layout_type_strided,
        dnnl_graph_tensor_property_variable,
    )
    .unwrap();
    assert_eq!(
        DeviceTensor::new(&unknown, &engine).err(),
        Some(DnnlError::InvalidArguments)
    );
}

#[test]
fn test_execute_with_device_tensors() {
    for engine in engines() {
        let add = compiled_add(&engine);
        let a = device_tensor(0, &engine, |i| i as f32);
        let b = device_tensor(1, &engine, |i| 2.0 * i as f32);
        let mut out = DeviceTensor::new(&lt(2), &engine).unwrap();
        let stream = Stream::new(engine.clone()).unwrap();

        add.execute(&stream, &[&a, &b], &[&mut out]).unwrap();
        let mapped = out.map::<f32>().unwrap();
        assert!(mapped.iter().enumerate().all(|(i, &v)| v == 3.0 * i as f32));
    }
}

#[test]
fn test_output_feeds_the_next_partition_without_mapping() {
    for engine in engines() {
        let (add, clamp) = (compiled_add(&engine), compiled_clamp(&engine));
        let a = device_tensor(0, &engine, |i| i as f32);
        let b = device_tensor(1, &engine, |_| -500.0);
        let mut middle = DeviceTensor::new(&lt(2), &engine).unwrap();
        let mut out = DeviceTensor::new(&lt(3), &engine).unwrap();
        let stream = Stream::new(engine.clone()).unwrap();

        add.execute(&stream, &[&a, &b], &[&mut middle]).unwrap();
        clamp.execute(&stream, &[&middle], &[&mut out]).unwrap();
        let mapped = out.map::<f32>().unwrap();
        assert!(mapped
            .iter()
            .enumerate()
            .all(|(i, &v)| v == (i as f32 - 500.0).clamp(0.0, 100.0)));
    }
}

#[test]
fn test_execute_mixes_tensor_kinds_on_cpu() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let add = compiled_add(&engine);
    let a = Tensor::from_vec(&lt(0), &engine, vec![1.0f32; LEN]).unwrap();
    let b = device_tensor(1, &engine, |_| 2.0);
    let mut out = Tensor::zeroed(&lt(2), &engine).unwrap();
    let stream = Stream::new(engine.clone()).unwrap();

    let inputs: [&dyn AnyTensor; 2] = [&a, &b];
    add.execute(&stream, &inputs, &[&mut out]).unwrap();
    assert_eq!(out.as_slice::<f32>().unwrap(), [3.0; LEN]);
}

#[test]
fn test_execute_checks_ports() {
    for engine in engines() {
        let add = compiled_add(&engine);
        let a = device_tensor(0, &engine, |_| 1.0);
        let b = device_tensor(1, &engine, |_| 2.0);
        let mut out = DeviceTensor::new(&lt(2), &engine).unwrap();
        let small_lt = LogicalTensor::new_with_dims(
            2,
            dnnl_f32,
            &[LEN as i64 / 2],
            dnnl_graph_layout_type_strided,
            dnnl_graph_tensor_property_variable,
        )
        .unwrap();
        let mut small = DeviceTensor::new(&small_lt, &engine).unwrap();
        let ints_lt = LogicalTensor::new_with_dims(
            2,
            dnnl_s32,
            &[LEN as i64],
            dnnl_graph_layout_type_strided,
            dnnl_graph_tensor_property_variable,
        )
        .unwrap();
        let mut ints = DeviceTensor::new(&ints_lt, &engine).unwrap();
        let stream = Stream::new(engine.clone()).unwrap();

        assert_eq!(
            add.execute(&stream, &[&b, &a], &[&mut out]),
            Err(DnnlError::InvalidArguments)
        );
        assert_eq!(
            add.execute(&stream, &[&a, &b], &[&mut small]),
            Err(DnnlError::InvalidArguments)
        );
        assert_eq!(
            add.execute(&stream, &[&a, &b], &[&mut ints]),
            Err(DnnlError::InvalidDataType)
        );
        add.execute(&stream, &[&a, &b], &[&mut out]).unwrap();
        assert_eq!(*out.map::<f32>().unwrap(), [3.0; LEN]);
    }
}

#[test]
fn test_execute_rejects_host_tensor_on_gpu() {
    let Some(engine) = gpu() else { return };
    let add = compiled_add(&engine);
    let cpu = Engine::new(Engine::CPU, 0).unwrap();
    let a = Tensor::from_vec(&lt(0), &cpu, vec![1.0f32; LEN]).unwrap();
    let b = device_tensor(1, &engine, |_| 2.0);
    let mut out = DeviceTensor::new(&lt(2), &engine).unwrap();
    let stream = Stream::new(engine.clone()).unwrap();

    let inputs: [&dyn AnyTensor; 2] = [&a, &b];
    assert_eq!(
        add.execute(&stream, &inputs, &[&mut out]),
        Err(DnnlError::Unsupported)
    );
}

#[test]
fn test_execute_rejects_another_engines_device_tensor() {
    for engine in engines() {
        let other = Engine::new(engine.get_kind().unwrap(), 0).unwrap();
        let add = compiled_add(&engine);
        let a = device_tensor(0, &engine, |_| 1.0);
        let b = device_tensor(1, &other, |_| 2.0);
        let mut out = DeviceTensor::new(&lt(2), &engine).unwrap();
        let stream = Stream::new(engine.clone()).unwrap();

        assert_eq!(
            add.execute(&stream, &[&a, &b], &[&mut out]),
            Err(DnnlError::InvalidArguments)
        );
        assert_eq!(*out.map::<f32>().unwrap(), [0.0; LEN]);
    }
}

#[test]
fn test_device_tensor_outlives_engine() {
    for engine in engines() {
        let mut tensor = device_tensor(0, &engine, |i| i as f32);
        drop(engine);
        let _junk: Vec<Vec<u8>> = (0..20_000).map(|i| vec![0xAB; 8 + (i % 64) * 8]).collect();
        let mapped = tensor.map::<f32>().unwrap();
        assert!(mapped.iter().enumerate().all(|(i, &v)| v == i as f32));
        drop(mapped);
        // Dropping frees the buffer through the engine.
        drop(tensor);
    }
}
