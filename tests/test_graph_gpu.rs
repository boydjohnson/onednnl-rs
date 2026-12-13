//! The graph API on a GPU engine with host-memory `Tensor`s, which a GPU
//! kernel can't use and oneDNN doesn't reject, so they're CPU only. GPU
//! execution with `DeviceTensor`s is in `test_device_tensor.rs`. The tests
//! skip when there's no GPU engine.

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
        stream::Stream,
    },
    onednnl_sys::{
        dnnl_data_type_t::dnnl_f32, dnnl_engine_kind_t,
        dnnl_graph_layout_type_t::dnnl_graph_layout_type_strided,
        dnnl_graph_partition_policy_t::dnnl_graph_partition_policy_fusion,
        dnnl_graph_tensor_property_t::dnnl_graph_tensor_property_variable,
    },
    std::sync::Arc,
};

const LEN: usize = 8;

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

/// `out = in0 + in1`, built for `kind` and compiled on `engine`.
fn compiled_add(kind: dnnl_engine_kind_t::Type, engine: &Arc<Engine>) -> CompiledPartition {
    let mut graph = OneDNNGraph::new(kind).unwrap();
    let op = AddOpBuilder::new(0)
        .with_input(lt(0))
        .with_input(lt(1))
        .with_output(lt(2))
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

#[test]
fn test_tensor_constructors_reject_gpu() {
    let Some(engine) = gpu() else { return };
    let mut data = vec![0.0f32; LEN];

    assert_eq!(
        Tensor::from_vec(&lt(0), &engine, vec![1.0f32; LEN]).err(),
        Some(DnnlError::Unsupported)
    );
    assert_eq!(
        Tensor::from_mut_slice(&lt(0), &engine, &mut data).err(),
        Some(DnnlError::Unsupported)
    );
    assert_eq!(
        Tensor::zeroed(&lt(0), &engine).err(),
        Some(DnnlError::Unsupported)
    );
    // oneDNN would allocate device memory, which `as_slice` can't read.
    assert_eq!(
        Tensor::new_library_allocated(&lt(0), &engine).err(),
        Some(DnnlError::Unsupported)
    );
}

#[test]
fn test_execute_rejects_gpu_stream() {
    let Some(engine) = gpu() else { return };
    // A GPU partition compiles; running it on CPU tensors would hand their
    // host pointers to a GPU kernel, which oneDNN reports as a success.
    let compiled = compiled_add(Engine::GPU, &engine);
    let cpu = Engine::new(Engine::CPU, 0).unwrap();
    let a = Tensor::from_vec(&lt(0), &cpu, vec![1.0f32; LEN]).unwrap();
    let b = Tensor::from_vec(&lt(1), &cpu, vec![2.0f32; LEN]).unwrap();
    let mut out = Tensor::zeroed(&lt(2), &cpu).unwrap();
    let stream = Stream::new(engine.clone()).unwrap();

    assert_eq!(
        compiled.execute(&stream, &[&a, &b], &[&mut out]),
        Err(DnnlError::Unsupported)
    );
    assert_eq!(out.as_slice::<f32>().unwrap(), &[0.0; LEN]);
}

#[test]
fn test_cpu_execute_still_works_with_a_gpu_present() {
    let Some(_gpu) = gpu() else { return };
    let cpu = Engine::new(Engine::CPU, 0).unwrap();
    let compiled = compiled_add(Engine::CPU, &cpu);
    let a = Tensor::from_vec(&lt(0), &cpu, vec![1.0f32; LEN]).unwrap();
    let b = Tensor::from_vec(&lt(1), &cpu, vec![2.0f32; LEN]).unwrap();
    let mut out = Tensor::zeroed(&lt(2), &cpu).unwrap();
    let stream = Stream::new(cpu.clone()).unwrap();

    compiled.execute(&stream, &[&a, &b], &[&mut out]).unwrap();
    assert_eq!(out.as_slice::<f32>().unwrap(), &[3.0; LEN]);
}
