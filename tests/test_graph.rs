use {
    onednnl::{
        engine::Engine,
        error::DnnlError,
        graph::{
            graph::OneDNNGraph,
            ops_builders::{
                add::AddSpec, clamp::ClampAttrs, elu::EluAttrs, matmul::MatMulAttrs,
                softmax::SoftmaxSpec, AddOpBuilder, ClampOpBuilder, EluOpBuilder, MatMulOpBuilder,
                SoftmaxOpBuilder,
            },
            tensor::{logical::LogicalTensor, tensor::Tensor},
        },
        stream::Stream,
    },
    onednnl_sys::{
        dnnl_data_type_t::dnnl_f32, dnnl_fpmath_mode_t,
        dnnl_graph_layout_type_t::dnnl_graph_layout_type_strided,
        dnnl_graph_partition_policy_t::dnnl_graph_partition_policy_fusion,
        dnnl_graph_tensor_property_t::dnnl_graph_tensor_property_variable,
    },
    std::{collections::HashMap, sync::Arc},
};

/// A strided f32 logical tensor. The graph API identifies tensors by `id`, so
/// an op's output and the next op's input are two logical tensors with the
/// same id.
fn lt(id: usize, dims: &[i64]) -> LogicalTensor {
    LogicalTensor::new_with_dims(
        id,
        dnnl_f32,
        dims,
        dnnl_graph_layout_type_strided,
        dnnl_graph_tensor_property_variable,
    )
    .unwrap()
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{actual:?} vs {expected:?}");
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 1e-5, "{actual:?} vs {expected:?}");
    }
}

/// Finalizes and filters `graph`, checks it has exactly one partition, compiles and runs
/// it with `inputs` (keyed by logical tensor id), and returns every output
/// keyed by id.
fn run_single_partition(
    graph: &OneDNNGraph,
    engine: &Arc<Engine>,
    mut inputs: HashMap<usize, Vec<f32>>,
) -> HashMap<usize, Vec<f32>> {
    graph.finalize().unwrap();
    assert!(graph.is_finalized().unwrap());
    graph.filter(dnnl_graph_partition_policy_fusion).unwrap();

    let mut partitions = graph.get_partitions().unwrap();
    assert_eq!(partitions.len(), 1);
    let partition = partitions.pop().unwrap();
    assert!(partition.is_supported().unwrap());

    let in_ports = partition.get_input_ports().unwrap();
    let out_ports = partition.get_output_ports().unwrap();
    let compiled = partition.compile(engine).unwrap();

    let mut by_id: HashMap<usize, Tensor> = inputs
        .iter_mut()
        .map(|(id, data)| {
            let port = compiled.query_logical_tensor(*id).unwrap();
            (*id, Tensor::new(&port, engine, data).unwrap())
        })
        .collect();
    let input_tensors: Vec<Tensor> = in_ports
        .iter()
        .map(|port| by_id.remove(&port.id()).unwrap())
        .collect();

    let out_ports: Vec<LogicalTensor> = out_ports
        .iter()
        .map(|port| compiled.query_logical_tensor(port.id()).unwrap())
        .collect();
    let mut output_tensors: Vec<Tensor> = out_ports
        .iter()
        .map(|port| Tensor::new_library_allocated(port, engine).unwrap())
        .collect();

    let stream = Stream::new(Arc::clone(engine)).unwrap();
    let output_refs: Vec<&mut Tensor> = output_tensors.iter_mut().collect();
    compiled
        .execute(&stream, &input_tensors, &output_refs)
        .unwrap();
    stream.wait().unwrap();

    out_ports
        .iter()
        .zip(&output_tensors)
        .map(|(port, tensor)| (port.id(), tensor.to_vec().unwrap()))
        .collect()
}

#[test]
fn test_graph_matmul() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let mut graph = OneDNNGraph::new(Engine::CPU).unwrap();

    let op = MatMulOpBuilder::new(0)
        .required(MatMulAttrs {
            transpose_a: false,
            transpose_b: false,
        })
        .with_input(lt(0, &[2, 3]))
        .with_input(lt(1, &[3, 2]))
        .with_output(lt(2, &[2, 2]))
        .build("matmul")
        .unwrap();
    graph.add_op(op).unwrap();

    let inputs = HashMap::from([
        (0, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        (1, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]),
    ]);
    let outputs = run_single_partition(&graph, &engine, inputs);

    assert_close(&outputs[&2], &[58.0, 64.0, 139.0, 154.0]);
}

#[test]
fn test_graph_matmul_add_clamp_fuses_into_one_partition() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let mut graph = OneDNNGraph::new(Engine::CPU).unwrap();

    let matmul = MatMulOpBuilder::new(0)
        .required(MatMulAttrs {
            transpose_a: false,
            transpose_b: false,
        })
        .with_input(lt(0, &[2, 3]))
        .with_input(lt(1, &[3, 2]))
        .with_output(lt(2, &[2, 2]))
        .build("matmul")
        .unwrap();
    let add = AddOpBuilder::new(1)
        .with_input(lt(2, &[2, 2]))
        .with_input(lt(3, &[2, 2]))
        .with_output(lt(4, &[2, 2]))
        .build("add")
        .unwrap();
    let clamp = ClampOpBuilder::new(2)
        .required(ClampAttrs {
            min: 0.0,
            max: 100.0,
        })
        .with_input(lt(4, &[2, 2]))
        .with_output(lt(5, &[2, 2]))
        .build("clamp")
        .unwrap();
    graph.add_op(matmul).unwrap();
    graph.add_op(add).unwrap();
    graph.add_op(clamp).unwrap();
    assert_eq!(graph.ops().len(), 3);

    let inputs = HashMap::from([
        (0, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        (1, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]),
        (3, vec![-100.0, 0.0, -100.0, 0.0]),
    ]);
    let outputs = run_single_partition(&graph, &engine, inputs);

    // matmul = [58, 64, 139, 154]; + bias = [-42, 64, 39, 154]; clamp to [0, 100].
    assert_eq!(outputs.len(), 1);
    assert_close(&outputs[&5], &[0.0, 64.0, 39.0, 100.0]);
}

#[test]
fn test_graph_elu_uses_alpha() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let mut graph = OneDNNGraph::new(Engine::CPU).unwrap();

    let elu = EluOpBuilder::new(0)
        .required(EluAttrs { alpha: 0.5 })
        .with_input(lt(0, &[3]))
        .with_output(lt(1, &[3]))
        .build("elu")
        .unwrap();
    graph.add_op(elu).unwrap();

    let inputs = HashMap::from([(0, vec![-1.0, 0.0, 2.0])]);
    let outputs = run_single_partition(&graph, &engine, inputs);

    // elu(x) = x for x > 0, alpha * (e^x - 1) otherwise.
    let negative = 0.5 * ((-1.0f32).exp() - 1.0);
    assert_close(&outputs[&1], &[negative, 0.0, 2.0]);
}

#[test]
fn test_graph_softmax_with_extra_attr() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let mut graph = OneDNNGraph::new(Engine::CPU).unwrap();

    let softmax = SoftmaxOpBuilder::new(0)
        .with_extra_attr(SoftmaxSpec::AXIS, vec![1i64])
        .with_input(lt(0, &[2, 2]))
        .with_output(lt(1, &[2, 2]))
        .build("softmax")
        .unwrap();
    graph.add_op(softmax).unwrap();

    // Row 2 is [0, ln 3], so its softmax is [1/4, 3/4].
    let inputs = HashMap::from([(0, vec![0.0, 0.0, 0.0, 3.0f32.ln()])]);
    let outputs = run_single_partition(&graph, &engine, inputs);

    assert_close(&outputs[&1], &[0.5, 0.5, 0.25, 0.75]);
}

#[test]
fn test_graph_partition_ports() {
    let mut graph = OneDNNGraph::new(Engine::CPU).unwrap();
    let op = AddOpBuilder::new(0)
        .with_extra_attr(AddSpec::AUTO_BROADCAST, "none".to_string())
        .with_input(lt(10, &[4, 5]))
        .with_input(lt(11, &[4, 5]))
        .with_output(lt(12, &[4, 5]))
        .build("add")
        .unwrap();
    graph.add_op(op).unwrap();

    assert!(!graph.is_finalized().unwrap());
    graph.finalize().unwrap();
    assert!(graph.is_finalized().unwrap());

    // Partitions only exist once the graph is filtered.
    assert_eq!(graph.get_partition_num().unwrap(), 0);
    assert!(graph.get_partitions().is_err());

    graph.filter(dnnl_graph_partition_policy_fusion).unwrap();
    assert_eq!(graph.get_partition_num().unwrap(), 1);

    let partition = graph.get_partitions().unwrap().pop().unwrap();
    assert_eq!(partition.get_input_ports_num().unwrap(), 2);
    assert_eq!(partition.get_output_ports_num().unwrap(), 1);

    let mut in_ids: Vec<usize> = partition
        .get_input_ports()
        .unwrap()
        .iter()
        .map(LogicalTensor::id)
        .collect();
    in_ids.sort();
    assert_eq!(in_ids, vec![10, 11]);

    let out = partition.get_output_ports().unwrap().pop().unwrap();
    assert_eq!(out.id(), 12);
    assert_eq!(out.get_dims(), vec![4, 5]);
}

#[test]
fn test_graph_fpmath_mode() {
    let graph =
        OneDNNGraph::new_with_fpmath_mode(Engine::CPU, dnnl_fpmath_mode_t::dnnl_fpmath_mode_bf16)
            .unwrap();
    let (mode, _) = graph.get_fpmath_mode().unwrap();
    assert_eq!(mode, dnnl_fpmath_mode_t::dnnl_fpmath_mode_bf16);
}

#[test]
fn test_graph_rejects_op_missing_required_attrs() {
    let mut graph = OneDNNGraph::new(Engine::CPU).unwrap();

    // Clamp requires `min` and `max`.
    let clamp = ClampOpBuilder::new(0)
        .with_input(lt(0, &[4]))
        .with_output(lt(1, &[4]))
        .build("clamp")
        .unwrap();

    assert_eq!(graph.add_op(clamp), Err(DnnlError::InvalidGraphOp));
}

#[test]
fn test_graph_rejects_mismatched_matmul_shapes() {
    let mut graph = OneDNNGraph::new(Engine::CPU).unwrap();

    let op = MatMulOpBuilder::new(0)
        .required(MatMulAttrs {
            transpose_a: false,
            transpose_b: false,
        })
        .with_input(lt(0, &[2, 3]))
        .with_input(lt(1, &[4, 2]))
        .with_output(lt(2, &[2, 2]))
        .build("matmul")
        .unwrap();

    let result = graph
        .add_op(op)
        .and_then(|()| graph.finalize())
        .and_then(|()| graph.filter(dnnl_graph_partition_policy_fusion))
        .and_then(|()| graph.get_partitions())
        .and_then(|mut partitions| {
            let engine = Engine::new(Engine::CPU, 0)?;
            partitions.pop().unwrap().compile(&engine).map(|_| ())
        });

    assert!(result.is_err());
}

#[test]
fn test_logical_tensor_dims_and_id() {
    let t = lt(7, &[1, 3, 224, 224]);
    assert_eq!(t.id(), 7);
    assert_eq!(t.get_dims(), vec![1, 3, 224, 224]);
}

/// Builds and compiles a graph holding one `[2, 3] x [3, 2]` matmul.
fn compiled_matmul(engine: &Arc<Engine>) -> onednnl::graph::compiled_partition::CompiledPartition {
    let mut graph = OneDNNGraph::new(Engine::CPU).unwrap();
    let op = MatMulOpBuilder::new(0)
        .required(MatMulAttrs {
            transpose_a: false,
            transpose_b: false,
        })
        .with_input(lt(0, &[2, 3]))
        .with_input(lt(1, &[3, 2]))
        .with_output(lt(2, &[2, 2]))
        .build("matmul")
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
fn test_graph_output_into_user_buffer() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let compiled = compiled_matmul(&engine);

    let mut a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut b = vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let mut out = vec![0.0f32; 4];
    {
        let inputs = [
            Tensor::new(&compiled.query_logical_tensor(0).unwrap(), &engine, &mut a).unwrap(),
            Tensor::new(&compiled.query_logical_tensor(1).unwrap(), &engine, &mut b).unwrap(),
        ];
        let mut dst = Tensor::new(
            &compiled.query_logical_tensor(2).unwrap(),
            &engine,
            &mut out,
        )
        .unwrap();
        assert_eq!(dst.len(), 4);

        let stream = Stream::new(engine.clone()).unwrap();
        compiled.execute(&stream, &inputs, &[&mut dst]).unwrap();
        stream.wait().unwrap();
    }

    // The tensors borrowed `out` mutably; once they're gone it can be read.
    assert_close(&out, &[58.0, 64.0, 139.0, 154.0]);
}

#[test]
fn test_tensor_rejects_short_buffer() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let mut data = vec![0.0f32; 5];

    assert_eq!(
        Tensor::new(&lt(0, &[2, 3]), &engine, &mut data).err(),
        Some(DnnlError::InvalidArguments)
    );
}

#[test]
fn test_tensor_read_is_bounds_checked() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let mut data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let tensor = Tensor::new(&lt(0, &[2, 3]), &engine, &mut data).unwrap();

    // The buffer is longer than the tensor; only the tensor's 6 values count.
    assert_eq!(tensor.len(), 6);
    assert_eq!(tensor.to_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(tensor.get_data_handle(2).unwrap(), vec![1.0, 2.0]);
    assert_eq!(
        tensor.get_data_handle(7).err(),
        Some(DnnlError::InvalidArguments)
    );

    let library = Tensor::new_library_allocated(&lt(1, &[3]), &engine).unwrap();
    assert_eq!(library.len(), 3);
    assert!(library.get_data_handle(4).is_err());
}
