use {
    onednnl::{
        element::Element,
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
        dnnl_data_type_t::{
            self, dnnl_bf16, dnnl_boolean, dnnl_f32, dnnl_f64, dnnl_s32, dnnl_s8, dnnl_u8,
        },
        dnnl_fpmath_mode_t,
        dnnl_graph_layout_type_t::{
            dnnl_graph_layout_type_any, dnnl_graph_layout_type_strided,
            dnnl_graph_layout_type_undef,
        },
        dnnl_graph_partition_policy_t::{
            dnnl_graph_partition_policy_debug, dnnl_graph_partition_policy_fusion,
        },
        dnnl_graph_tensor_property_t::dnnl_graph_tensor_property_variable,
    },
    std::{collections::HashMap, fmt::Debug, sync::Arc},
};

/// A strided f32 logical tensor. The graph API identifies tensors by `id`, so
/// an op's output and the next op's input are two logical tensors with the
/// same id.
fn lt(id: usize, dims: &[i64]) -> LogicalTensor {
    typed_lt(id, dnnl_f32, dims)
}

/// A strided logical tensor of `data_type`.
fn typed_lt(id: usize, data_type: dnnl_data_type_t::Type, dims: &[i64]) -> LogicalTensor {
    LogicalTensor::new_with_dims(
        id,
        data_type,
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

    // Inputs own their data; tensors are passed to `execute` by reference.
    let input_tensors: Vec<Tensor> = in_ports
        .iter()
        .map(|port| {
            let data = inputs.remove(&port.id()).unwrap();
            let port = compiled.query_logical_tensor(port.id()).unwrap();
            Tensor::from_vec(&port, engine, data).unwrap()
        })
        .collect();
    let mut output_tensors: Vec<Tensor> = out_ports
        .iter()
        .map(|port| {
            let port = compiled.query_logical_tensor(port.id()).unwrap();
            Tensor::zeroed(&port, engine).unwrap()
        })
        .collect();

    let stream = Stream::new(Arc::clone(engine)).unwrap();
    let input_refs: Vec<&Tensor> = input_tensors.iter().collect();
    let output_refs: Vec<&mut Tensor> = output_tensors.iter_mut().collect();
    compiled
        .execute(&stream, &input_refs, &output_refs)
        .unwrap();
    stream.wait().unwrap();

    out_ports
        .iter()
        .zip(output_tensors)
        .map(|(port, tensor)| (port.id(), tensor.into_vec::<f32>().unwrap()))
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
fn test_graph_borrowed_tensors() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let compiled = compiled_matmul(&engine);

    let mut a = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut b = vec![7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
    let mut out = vec![0.0f32; 4];
    {
        let lt_a = compiled.query_logical_tensor(0).unwrap();
        let lt_b = compiled.query_logical_tensor(1).unwrap();
        let lt_out = compiled.query_logical_tensor(2).unwrap();
        let a = Tensor::from_mut_slice(&lt_a, &engine, &mut a).unwrap();
        let b = Tensor::from_mut_slice(&lt_b, &engine, &mut b).unwrap();
        let mut dst = Tensor::from_mut_slice(&lt_out, &engine, &mut out).unwrap();

        let stream = Stream::new(engine.clone()).unwrap();
        compiled.execute(&stream, &[&a, &b], &[&mut dst]).unwrap();
        stream.wait().unwrap();
        assert_close(dst.as_slice::<f32>().unwrap(), &[58.0, 64.0, 139.0, 154.0]);
    }

    // The tensors borrowed `out` mutably; once they're gone it can be read.
    assert_close(&out, &[58.0, 64.0, 139.0, 154.0]);
}

#[test]
fn test_graph_library_allocated_output() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let compiled = compiled_matmul(&engine);

    let a = Tensor::from_vec(
        &compiled.query_logical_tensor(0).unwrap(),
        &engine,
        vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    .unwrap();
    let b = Tensor::from_vec(
        &compiled.query_logical_tensor(1).unwrap(),
        &engine,
        vec![7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0],
    )
    .unwrap();
    let mut dst =
        Tensor::new_library_allocated(&compiled.query_logical_tensor(2).unwrap(), &engine).unwrap();

    let stream = Stream::new(engine.clone()).unwrap();
    compiled.execute(&stream, &[&a, &b], &[&mut dst]).unwrap();
    stream.wait().unwrap();

    assert_close(dst.as_slice::<f32>().unwrap(), &[58.0, 64.0, 139.0, 154.0]);
    assert_close(&dst.into_vec::<f32>().unwrap(), &[58.0, 64.0, 139.0, 154.0]);
}

#[test]
fn test_graph_chains_partitions_through_one_tensor() {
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
    let clamp = ClampOpBuilder::new(1)
        .required(ClampAttrs {
            min: 60.0,
            max: 150.0,
        })
        .with_input(lt(2, &[2, 2]))
        .with_output(lt(3, &[2, 2]))
        .build("clamp")
        .unwrap();
    graph.add_op(matmul).unwrap();
    graph.add_op(clamp).unwrap();
    graph.finalize().unwrap();

    // The debug policy puts each op in its own partition.
    graph.filter(dnnl_graph_partition_policy_debug).unwrap();
    let partitions = graph.get_partitions().unwrap();
    assert_eq!(partitions.len(), 2);
    let (matmul, clamp): (Vec<_>, Vec<_>) = partitions.into_iter().partition(|p| {
        p.get_input_ports()
            .unwrap()
            .iter()
            .any(|port| port.id() == 0)
    });
    let matmul = matmul.into_iter().next().unwrap().compile(&engine).unwrap();
    let clamp = clamp.into_iter().next().unwrap().compile(&engine).unwrap();

    let a = Tensor::from_vec(
        &matmul.query_logical_tensor(0).unwrap(),
        &engine,
        vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    .unwrap();
    let b = Tensor::from_vec(
        &matmul.query_logical_tensor(1).unwrap(),
        &engine,
        vec![7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0],
    )
    .unwrap();
    let mut middle = Tensor::zeroed(&matmul.query_logical_tensor(2).unwrap(), &engine).unwrap();
    let mut out = Tensor::zeroed(&clamp.query_logical_tensor(3).unwrap(), &engine).unwrap();

    let stream = Stream::new(engine.clone()).unwrap();
    matmul.execute(&stream, &[&a, &b], &[&mut middle]).unwrap();
    clamp.execute(&stream, &[&middle], &[&mut out]).unwrap();
    stream.wait().unwrap();

    assert_close(
        middle.as_slice::<f32>().unwrap(),
        &[58.0, 64.0, 139.0, 154.0],
    );
    assert_close(out.as_slice::<f32>().unwrap(), &[60.0, 64.0, 139.0, 150.0]);
}

#[test]
fn test_tensor_owned_data() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();

    // `from_vec` keeps the whole vec; the tensor sees the first 6 values.
    let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let mut tensor = Tensor::from_vec(&lt(0, &[2, 3]), &engine, data).unwrap();
    assert_eq!(tensor.len(), 6);
    assert_eq!(
        tensor.as_slice::<f32>().unwrap(),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );

    tensor.as_mut_slice::<f32>().unwrap()[5] = 60.0;
    assert_eq!(
        tensor.into_vec::<f32>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 60.0, 7.0]
    );

    let zeroed = Tensor::zeroed(&lt(1, &[3]), &engine).unwrap();
    assert_eq!(zeroed.as_slice::<f32>().unwrap(), &[0.0, 0.0, 0.0]);
}

#[test]
fn test_tensor_rejects_short_buffer() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();

    assert_eq!(
        Tensor::from_vec(&lt(0, &[2, 3]), &engine, vec![0.0f32; 5]).err(),
        Some(DnnlError::InvalidArguments)
    );

    let mut data = vec![0.0f32; 5];
    assert_eq!(
        Tensor::from_mut_slice(&lt(0, &[2, 3]), &engine, &mut data).err(),
        Some(DnnlError::InvalidArguments)
    );
}

#[test]
fn test_tensor_borrowed_view_is_tensor_length() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let mut data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let mut tensor = Tensor::from_mut_slice(&lt(0, &[2, 3]), &engine, &mut data).unwrap();

    assert_eq!(tensor.len(), 6);
    tensor.as_mut_slice::<f32>().unwrap()[0] = 10.0;
    assert_eq!(
        tensor.as_slice::<f32>().unwrap(),
        &[10.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
    assert_eq!(
        tensor.into_vec::<f32>().unwrap(),
        vec![10.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );

    assert_eq!(data, vec![10.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
}

/// Asserts every result in `errors` is `expected`.
fn assert_all_err(errors: &[Option<DnnlError>], expected: DnnlError, context: &str) {
    for error in errors {
        assert_eq!(error.as_ref(), Some(&expected), "{context}: {errors:?}");
    }
}

#[test]
fn test_tensor_constructors_reject_unsized_logical_tensors() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let with_layout = |layout| {
        LogicalTensor::new_with_dims(
            0,
            dnnl_f32,
            &[2, 3],
            layout,
            dnnl_graph_tensor_property_variable,
        )
        .unwrap()
    };
    let unknown_dims = |ndims| {
        LogicalTensor::create(
            0,
            dnnl_f32,
            ndims,
            dnnl_graph_layout_type_strided,
            dnnl_graph_tensor_property_variable,
        )
        .unwrap()
    };
    let cases = [
        ("unknown number of dims", unknown_dims(-1)),
        ("2 unknown dims", unknown_dims(2)),
        ("negative dim", lt(0, &[2, -1])),
        ("layout any", with_layout(dnnl_graph_layout_type_any)),
        ("layout undef", with_layout(dnnl_graph_layout_type_undef)),
    ];

    // oneDNN reports size 0 for unknown dims and garbage for `any`/`undef`.
    for (name, lt) in &cases {
        let mut buffer = vec![0.0f32; 64];
        let errors = [
            Tensor::zeroed(lt, &engine).err(),
            Tensor::from_vec(lt, &engine, vec![0.0f32; 64]).err(),
            Tensor::from_mut_slice(lt, &engine, &mut buffer).err(),
            Tensor::new_library_allocated(lt, &engine).err(),
        ];
        assert_all_err(&errors, DnnlError::InvalidArguments, name);
    }
}

/// Round-trips `values` through an owned tensor of `data_type`.
fn round_trip<T: Element + PartialEq + Debug>(
    engine: &Arc<Engine>,
    data_type: dnnl_data_type_t::Type,
    values: [T; 4],
) {
    let lt = typed_lt(0, data_type, &[2, 2]);
    let data = values.to_vec();
    let ptr = data.as_ptr();
    let mut tensor = Tensor::from_vec(&lt, engine, data).unwrap();

    assert_eq!(tensor.data_type(), data_type);
    assert_eq!(tensor.len(), 4);
    assert_eq!(tensor.as_slice::<T>().unwrap(), &values);
    tensor.as_mut_slice::<T>().unwrap()[0] = values[3];

    let out = tensor.into_vec::<T>().unwrap();
    assert_eq!(out.as_ptr(), ptr, "into_vec copied an owned vec");
    assert_eq!(out, [values[3], values[1], values[2], values[3]]);

    let zeroed = Tensor::zeroed(&lt, engine).unwrap();
    assert_eq!(zeroed.as_slice::<T>().unwrap(), &[T::default(); 4]);
}

#[test]
fn test_tensor_element_types() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    round_trip(&engine, dnnl_f32, [1.5f32, -2.0, 3.0, 4.0]);
    round_trip(&engine, dnnl_f64, [1.5f64, -2.0, 3.0, 4.0]);
    round_trip(&engine, dnnl_s32, [1i32, -2, 3, i32::MAX]);
    round_trip(&engine, dnnl_s8, [1i8, -2, 3, i8::MIN]);
    round_trip(&engine, dnnl_u8, [1u8, 2, 3, u8::MAX]);
}

#[cfg(feature = "half")]
#[test]
fn test_tensor_half_element_types() {
    use half::{bf16, f16};
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    round_trip(
        &engine,
        dnnl_bf16,
        [1.5, -2.0, 3.0, 4.0].map(bf16::from_f32),
    );
    round_trip(
        &engine,
        onednnl_sys::dnnl_data_type_t::dnnl_f16,
        [1.5, -2.0, 3.0, 4.0].map(f16::from_f32),
    );
}

#[test]
fn test_tensor_checks_element_type() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let s32 = typed_lt(0, dnnl_s32, &[4]);

    // f32 data for an s32 logical tensor: the right size, the wrong type.
    let mut floats = vec![0.0f32; 4];
    assert_eq!(
        Tensor::from_vec(&s32, &engine, vec![0.0f32; 4]).err(),
        Some(DnnlError::InvalidDataType)
    );
    assert_eq!(
        Tensor::from_mut_slice(&s32, &engine, &mut floats).err(),
        Some(DnnlError::InvalidDataType)
    );

    let mut tensor = Tensor::from_vec(&s32, &engine, vec![1i32, 2, 3, 4]).unwrap();
    assert_eq!(
        tensor.as_slice::<f32>().err(),
        Some(DnnlError::InvalidDataType)
    );
    assert_eq!(
        tensor.as_mut_slice::<u8>().err(),
        Some(DnnlError::InvalidDataType)
    );

    // `into_vec` with the wrong type gives the tensor back, intact.
    let tensor = tensor.into_vec::<f32>().unwrap_err();
    assert_eq!(tensor.into_vec::<i32>().unwrap(), vec![1, 2, 3, 4]);
}

#[test]
fn test_tensor_data_type_without_element() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();

    // No Rust element type for boolean: `zeroed` can't pick one, but oneDNN
    // can still allocate the buffer.
    let boolean = typed_lt(0, dnnl_boolean, &[4]);
    assert_eq!(
        Tensor::zeroed(&boolean, &engine).err(),
        Some(DnnlError::InvalidDataType)
    );
    let library = Tensor::new_library_allocated(&boolean, &engine).unwrap();
    assert_eq!(library.data_type(), dnnl_boolean);
    assert_eq!(library.len(), 4);
    assert_eq!(
        library.as_slice::<u8>().err(),
        Some(DnnlError::InvalidDataType)
    );

    // bf16 has an element type only with feature `half`.
    let bf16 = typed_lt(0, dnnl_bf16, &[4]);
    let library = Tensor::new_library_allocated(&bf16, &engine).unwrap();
    assert_eq!(library.len(), 4);
    #[cfg(not(feature = "half"))]
    assert_eq!(
        Tensor::zeroed(&bf16, &engine).err(),
        Some(DnnlError::InvalidDataType)
    );
    #[cfg(feature = "half")]
    assert_eq!(Tensor::zeroed(&bf16, &engine).unwrap().len(), 4);
}

#[test]
fn test_tensor_zero_size() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();

    for dims in [&[0][..], &[2, 0]] {
        let empty = lt(0, dims);

        let mut zeroed = Tensor::zeroed(&empty, &engine).unwrap();
        assert!(zeroed.is_empty());
        assert!(zeroed.as_slice::<f32>().unwrap().is_empty());
        assert!(zeroed.as_mut_slice::<f32>().unwrap().is_empty());
        assert!(zeroed.into_vec::<f32>().unwrap().is_empty());

        let owned = Tensor::from_vec(&empty, &engine, Vec::<f32>::new()).unwrap();
        assert!(owned.is_empty());

        let mut buffer: [f32; 0] = [];
        let mut borrowed = Tensor::from_mut_slice(&empty, &engine, &mut buffer).unwrap();
        assert!(borrowed.as_mut_slice::<f32>().unwrap().is_empty());
        assert!(borrowed.into_vec::<f32>().unwrap().is_empty());

        // oneDNN won't allocate a zero-size buffer.
        assert_eq!(
            Tensor::new_library_allocated(&empty, &engine).err(),
            Some(DnnlError::OutOfMemory)
        );
    }
}

#[test]
fn test_tensor_library_allocated() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let mut tensor = Tensor::new_library_allocated(&lt(0, &[2, 3]), &engine).unwrap();

    assert_eq!(tensor.len(), 6);
    assert_eq!(tensor.as_slice::<f32>().unwrap().len(), 6);

    tensor
        .as_mut_slice::<f32>()
        .unwrap()
        .copy_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(
        tensor.as_slice::<f32>().unwrap(),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
    assert_eq!(
        tensor.into_vec::<f32>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
}

#[test]
fn test_execute_checks_tensors_against_ports() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let compiled = compiled_matmul(&engine);
    let stream = Stream::new(engine.clone()).unwrap();

    let a = Tensor::from_vec(
        &compiled.query_logical_tensor(0).unwrap(),
        &engine,
        vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    .unwrap();
    let b = Tensor::from_vec(
        &compiled.query_logical_tensor(1).unwrap(),
        &engine,
        vec![7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0],
    )
    .unwrap();
    let mut dst = Tensor::zeroed(&compiled.query_logical_tensor(2).unwrap(), &engine).unwrap();

    // An output whose logical tensor and buffer are smaller than the port's:
    // oneDNN would write all 4 results into a 1-float buffer.
    let mut small = Tensor::from_vec(&lt(2, &[1]), &engine, vec![-1.0f32]).unwrap();
    assert_eq!(
        compiled.execute(&stream, &[&a, &b], &[&mut small]),
        Err(DnnlError::InvalidArguments)
    );
    assert_eq!(small.as_slice::<f32>().unwrap(), &[-1.0]);

    // A small logical tensor over a big enough buffer is fine.
    let mut roomy = Tensor::from_vec(&lt(2, &[1]), &engine, vec![-1.0f32; 4]).unwrap();
    compiled.execute(&stream, &[&a, &b], &[&mut roomy]).unwrap();
    stream.wait().unwrap();
    assert_close(
        &roomy.into_vec::<f32>().unwrap(),
        &[58.0, 64.0, 139.0, 154.0],
    );

    // A tensor whose id isn't the port's.
    let mut wrong_id = Tensor::zeroed(&lt(99, &[2, 2]), &engine).unwrap();
    assert_eq!(
        compiled.execute(&stream, &[&a, &b], &[&mut wrong_id]),
        Err(DnnlError::InvalidArguments)
    );

    // Inputs in the wrong order, or missing.
    assert_eq!(
        compiled.execute(&stream, &[&b, &a], &[&mut dst]),
        Err(DnnlError::InvalidArguments)
    );
    assert_eq!(
        compiled.execute(&stream, &[&a], &[&mut dst]),
        Err(DnnlError::InvalidArguments)
    );
    assert_eq!(dst.as_slice::<f32>().unwrap(), &[0.0; 4]);

    compiled.execute(&stream, &[&a, &b], &[&mut dst]).unwrap();
    stream.wait().unwrap();
    assert_close(dst.as_slice::<f32>().unwrap(), &[58.0, 64.0, 139.0, 154.0]);
}

#[test]
fn test_logical_tensor_edge_cases() {
    let unknown = LogicalTensor::create(
        0,
        dnnl_f32,
        -1,
        dnnl_graph_layout_type_strided,
        dnnl_graph_tensor_property_variable,
    )
    .unwrap();
    assert!(unknown.get_dims().is_empty());

    let too_many = LogicalTensor::new_with_dims(
        0,
        dnnl_f32,
        &[1; 13],
        dnnl_graph_layout_type_strided,
        dnnl_graph_tensor_property_variable,
    );
    assert_eq!(too_many.err(), Some(DnnlError::InvalidArguments));
}

#[test]
fn test_execute_checks_data_types() {
    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let compiled = compiled_matmul(&engine);
    let stream = Stream::new(engine.clone()).unwrap();
    let a = Tensor::from_vec(&lt(0, &[2, 3]), &engine, vec![1.0f32; 6]).unwrap();
    let b = Tensor::from_vec(&lt(1, &[3, 2]), &engine, vec![1.0f32; 6]).unwrap();

    // An s32 output with the port's id and size: oneDNN would write f32 bits
    // into it.
    let mut ints = Tensor::zeroed(&typed_lt(2, dnnl_s32, &[2, 2]), &engine).unwrap();
    assert_eq!(
        compiled.execute(&stream, &[&a, &b], &[&mut ints]),
        Err(DnnlError::InvalidDataType)
    );
    assert_eq!(ints.as_slice::<i32>().unwrap(), &[0; 4]);
}

#[cfg(feature = "half")]
#[test]
fn test_graph_bf16_matmul() {
    use half::bf16;

    let engine = Engine::new(Engine::CPU, 0).unwrap();
    let mut graph = OneDNNGraph::new(Engine::CPU).unwrap();
    let op = MatMulOpBuilder::new(0)
        .required(MatMulAttrs {
            transpose_a: false,
            transpose_b: false,
        })
        .with_input(typed_lt(0, dnnl_bf16, &[2, 3]))
        .with_input(typed_lt(1, dnnl_bf16, &[3, 2]))
        .with_output(typed_lt(2, dnnl_bf16, &[2, 2]))
        .build("matmul")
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
    let stream = Stream::new(engine.clone()).unwrap();

    let bf16s = |values: [f32; 6]| values.map(bf16::from_f32).to_vec();
    let a = Tensor::from_vec(
        &compiled.query_logical_tensor(0).unwrap(),
        &engine,
        bf16s([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    )
    .unwrap();
    let b = Tensor::from_vec(
        &compiled.query_logical_tensor(1).unwrap(),
        &engine,
        bf16s([7.0, 8.0, 9.0, 10.0, 11.0, 12.0]),
    )
    .unwrap();
    let mut dst = Tensor::zeroed(&compiled.query_logical_tensor(2).unwrap(), &engine).unwrap();

    // f32 data the size of `a` (3 f32s = 6 bf16s): rejected, not misread.
    let floats = Tensor::from_vec(&lt(0, &[3]), &engine, vec![1.0f32; 3]).unwrap();
    assert_eq!(
        compiled.execute(&stream, &[&floats, &b], &[&mut dst]),
        Err(DnnlError::InvalidDataType)
    );

    compiled.execute(&stream, &[&a, &b], &[&mut dst]).unwrap();
    stream.wait().unwrap();
    let out: Vec<f32> = dst
        .into_vec::<bf16>()
        .unwrap()
        .into_iter()
        .map(f32::from)
        .collect();
    // All products and sums here are exact in bf16.
    assert_close(&out, &[58.0, 64.0, 139.0, 154.0]);
}
