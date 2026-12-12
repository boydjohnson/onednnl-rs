//! Strings passed to the graph op API must not panic: an interior NUL byte
//! cannot cross into C, so it is reported as `DnnlError::InvalidArguments`.

use onednnl::{
    error::DnnlError,
    graph::{
        op::OneDNNGraphOp,
        ops_builders::{avg_pool::AvgPoolSpec, AvgPoolOpBuilder},
        spec::AttrValue,
    },
};

#[test]
fn test_op_name_with_nul_is_an_error() {
    let result = OneDNNGraphOp::new(0, OneDNNGraphOp::ABS, "ab\0s");
    assert!(matches!(result, Err(DnnlError::InvalidArguments)));
}

#[test]
fn test_builder_name_with_nul_is_an_error() {
    let result = AvgPoolOpBuilder::new(0).build("avg\0pool");
    assert!(matches!(result, Err(DnnlError::InvalidArguments)));
}

#[test]
fn test_string_attr_with_nul_is_an_error() {
    let mut op = OneDNNGraphOp::new(0, OneDNNGraphOp::AVG_POOL, "avg_pool").unwrap();

    let result = op.set_attribute(
        &AvgPoolSpec::DATA_FORMAT,
        &AttrValue::Str("NC\0X".to_string()),
    );
    assert_eq!(result, Err(DnnlError::InvalidArguments));

    // The same attribute without the NUL is accepted.
    let result = op.set_attribute(
        &AvgPoolSpec::DATA_FORMAT,
        &AttrValue::Str("NCX".to_string()),
    );
    assert_eq!(result, Ok(()));
}

#[test]
fn test_builder_string_attr_with_nul_is_an_error() {
    let result = AvgPoolOpBuilder::new(0)
        .with_extra_attr(AvgPoolSpec::DATA_FORMAT, "NC\0X".to_string())
        .build("avg_pool");
    assert!(matches!(result, Err(DnnlError::InvalidArguments)));
}
