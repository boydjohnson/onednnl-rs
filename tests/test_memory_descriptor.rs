use {
    onednnl::{
        error::DnnlError,
        memory::{
            descriptor::{new_plain_descriptor, DimsQuery, MemoryDescriptor, NDimsQuery},
            format_tag::{self, FormatTag},
        },
    },
    onednnl_sys::{dnnl_data_type_t::dnnl_f32, dnnl_format_tag_t},
};

#[test]
fn test_tag_must_fit_number_of_dims() {
    assert!(MemoryDescriptor::new([2, 3], dnnl_f32, format_tag::ab).is_ok());
    assert!(MemoryDescriptor::new([2, 3, 4], dnnl_f32, format_tag::ab).is_err());
    assert!(MemoryDescriptor::new([2], dnnl_f32, format_tag::abcd).is_err());
}

#[test]
fn test_more_than_12_dims_is_rejected() {
    let dims = [1; 13];
    assert_eq!(
        MemoryDescriptor::new(dims, dnnl_f32, format_tag::abcdefghijkl).err(),
        Some(DnnlError::InvalidArguments)
    );
    assert_eq!(
        new_plain_descriptor(dims, dnnl_f32).err(),
        Some(DnnlError::InvalidArguments)
    );
}

#[test]
fn test_blocked_tag() {
    let md = MemoryDescriptor::new([1, 32, 4, 4], dnnl_f32, format_tag::nChw16c).unwrap();
    assert_eq!(md.query::<NDimsQuery>(), Ok(4));
    assert_eq!(md.query::<DimsQuery>(), Ok(vec![1, 32, 4, 4]));
}

#[test]
fn test_plain_descriptor_uses_plain_tag() {
    let dims = [2, 3, 4];
    let plain = new_plain_descriptor(dims, dnnl_f32).unwrap();
    let abc = MemoryDescriptor::new(dims, dnnl_f32, format_tag::abc).unwrap();
    assert_eq!(plain, abc);

    assert_eq!(
        new_plain_descriptor([], dnnl_f32).err(),
        Some(DnnlError::InvalidArguments)
    );
}

#[test]
fn test_format_tag_raw_values() {
    assert_eq!(format_tag::nchw.as_raw(), dnnl_format_tag_t::dnnl_nchw);
    assert_eq!(
        format_tag::any.as_raw(),
        dnnl_format_tag_t::dnnl_format_tag_any
    );
    assert_eq!(
        FormatTag::from_raw(dnnl_format_tag_t::dnnl_ab),
        format_tag::ab
    );
    assert_eq!(FormatTag::plain(4), Some(format_tag::abcd));
    assert_eq!(FormatTag::plain(13), None);
}
