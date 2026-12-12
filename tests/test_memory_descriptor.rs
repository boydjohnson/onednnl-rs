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

#[test]
fn test_blob_round_trip() {
    let descs = [
        new_plain_descriptor([7], dnnl_f32).unwrap(),
        new_plain_descriptor([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], dnnl_f32).unwrap(),
        // `from_raw` keeps this test independent of how the tag constants are
        // spelled.
        MemoryDescriptor::new(
            [1, 32, 4, 4],
            dnnl_f32,
            FormatTag::from_raw(dnnl_format_tag_t::dnnl_nChw16c),
        )
        .unwrap(),
    ];
    for md in descs {
        let blob = md.get_blob().unwrap();
        // SAFETY: `blob` is what `get_blob` returned, unchanged.
        let copy = unsafe { MemoryDescriptor::new_from_blob(&blob) }.unwrap();
        assert_eq!(copy, md);
        assert_eq!(copy.query::<DimsQuery>(), md.query::<DimsQuery>());
    }
}

#[test]
fn test_empty_blob_is_rejected() {
    // SAFETY: an empty blob is rejected before oneDNN reads it.
    assert_eq!(
        unsafe { MemoryDescriptor::new_from_blob(&[]) }.err(),
        Some(DnnlError::InvalidArguments)
    );
}

#[test]
fn test_dims_query_for_every_rank() {
    for ndims in 1..=12 {
        let dims: Vec<i64> = (1..=ndims).collect();
        let md = new_plain_descriptor(&dims, dnnl_f32).unwrap();
        assert_eq!(md.query::<NDimsQuery>(), Ok(ndims as i32));
        assert_eq!(md.query::<DimsQuery>(), Ok(dims));
    }
}
