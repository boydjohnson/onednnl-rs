//! Allocation checks for memory descriptor queries, in their own test binary
//! so the counting allocator sees only this test.

use {
    onednnl::memory::descriptor::{new_plain_descriptor, DimsQuery},
    onednnl_sys::dnnl_data_type_t::dnnl_f32,
    std::{
        alloc::{GlobalAlloc, Layout, System},
        sync::atomic::{AtomicIsize, Ordering},
    },
};

struct Counting;

static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE_BYTES.fetch_add(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[test]
fn test_dims_query_does_not_leak() {
    let md = new_plain_descriptor([2, 3, 4, 5], dnnl_f32).unwrap();
    // Warm up anything allocated once.
    assert_eq!(md.query::<DimsQuery>(), Ok(vec![2, 3, 4, 5]));

    let before = LIVE_BYTES.load(Ordering::Relaxed);
    for _ in 0..1000 {
        assert_eq!(md.query::<DimsQuery>().unwrap().len(), 4);
    }
    let after = LIVE_BYTES.load(Ordering::Relaxed);

    assert_eq!(
        after - before,
        0,
        "DimsQuery leaked {} bytes",
        after - before
    );
}
