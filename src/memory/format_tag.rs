//! Memory format tags.
//!
//! A [`FormatTag`] names a physical memory layout, such as
//! [`FormatTag::abcd`] (plain row-major 4D) or [`FormatTag::nChw16c`] (4D
//! blocked by 16 channels). The tags are associated constants of
//! [`FormatTag`] that keep oneDNN's names without the `dnnl_` prefix. They
//! stay lower and mixed case because names like `aBcd16b` and `ABcd16b` are
//! different tags.
//!
//! Being associated constants, they can't be imported on their own. A
//! module-level `x` or `a`, once imported, would turn every binding named `x`
//! or `a` into a pattern matching the tag; `FormatTag::x` leaves those names
//! free:
//!
//! ```
//! use {
//!     onednnl::memory::{descriptor::MemoryDescriptor, format_tag::FormatTag},
//!     onednnl_sys::dnnl_data_type_t::dnnl_f32,
//! };
//!
//! let desc = MemoryDescriptor::new([3], dnnl_f32, FormatTag::x).unwrap();
//! let doubled: Vec<f32> = [1.0f32, 2.0].iter().map(|&x| x * 2.0).collect();
//! assert_eq!(doubled, [2.0, 4.0]);
//!
//! let name = match FormatTag::nchw {
//!     FormatTag::abcd => "plain 4D", // nchw is an alias of abcd
//!     _ => "other",
//! };
//! assert_eq!(name, "plain 4D");
//! # drop(desc);
//! ```
//!
//! ```compile_fail,E0432
//! use onednnl::memory::format_tag::FormatTag::x;
//! ```
//!
//! A tag doesn't carry its number of dimensions. When it doesn't fit the dims
//! it's used with, oneDNN rejects the descriptor and
//! [`MemoryDescriptor::new`](super::descriptor::MemoryDescriptor::new) returns an
//! error.

use onednnl_sys::dnnl_format_tag_t;

mod generated;

/// A oneDNN memory format tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FormatTag(dnnl_format_tag_t::Type);

impl FormatTag {
    /// Wraps a raw `dnnl_format_tag_t` value.
    pub const fn from_raw(tag: dnnl_format_tag_t::Type) -> Self {
        Self(tag)
    }

    /// The underlying `dnnl_format_tag_t` value.
    pub const fn as_raw(self) -> dnnl_format_tag_t::Type {
        self.0
    }

    /// The plain (row-major) tag for `ndims` dimensions:
    /// [`a`](FormatTag::a), [`ab`](FormatTag::ab), …,
    /// [`abcdefghijkl`](FormatTag::abcdefghijkl). `None` when `ndims` is 0 or
    /// above 12.
    pub const fn plain(ndims: usize) -> Option<Self> {
        const PLAIN: [FormatTag; 12] = [
            FormatTag::a,
            FormatTag::ab,
            FormatTag::abc,
            FormatTag::abcd,
            FormatTag::abcde,
            FormatTag::abcdef,
            FormatTag::abcdefg,
            FormatTag::abcdefgh,
            FormatTag::abcdefghi,
            FormatTag::abcdefghij,
            FormatTag::abcdefghijk,
            FormatTag::abcdefghijkl,
        ];
        if ndims == 0 || ndims > PLAIN.len() {
            None
        } else {
            Some(PLAIN[ndims - 1])
        }
    }
}

impl From<FormatTag> for dnnl_format_tag_t::Type {
    fn from(tag: FormatTag) -> Self {
        tag.0
    }
}
