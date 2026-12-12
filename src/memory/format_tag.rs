//! Memory format tags.
//!
//! A [`FormatTag`] names a physical memory layout, such as [`abcd`] (plain
//! row-major 4D) or [`nChw16c`] (4D blocked by 16 channels). The tag constants
//! keep oneDNN's names without the `dnnl_` prefix; they stay lower and mixed
//! case because names like `aBcd16b` and `ABcd16b` are different tags.
//!
//! A tag doesn't carry its number of dimensions. When it doesn't fit the dims
//! it's used with, oneDNN rejects the descriptor and
//! [`MemoryDescriptor::new`](super::descriptor::MemoryDescriptor::new) returns an
//! error.

use onednnl_sys::dnnl_format_tag_t;

mod generated;

pub use generated::*;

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

    /// The plain (row-major) tag for `ndims` dimensions: [`a`], [`ab`], …,
    /// [`abcdefghijkl`]. `None` when `ndims` is 0 or above 12.
    pub const fn plain(ndims: usize) -> Option<Self> {
        const PLAIN: [FormatTag; 12] = [
            a,
            ab,
            abc,
            abcd,
            abcde,
            abcdef,
            abcdefg,
            abcdefgh,
            abcdefghi,
            abcdefghij,
            abcdefghijk,
            abcdefghijkl,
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
