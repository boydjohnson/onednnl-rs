//! Rust element types for oneDNN data types.

use onednnl_sys::dnnl_data_type_t;

mod sealed {
    pub trait Sealed {}
}

/// A Rust type with the same size, alignment and bit layout as a oneDNN data
/// type, for which every bit pattern oneDNN can write is a valid value.
///
/// | Rust | oneDNN |
/// |---|---|
/// | `f32` | `dnnl_f32` |
/// | `f64` | `dnnl_f64` |
/// | `i32` | `dnnl_s32` |
/// | `i8` | `dnnl_s8` |
/// | `u8` | `dnnl_u8` |
/// | `half::f16` | `dnnl_f16` (feature `half`) |
/// | `half::bf16` | `dnnl_bf16` (feature `half`) |
///
/// Sealed: buffers of these types are handed to oneDNN to read and write.
pub trait Element: sealed::Sealed + Copy + Default + 'static {
    /// The matching oneDNN data type.
    const DATA_TYPE: dnnl_data_type_t::Type;
}

macro_rules! element {
    ($($(#[$attr:meta])* $ty:ty => $data_type:ident),* $(,)?) => {
        $(
            $(#[$attr])*
            impl sealed::Sealed for $ty {}

            $(#[$attr])*
            impl Element for $ty {
                const DATA_TYPE: dnnl_data_type_t::Type = dnnl_data_type_t::$data_type;
            }
        )*
    };
}

element! {
    f32 => dnnl_f32,
    f64 => dnnl_f64,
    i32 => dnnl_s32,
    i8 => dnnl_s8,
    u8 => dnnl_u8,
    #[cfg(feature = "half")]
    half::f16 => dnnl_f16,
    #[cfg(feature = "half")]
    half::bf16 => dnnl_bf16,
}

/// Calls `$body` with `$T` bound to the [`Element`] type for `$data_type`, or
/// evaluates `$otherwise` when no element type matches.
macro_rules! with_element_type {
    ($data_type:expr, $T:ident => $body:expr, _ => $otherwise:expr) => {{
        use onednnl_sys::dnnl_data_type_t as dt;
        match $data_type {
            dt::dnnl_f32 => {
                type $T = f32;
                $body
            }
            dt::dnnl_f64 => {
                type $T = f64;
                $body
            }
            dt::dnnl_s32 => {
                type $T = i32;
                $body
            }
            dt::dnnl_s8 => {
                type $T = i8;
                $body
            }
            dt::dnnl_u8 => {
                type $T = u8;
                $body
            }
            #[cfg(feature = "half")]
            dt::dnnl_f16 => {
                type $T = half::f16;
                $body
            }
            #[cfg(feature = "half")]
            dt::dnnl_bf16 => {
                type $T = half::bf16;
                $body
            }
            _ => $otherwise,
        }
    }};
}

pub(crate) use with_element_type;
