use super::bits::{BS, BV, BitAccumulator};
use bitvec::prelude::*;
use half::{bf16, f16};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyInt};
use pyo3::{PyErr, ffi, intern};

/// Integers up to this many bits are converted through `u64` / `i64`, which is
/// a single C API call in each direction. Longer ones go through
/// `int.to_bytes` and `int.from_bytes`, which has no length limit but costs a
/// Python method call. There's no upper bound on the length either way.
pub(crate) const FAST_INT_BITS: usize = 64;

/// The `byteorder` argument shared by `int.to_bytes` and `int.from_bytes`.
pub(crate) fn byte_order_name(is_little_endian: bool) -> &'static str {
    if is_little_endian { "little" } else { "big" }
}

fn range_error(value: &Bound<'_, PyAny>, length: usize, signed: bool) -> PyErr {
    let signed_text = if signed { " signed" } else { "" };
    // A value with more than a few thousand digits can't be rendered at all,
    // because of CPython's integer to string conversion limit. Such a value is
    // certainly too big for the field, so report the field on its own.
    match value.str() {
        Ok(shown) => PyValueError::new_err(format!(
            "Value {shown} does not fit in {length}{signed_text} bits."
        )),
        Err(_) => {
            PyValueError::new_err(format!("Value does not fit in {length}{signed_text} bits."))
        }
    }
}

fn zero_length_error(signed: bool) -> PyErr {
    let kind = if signed { "signed" } else { "unsigned" };
    PyValueError::new_err(format!(
        "Bit length for {kind} int must be at least 1. Received 0."
    ))
}

/// Apply `__index__`, so that anything Python accepts as an integer reaches
/// the `int.to_bytes` call below with the right type and the right error.
pub(crate) fn to_index<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if value.is_instance_of::<PyInt>() {
        return Ok(value.clone());
    }
    let py = value.py();
    // PyNumber_Index returns a new reference, or null with the error set.
    let indexed = unsafe { ffi::PyNumber_Index(value.as_ptr()) };
    if indexed.is_null() {
        return Err(PyErr::fetch(py));
    }
    unsafe { Bound::from_owned_ptr_or_err(py, indexed) }
}

/// Call `int.to_bytes` on `value`, reporting a range error against the field
/// rather than against the byte count `to_bytes` was given.
///
/// The value comes back right-aligned in `byte_length` bytes.
fn big_int_to_bytes<'py>(
    value: &Bound<'py, PyAny>,
    length: usize,
    byte_length: usize,
    is_little_endian: bool,
    signed: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let py = value.py();
    let byte_order = byte_order_name(is_little_endian);
    let args = (byte_length, byte_order);

    // `signed` is keyword-only and defaults to False, so the unsigned case can
    // skip building a kwargs dict.
    let call = if signed {
        let kwargs = PyDict::new(py);
        kwargs.set_item(intern!(py, "signed"), true)?;
        value.call_method(intern!(py, "to_bytes"), args, Some(&kwargs))
    } else {
        value.call_method1(intern!(py, "to_bytes"), args)
    };
    let bytes = match call {
        Ok(bytes) => bytes,
        Err(err) if err.is_instance_of::<PyOverflowError>(py) => {
            return Err(range_error(value, length, signed));
        }
        Err(err) => return Err(err),
    };
    bytes.cast_into::<PyBytes>().map_err(PyErr::from)
}

/// Convert an integer of any size through `int.to_bytes`.
///
/// The bytes come back with the value right-aligned in `length.div_ceil(8)`
/// bytes, so for a length that isn't a whole number of bytes the leading pad
/// bits have to be checked before they're dropped: `to_bytes` only knows
/// whether the value fitted in the bytes, not whether it fitted in the field.
fn bv_from_big_int(
    value: &Bound<'_, PyAny>,
    length: usize,
    is_little_endian: bool,
    signed: bool,
) -> PyResult<BV> {
    let value = to_index(value)?;
    let byte_length = length.div_ceil(8);
    let bytes = big_int_to_bytes(&value, length, byte_length, is_little_endian, signed)?;
    let bits = BS::from_slice(bytes.as_bytes());

    // A little-endian byte order is only allowed for whole-byte lengths, so
    // there are never any pad bits to trim in that case.
    let pad = byte_length * 8 - length;
    if pad == 0 {
        return Ok(bits.to_bitvec());
    }
    debug_assert!(!is_little_endian);
    let fits = if signed {
        // to_bytes sign extended into the pad, so the value only fits if the
        // field's own sign bit continues that run.
        let sign = bits[pad];
        bits[..pad].iter().all(|bit| *bit == sign)
    } else {
        bits[..pad].not_any()
    };
    if !fits {
        return Err(range_error(&value, length, signed));
    }
    Ok(bits[pad..].to_bitvec())
}

/// An integer packed into a field, in whichever form suits the field's length.
pub(crate) enum PackedInt {
    /// A field of at most [`FAST_INT_BITS`] bits, left aligned in a word as it
    /// sits in storage: the field's first bit is the word's top bit, and every
    /// bit below the field is clear. A short `Tibs` holds exactly this inline,
    /// so it can be built without the `BV` - and the heap allocation - that
    /// would only be copied out of and freed.
    Word(u64),
    Bits(BV),
}

impl PackedInt {
    pub(crate) fn into_bitvec(self, length: usize) -> BV {
        match self {
            PackedInt::Word(word) => {
                let mut bv = BV::from_vec(word.to_be_bytes()[..length.div_ceil(8)].to_vec());
                bv.truncate(length);
                bv
            }
            PackedInt::Bits(bv) => bv,
        }
    }
}

/// The left aligned word for a little-endian field of `length` bits, a whole
/// number of bytes: the low bytes of `value`, least significant first.
#[inline]
fn little_endian_word(value: u64, length: usize) -> u64 {
    debug_assert!(length.is_multiple_of(8) && length <= FAST_INT_BITS);
    (value & (u64::MAX >> (FAST_INT_BITS - length))).swap_bytes()
}

/// The left aligned word for a big-endian field of `length` bits: the low
/// `length` bits of `value`, most significant first.
#[inline]
fn big_endian_word(value: u64, length: usize) -> u64 {
    debug_assert!((1..=FAST_INT_BITS).contains(&length));
    value << (FAST_INT_BITS - length)
}

pub(crate) fn pack_uint(
    value: &Bound<'_, PyAny>,
    length: usize,
    is_little_endian: bool,
) -> PyResult<PackedInt> {
    if length == 0 {
        return Err(zero_length_error(false));
    }
    if length <= FAST_INT_BITS {
        // A failed extraction means the value is negative, too big for a u64,
        // or not an integer at all. All three are handled properly by the
        // general path below, which reports them against the field length.
        if let Ok(value) = value.extract::<u64>() {
            if length < FAST_INT_BITS && value >= (1u64 << length) {
                return Err(PyValueError::new_err(format!(
                    "Value {value} does not fit in {length} bits."
                )));
            }
            return Ok(PackedInt::Word(if is_little_endian {
                little_endian_word(value, length)
            } else {
                big_endian_word(value, length)
            }));
        }
    }
    bv_from_big_int(value, length, is_little_endian, false).map(PackedInt::Bits)
}

#[inline]
pub(crate) fn bv_from_uint(
    value: &Bound<'_, PyAny>,
    length: usize,
    is_little_endian: bool,
) -> PyResult<BV> {
    Ok(pack_uint(value, length, is_little_endian)?.into_bitvec(length))
}

pub(crate) fn pack_int(
    value: &Bound<'_, PyAny>,
    length: usize,
    is_little_endian: bool,
) -> PyResult<PackedInt> {
    if length == 0 {
        return Err(zero_length_error(true));
    }
    if length <= FAST_INT_BITS
        && let Ok(value) = value.extract::<i64>()
    {
        if length < FAST_INT_BITS {
            let min_val = -(1i64 << (length - 1));
            let max_val = (1i64 << (length - 1)) - 1;
            if value < min_val || value > max_val {
                return Err(PyValueError::new_err(format!(
                    "Value {value} does not fit in {length} signed bits."
                )));
            }
        }
        // Two's complement, so the field is the low bits of the same word.
        let bits = value as u64;
        return Ok(PackedInt::Word(if is_little_endian {
            little_endian_word(bits, length)
        } else {
            big_endian_word(bits, length)
        }));
    }
    bv_from_big_int(value, length, is_little_endian, true).map(PackedInt::Bits)
}

#[inline]
pub(crate) fn bv_from_int(
    value: &Bound<'_, PyAny>,
    length: usize,
    is_little_endian: bool,
) -> PyResult<BV> {
    Ok(pack_int(value, length, is_little_endian)?.into_bitvec(length))
}

/// Append `value` to `out` as the `byte_length` bytes of a byte-aligned int
/// dtype.
///
/// This is the bulk counterpart of [`bv_from_uint`] and [`bv_from_int`]. Those
/// return a fresh `BitVec` per value, which the caller then has to append a
/// bit at a time; packing a whole number of bytes at a known offset lets the
/// bytes be written straight into the output buffer instead. Errors are
/// reported exactly as the single-value functions report them.
pub(crate) fn push_int_bytes(
    out: &mut Vec<u8>,
    value: &Bound<'_, PyAny>,
    byte_length: usize,
    is_little_endian: bool,
    signed: bool,
) -> PyResult<()> {
    debug_assert!(byte_length > 0);
    let length = byte_length * 8;
    if byte_length <= FAST_INT_BITS / 8 {
        // As in `bv_from_uint`, a failed extraction drops through to the
        // general path, which reports the reason against the field length.
        let raw = if signed {
            value.extract::<i64>().ok().and_then(|value| {
                let fits = length == FAST_INT_BITS || {
                    let limit = 1i64 << (length - 1);
                    value >= -limit && value < limit
                };
                if fits { Some(value as u64) } else { None }
            })
        } else if length < FAST_INT_BITS {
            // Extracting as `i64` is the cheaper of the two conversions: it
            // goes straight to `PyLong_AsLong`, where `u64` first has to ask
            // the object whether it is an int, which under the limited ABI is
            // a C API call of its own. A field of fewer than 64 bits has no
            // use for the wider type: a negative value, or one too big for an
            // `i64`, drops through to the general path exactly as before.
            value.extract::<i64>().ok().and_then(|value| {
                let raw = value as u64;
                if value >= 0 && raw < (1u64 << length) {
                    Some(raw)
                } else {
                    None
                }
            })
        } else {
            value.extract::<u64>().ok()
        };
        if let Some(raw) = raw {
            if is_little_endian {
                out.extend_from_slice(&raw.to_le_bytes()[..byte_length]);
            } else {
                out.extend_from_slice(&raw.to_be_bytes()[8 - byte_length..]);
            }
            return Ok(());
        }
        // Out of range, or something that only becomes an integer through
        // `__index__`. Both fall through to the general path below, which
        // handles the second case and raises the same overflow error as the
        // single-value functions for the first.
    }
    let value = to_index(value)?;
    let bytes = big_int_to_bytes(&value, length, byte_length, is_little_endian, signed)?;
    out.extend_from_slice(bytes.as_bytes());
    Ok(())
}

/// Append `value` to `out` as the `length` bits of an int dtype, for a length
/// that isn't a whole number of bytes.
///
/// The bit-level counterpart of [`push_int_bytes`], for the same reason: the
/// single-value functions each allocate a `BitVec` that the caller then has to
/// append a bit at a time. A length that isn't a whole number of bytes is
/// necessarily big-endian, since the other byte orders are rejected when the
/// dtype is built, so there's no byte order to thread through here. Errors are
/// reported exactly as the single-value functions report them.
pub(crate) fn push_int_bits(
    out: &mut BitAccumulator,
    value: &Bound<'_, PyAny>,
    length: usize,
    signed: bool,
) -> PyResult<()> {
    debug_assert!(length > 0);
    debug_assert!(
        !length.is_multiple_of(8),
        "a whole-byte field packs bytewise"
    );
    // A field that fits in a `u64` is shifted into place directly. The bound is
    // strict because a length that isn't a whole number of bytes is never 64,
    // which keeps the mask below from overflowing.
    if length < FAST_INT_BITS {
        // As in `push_int_bytes`, a failed extraction or an out-of-range value
        // drops through to the general path, which reports the reason against
        // the field length.
        let mask = (1u64 << length) - 1;
        let raw = if signed {
            value.extract::<i64>().ok().and_then(|value| {
                let limit = 1i64 << (length - 1);
                let fits = value >= -limit && value < limit;
                if fits {
                    Some(value as u64 & mask)
                } else {
                    None
                }
            })
        } else {
            // As in `push_int_bytes`, an `i64` extraction is the cheaper one
            // and a field of fewer than 64 bits never needs more.
            value.extract::<i64>().ok().and_then(|value| {
                let raw = value as u64;
                if value >= 0 && raw <= mask {
                    Some(raw)
                } else {
                    None
                }
            })
        };
        if let Some(raw) = raw {
            out.push_wide(raw, length);
            return Ok(());
        }
    }
    let bv = if signed {
        bv_from_int(value, length, false)?
    } else {
        bv_from_uint(value, length, false)?
    };
    out.push_bits(&bv);
    Ok(())
}

/// Round `value` to an `f32` using round-to-odd: when the result is inexact,
/// its last significand bit is set.
///
/// `half`'s `f16::from_f64` and `bf16::from_f64` don't round correctly on
/// every machine: a value just above or below a tie can land on the wrong
/// side. On x86 with F16C the f64 is rounded to `f32` and then rounded again,
/// and the software path, used for `bf16` everywhere and for `f16` without
/// hardware support, drops the low 32 bits of the f64 before rounding.
/// Rounding to odd in a format with at least two more significand bits than
/// the target (24 against 11 and 8) keeps enough information for the second
/// rounding to give the same result as one direct, correctly rounded
/// conversion.
///
/// This is truncation towards zero with the last bit set when anything was
/// lost. It is written without branches because the branches are taken about
/// half the time on real data, and the mispredictions made packing many
/// values more than twice as slow. A finite value too large for an `f32`
/// becomes `f32::MAX`, which still rounds to infinity in both targets, and
/// signed zeros keep their sign.
#[inline]
fn f64_to_f32_round_to_odd(value: f64) -> f32 {
    let nearest = value as f32;
    let back = f64::from(nearest);
    // Rounding to nearest only moves away from zero when it was inexact, and
    // then `nearest` is non-zero, so stepping its magnitude down can't wrap.
    let rounded_away = u32::from(back.abs() > value.abs());
    let inexact = u32::from(back != value && !value.is_nan());
    f32::from_bits((nearest.to_bits() - rounded_away) | inexact)
}

/// `value` rounded to the nearest `f16`, ties to even.
pub(crate) fn f16_from_f64(value: f64) -> f16 {
    f16::from_f32(f64_to_f32_round_to_odd(value))
}

/// `value` rounded to the nearest `bf16`, ties to even.
pub(crate) fn bf16_from_f64(value: f64) -> bf16 {
    bf16::from_f32(f64_to_f32_round_to_odd(value))
}

/// Append `value` to `out` as the `byte_length` bytes of a validated float
/// dtype. The byte-wise counterpart of [`bv_from_f64`].
pub(crate) fn push_f64_bytes(
    out: &mut Vec<u8>,
    value: f64,
    byte_length: usize,
    is_little_endian: bool,
) {
    macro_rules! push {
        ($bits:expr) => {{
            let bits = $bits;
            if is_little_endian {
                out.extend_from_slice(&bits.to_le_bytes());
            } else {
                out.extend_from_slice(&bits.to_be_bytes());
            }
        }};
    }
    match byte_length {
        8 => push!(value.to_bits()),
        4 => push!((value as f32).to_bits()),
        2 => push!(f16_from_f64(value).to_bits()),
        _ => unreachable!("validated float dtypes are 2, 4 or 8 bytes"),
    }
}

/// Append `value` to `out` as the two bytes of a `bf16` dtype.
///
/// The bfloat16 counterpart of [`push_f64_bytes`], kept separate rather than
/// added as a fourth arm there: that function dispatches on a byte length,
/// which cannot tell `f16` from `bf16`, and its match sits in the hot pack
/// loop for every float dtype.
pub(crate) fn push_bf16_bytes(out: &mut Vec<u8>, value: f64, is_little_endian: bool) {
    let bits = bf16_from_f64(value).to_bits();
    if is_little_endian {
        out.extend_from_slice(&bits.to_le_bytes());
    } else {
        out.extend_from_slice(&bits.to_be_bytes());
    }
}

/// The bfloat16 counterpart of [`bv_from_f64`], separate for the same reason
/// as [`push_bf16_bytes`]. The length is always 16, since `Dtype` rejects any
/// other length for the kind when it is built.
pub(crate) fn bv_from_bf16(value: f64, is_little_endian: bool) -> BV {
    let bits = bf16_from_f64(value).to_bits();
    let mut bv = BV::repeat(false, 16);
    if is_little_endian {
        bv.store_le(bits);
    } else {
        bv.store_be(bits);
    }
    bv
}

fn unsupported_float_length(length: usize) -> PyErr {
    PyValueError::new_err(format!(
        "Unsupported float bit length '{length}'. Only 16, 32 and 64 are supported."
    ))
}

pub(crate) fn bv_from_f64(value: f64, length: usize, is_little_endian: bool) -> PyResult<BV> {
    let bv = match length {
        64 => {
            let mut bv = BV::repeat(false, 64);
            if is_little_endian {
                bv.store_le(value.to_bits());
            } else {
                bv.store_be(value.to_bits());
            }
            bv
        }
        32 => {
            let value_f32 = value as f32;
            let mut bv = BV::repeat(false, 32);
            if is_little_endian {
                bv.store_le(value_f32.to_bits());
            } else {
                bv.store_be(value_f32.to_bits());
            }
            bv
        }
        16 => {
            let value_f16 = f16_from_f64(value);
            let mut bv = BV::repeat(false, 16);
            if is_little_endian {
                bv.store_le(value_f16.to_bits());
            } else {
                bv.store_be(value_f16.to_bits());
            }
            bv
        }
        _ => return Err(unsupported_float_length(length)),
    };
    Ok(bv)
}
