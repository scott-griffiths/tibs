use crate::helpers::{
    BS, BV, BitConcat, FAST_INT_BITS, LogicalOp, any_pair_bits, bin_from_padded_bytes,
    bv_from_padded_bytes, bv_from_zeros, byte_order_name, collect_items, contains_bit,
    copy_unaligned_padded_bytes, count_bitslice, count_pair_bits, extract_masked_bytes,
    hex_from_padded_bytes, logical_op_with_aligned_bytes, logical_op_with_matching_bytes,
    mask_padding_bits, normalize_split_position, oct_from_padded_bytes, reverse_byte_groups,
    reverse_padded_bits, try_byte_buffer, try_extract_index, validate_index,
    validate_repeat_length, validate_slice,
};
use crate::mutibs::Mutibs;
use crate::tibs_::Tibs;
use bitvec::prelude::*;
use half::f16;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyInt};
use std::borrow::Cow;

// Trait used for commonality between the Tibs and Mutibs structs.
/// `split_at` positions read out of Python, before any length is applied.
pub(crate) enum SplitPositions {
    At(Vec<isize>),
    /// A single position too large to be an index. Reported at split time so
    /// the message can quote the length actually in force.
    Overflow,
}

/// Read `split_at`'s positions.
///
/// Separated from [`BitCollection::split_at_positions`] so that a `Mutibs`
/// split can do its Python work - `__index__`, walking an iterable - before
/// taking the critical section the split itself runs under. See
/// [`crate::helpers::locking`].
pub(crate) fn read_split_positions(pos: &Bound<'_, PyAny>) -> PyResult<SplitPositions> {
    match try_extract_index(pos) {
        Ok(Some(position)) => Ok(SplitPositions::At(vec![position])),
        Err(error) if error.is_instance_of::<PyOverflowError>(pos.py()) => {
            Ok(SplitPositions::Overflow)
        }
        Err(error) => Err(error),
        Ok(None) => Ok(SplitPositions::At(collect_items(pos, |item| {
            item.extract::<isize>()
        })?)),
    }
}

pub(crate) trait BitCollection: Sized + Clone {
    fn from_bv(bv: BV) -> Self;
    fn to_bitvec(&self) -> BV;
    fn as_bitslice(&self) -> &BS;
    fn get_slice_unchecked(&self, start_bit: usize, length: usize) -> Self;

    /// Borrow the storage bytes covering every live bit, together with the
    /// first live bit's offset in the first byte and the bit length.
    fn raw_data_ref(&self) -> (&[u8], usize, usize);

    fn raw_data(&self) -> (Vec<u8>, usize, usize) {
        let (bytes, offset, length) = self.raw_data_ref();
        (bytes.to_vec(), offset, length)
    }

    #[inline]
    fn all_set(&self) -> bool {
        let (bytes, offset, length) = self.raw_data_ref();
        !contains_bit(bytes, offset, length, false)
    }

    #[inline]
    fn any_set(&self) -> bool {
        let (bytes, offset, length) = self.raw_data_ref();
        contains_bit(bytes, offset, length, true)
    }

    #[inline]
    fn logical_op(&self, other: &impl BitCollection, op: LogicalOp) -> Self {
        debug_assert!(self.len() == other.len());

        let (lhs, lhs_offset, _) = self.raw_data_ref();
        let (rhs, rhs_offset, _) = other.raw_data_ref();
        let data = if lhs_offset == rhs_offset {
            logical_op_with_matching_bytes(lhs, rhs, op)
        } else {
            logical_op_with_aligned_bytes(lhs, lhs_offset, rhs, rhs_offset, self.len(), op)
        };
        let result = bv_from_padded_bytes(data, lhs_offset + self.len());
        if lhs_offset == 0 {
            Self::from_bv(result)
        } else {
            Self::from_bv(result).get_slice_unchecked(lhs_offset, self.len())
        }
    }

    /// The number of set bits in `op(self, other)`, without building it.
    fn pairwise_count(&self, other: &impl BitCollection, op: LogicalOp) -> usize {
        debug_assert!(self.len() == other.len());
        let (lhs, lhs_offset, _) = self.raw_data_ref();
        let (rhs, rhs_offset, _) = other.raw_data_ref();
        count_pair_bits(lhs, lhs_offset, rhs, rhs_offset, self.len(), op)
    }

    /// Whether `op(self, other)` has any set bit, stopping early once one is
    /// found.
    fn pairwise_any(&self, other: &impl BitCollection, op: LogicalOp) -> bool {
        debug_assert!(self.len() == other.len());
        let (lhs, lhs_offset, _) = self.raw_data_ref();
        let (rhs, rhs_offset, _) = other.raw_data_ref();
        any_pair_bits(lhs, lhs_offset, rhs, rhs_offset, self.len(), op)
    }

    /// Whether `self` and `other` hold the same bits.
    ///
    /// Goes through the raw storage, so a length that is not a whole number of
    /// bytes costs the same as one that is.
    #[inline]
    fn bits_equal(&self, other: &impl BitCollection) -> bool {
        let len = self.len();
        if len != other.len() {
            return false;
        }
        len == 0 || !self.pairwise_any(other, LogicalOp::Xor)
    }

    /// Read the bits of `self` where `mask` is set, compacted into a new
    /// bit vector of length `mask.count_ones()` (the PEXT operation). `self`
    /// and `mask` must be the same length.
    fn extract_masked(&self, mask: &impl BitCollection) -> BV {
        debug_assert!(self.len() == mask.len());
        let len = self.len();
        if len == 0 {
            return BV::new();
        }
        let ones = mask.count(true);
        extract_masked_bytes(
            &self.padded_byte_data_cow(),
            &mask.padded_byte_data_cow(),
            len,
            ones,
        )
    }

    #[inline]
    fn map_slice<R>(
        &self,
        start: Option<isize>,
        end: Option<isize>,
        f: impl FnOnce(&Self) -> PyResult<R>,
    ) -> PyResult<R> {
        if start.is_none() && end.is_none() {
            return f(self);
        }
        let (start, end) = validate_slice(self.len(), start, end)?;
        f(&self.get_slice_unchecked(start, end - start))
    }

    fn to_string(&self) -> String {
        if self.is_empty() {
            return String::new();
        }
        const MAX_BITS_TO_PRINT: usize = 10000;
        const {
            assert!(MAX_BITS_TO_PRINT.is_multiple_of(4));
        }
        if self.len() <= MAX_BITS_TO_PRINT {
            match self.to_hexadecimal() {
                Ok(hex) => format!("0x{hex}"),
                Err(_) => format!("0b{}", self.to_binary()),
            }
        } else {
            format!(
                "0x{}... # length={}",
                self.get_slice_unchecked(0, MAX_BITS_TO_PRINT)
                    .to_hexadecimal()
                    .unwrap(),
                self.len()
            )
        }
    }

    /// Whether the `n` bits of `self` starting at `skip` match `edge`.
    ///
    /// Shared by [`starts_with`](Self::starts_with) and
    /// [`ends_with`](Self::ends_with), which differ only in where they start.
    /// Comparing over the raw storage keeps an edge that is not a whole number
    /// of bytes as cheap as one that is - see [`bits_equal`](Self::bits_equal)
    /// for what the bit-slice route costs instead.
    fn edge_equal(&self, edge: &impl BitCollection, skip: usize) -> bool {
        let n = edge.len();
        debug_assert!(skip + n <= self.len());
        if n == 0 {
            return true;
        }
        let (bytes, offset, _) = self.raw_data_ref();
        let (edge_bytes, edge_offset, _) = edge.raw_data_ref();
        // `any_pair_bits` takes the byte span of the comparison from the
        // length of its first slice, so this has to be trimmed to exactly the
        // bytes holding the `n` bits, not left running to the end of `self`.
        let start = offset + skip;
        let head = start / 8;
        let head_offset = start % 8;
        let byte_len = (head_offset + n).div_ceil(8);
        !any_pair_bits(
            &bytes[head..head + byte_len],
            head_offset,
            edge_bytes,
            edge_offset,
            n,
            LogicalOp::Xor,
        )
    }

    fn starts_with(&self, prefix: impl BitCollection) -> bool {
        prefix.len() <= self.len() && self.edge_equal(&prefix, 0)
    }

    #[inline]
    fn empty() -> Self {
        Self::from_bv(BV::new())
    }

    fn ends_with(&self, suffix: impl BitCollection) -> bool {
        suffix.len() <= self.len() && self.edge_equal(&suffix, self.len() - suffix.len())
    }

    /// Returns the bool value at a given bit index.
    #[inline]
    fn get_index(&self, bit_index: isize) -> PyResult<bool> {
        let index = validate_index(bit_index, self.len())?;
        Ok(self.as_bitslice()[index])
    }

    fn get_slice_with_step(&self, start_bit: isize, end_bit: isize, step: isize) -> PyResult<Self> {
        if step == 0 {
            return Err(PyValueError::new_err(
                "Slice step cannot be zero.".to_string(),
            ));
        }
        // Note that a start_bit or end_bit of -1 means to stop at the beginning when using a negative step.
        // Otherwise they should both be positive indices.
        debug_assert!(start_bit >= -1);
        debug_assert!(end_bit >= -1);
        debug_assert!(step != 0);
        if start_bit < -1 || end_bit < -1 {
            return Err(PyValueError::new_err(
                "Indices less than -1 are not valid values.".to_string(),
            ));
        }
        if step > 0 {
            if start_bit >= end_bit {
                return Ok(BitCollection::empty());
            }
            if end_bit as usize > self.len() {
                return Err(PyValueError::new_err(
                    "Slice end goes past the end of the container.".to_string(),
                ));
            }
            Ok(Self::from_bv(
                self.as_bitslice()[start_bit as usize..end_bit as usize]
                    .iter()
                    .step_by(step as usize)
                    .collect(),
            ))
        } else {
            if start_bit <= end_bit || start_bit == -1 {
                return Ok(BitCollection::empty());
            }
            if start_bit as usize > self.len() {
                return Err(PyValueError::new_err(
                    "Slice start bit is past the end of the container.".to_string(),
                ));
            }
            // For negative step, the end_bit is inclusive, but the start_bit is exclusive.
            debug_assert!(step < 0);
            let adjusted_end_bit = (end_bit + 1) as usize;
            // A step of -1 is a plain reversal of a contiguous run, which
            // reverse_copy does over bytes. Collecting it bit by bit like the
            // other steps below costs hundreds of times more.
            if step == -1 {
                let length = start_bit as usize + 1 - adjusted_end_bit;
                return Ok(self
                    .get_slice_unchecked(adjusted_end_bit, length)
                    .reverse_copy());
            }
            Ok(Self::from_bv(
                self.as_bitslice()[adjusted_end_bit..=start_bit as usize]
                    .iter()
                    .rev()
                    .step_by(-step as usize)
                    .collect(),
            ))
        }
    }

    fn count(&self, count_ones: bool) -> usize {
        count_bitslice(self.as_bitslice(), count_ones)
    }

    #[inline]
    fn multiply(&self, n: usize) -> PyResult<Self> {
        Ok(Self::from_bv(repeat_bitcollection(self, n)?))
    }

    fn collect_chunks(&self, chunk_size: i64, count: Option<i64>) -> PyResult<Vec<Self>> {
        let (chunk_size, max_chunks) = validate_chunk_args(chunk_size, count, "list")?;
        let chunk_count = self.len().div_ceil(chunk_size).min(max_chunks);
        Ok((0..chunk_count)
            .map(|index| {
                let start = index * chunk_size;
                let take = chunk_size.min(self.len() - start);
                self.get_slice_unchecked(start, take)
            })
            .collect())
    }

    /// Split at already-read positions. Runs no Python.
    ///
    /// The positions are normalised here rather than while reading, so they are
    /// checked against the length in force at split time.
    fn split_at_positions(&self, positions: &SplitPositions) -> PyResult<Vec<Self>> {
        let len = self.len();
        let SplitPositions::At(positions) = positions else {
            return Err(PyValueError::new_err(format!(
                "Split position is out of range for length of {len}."
            )));
        };

        let mut pieces = Vec::with_capacity(positions.len() + 1);
        let mut start = 0;
        for position in positions {
            let position = normalize_split_position(*position, len)?;
            if position < start {
                return Err(PyValueError::new_err(
                    "Split positions must be in nondecreasing order.",
                ));
            }
            pieces.push(self.get_slice_unchecked(start, position - start));
            start = position;
        }
        pieces.push(self.get_slice_unchecked(start, len - start));
        Ok(pieces)
    }

    fn shift_copy(&self, n: usize, towards_start: bool) -> Self {
        if n == 0 {
            return self.clone();
        }
        let len = self.len();
        if n >= len {
            return Self::from_bv(bv_from_zeros(len));
        }

        let data = self.padded_byte_data_cow();
        let mut result = vec![0u8; data.len()];
        let byte_shift = n / 8;
        let bit_shift = n & 7;
        if bit_shift == 0 {
            if towards_start {
                result[..data.len() - byte_shift].copy_from_slice(&data[byte_shift..]);
            } else {
                result[byte_shift..].copy_from_slice(&data[..data.len() - byte_shift]);
            }
        } else if towards_start {
            let right_shift = 8 - bit_shift;
            let source = &data[byte_shift..];
            for (byte, pair) in result.iter_mut().zip(source.windows(2)) {
                *byte = pair[0] << bit_shift | pair[1] >> right_shift;
            }
            if let Some((&last, byte)) = source.last().zip(result.get_mut(source.len() - 1)) {
                *byte = last << bit_shift;
            }
        } else {
            let left_shift = 8 - bit_shift;
            let source = &data[..data.len() - byte_shift];
            let output = &mut result[byte_shift..];
            output[0] = source[0] >> bit_shift;
            for (byte, pair) in output[1..].iter_mut().zip(source.windows(2)) {
                *byte = pair[0] << left_shift | pair[1] >> bit_shift;
            }
        }
        mask_padding_bits(&mut result, len);
        Self::from_bv(bv_from_padded_bytes(result, len))
    }

    /// Return a bit reversed copy
    fn reverse_copy(&self) -> Self {
        let len = self.len();
        if len < 2 {
            return self.clone();
        }
        let mut bytes = self.to_padded_byte_data();
        reverse_padded_bits(&mut bytes, len);
        Self::from_bv(bv_from_padded_bytes(bytes, len))
    }

    fn invert_copy(&self) -> Self {
        let len = self.len();
        let mut bytes = self.to_padded_byte_data();
        bytes.iter_mut().for_each(|byte| *byte = !*byte);
        mask_padding_bits(&mut bytes, len);
        Self::from_bv(bv_from_padded_bytes(bytes, len))
    }

    /// Return a byte swapped copy
    fn byte_swap_copy(&self, byte_length: Option<i64>) -> PyResult<Self> {
        let len = self.len();
        if !len.is_multiple_of(8) {
            return Err(PyValueError::new_err(format!(
                "Bit length must be a multiple of 8 to use byte_swap (got length of {len} bits). This error can also be caused by using a byte-order modifier on non-whole byte data."
            )));
        }
        let byte_length = byte_length.unwrap_or((len as i64) / 8);
        if byte_length == 0 && len == 0 {
            return Ok(BitCollection::empty());
        }
        if byte_length <= 0 {
            return Err(PyValueError::new_err(format!(
                "Need a positive byte length for byte_swap. Received '{byte_length}'."
            )));
        }
        let self_byte_length = len / 8;
        // A byte length too large for a `usize`, possible on a 32-bit build,
        // divides only empty data, which was dealt with above.
        let fits = usize::try_from(byte_length)
            .ok()
            .filter(|&b| self_byte_length.is_multiple_of(b));
        let Some(byte_length) = fits else {
            return Err(PyValueError::new_err(format!(
                "The data to byte_swap is {self_byte_length} bytes long, but it needs to be a multiple of {byte_length} bytes."
            )));
        };

        let mut bytes = self.to_byte_data()?;
        reverse_byte_groups(&mut bytes, byte_length);
        Ok(BitCollection::from_bv(bv_from_padded_bytes(bytes, len)))
    }

    #[inline]
    fn to_binary(&self) -> String {
        bin_from_padded_bytes(&self.left_aligned_byte_data(), self.len())
    }

    #[inline]
    fn to_octal(&self) -> PyResult<String> {
        let len = self.len();
        if !len.is_multiple_of(3) {
            return Err(PyValueError::new_err(format!(
                "Cannot interpret as octal - length of {} is not a multiple of 3 bits.",
                len
            )));
        }
        Ok(self.build_oct_string())
    }

    #[inline]
    fn to_hexadecimal(&self) -> PyResult<String> {
        let len = self.len();
        if !len.is_multiple_of(4) {
            return Err(PyValueError::new_err(format!(
                "Cannot interpret as hex - length of {} is not a multiple of 4 bits.",
                len
            )));
        }
        Ok(self.build_hex_string())
    }

    #[inline]
    fn build_oct_string(&self) -> String {
        debug_assert!(self.len().is_multiple_of(3));
        oct_from_padded_bytes(&self.left_aligned_byte_data(), self.len())
    }

    #[inline]
    fn build_hex_string(&self) -> String {
        debug_assert!(self.len().is_multiple_of(4));
        hex_from_padded_bytes(&self.left_aligned_byte_data(), self.len())
    }

    /// The bits left aligned into whole bytes, borrowed when the storage
    /// already starts on a byte boundary and copied into place when it does
    /// not. The padding bits of the final byte are left as they are, so
    /// callers must only read the first `self.len()` bits.
    #[inline]
    fn left_aligned_byte_data(&self) -> Cow<'_, [u8]> {
        match self.byte_aligned_raw_data() {
            Some(bytes) => Cow::Borrowed(bytes),
            None => Cow::Owned(self.to_padded_byte_data()),
        }
    }

    #[inline]
    fn to_byte_data(&self) -> PyResult<Vec<u8>> {
        let len_bits = self.len();
        if !len_bits.is_multiple_of(8) {
            return Err(PyValueError::new_err(format!(
                "Cannot interpret as bytes - length of {len_bits} is not a multiple of 8 bits."
            )));
        }
        Ok(self.to_padded_byte_data())
    }

    #[inline]
    fn to_padded_byte_data(&self) -> Vec<u8> {
        let len_bits = self.len();
        if len_bits == 0 {
            return Vec::new();
        }

        if let Some(bytes) = self.byte_aligned_raw_data() {
            let mut out = bytes.to_vec();
            mask_padding_bits(&mut out, len_bits);
            return out;
        }
        let (bytes, bit_offset, _) = self.raw_data_ref();
        debug_assert_ne!(bit_offset, 0);
        let mut out = vec![0u8; len_bits.div_ceil(8)];
        copy_unaligned_padded_bytes(bytes, bit_offset, len_bits, &mut out);
        out
    }

    fn padded_byte_data_cow(&self) -> Cow<'_, [u8]> {
        if self.len().is_multiple_of(8)
            && let Some(bytes) = self.byte_aligned_raw_data()
        {
            Cow::Borrowed(bytes)
        } else {
            Cow::Owned(self.to_padded_byte_data())
        }
    }

    #[inline]
    fn to_py_bytes(&self, py: Python<'_>) -> PyResult<Py<PyBytes>> {
        let len_bits = self.len();
        if !len_bits.is_multiple_of(8) {
            return Err(PyValueError::new_err(format!(
                "Cannot interpret as bytes - length of {len_bits} is not a multiple of 8 bits."
            )));
        }
        self.to_padded_py_bytes(py)
    }

    #[inline]
    fn to_padded_py_bytes(&self, py: Python<'_>) -> PyResult<Py<PyBytes>> {
        if self.is_empty() {
            return Ok(PyBytes::new(py, &[]).unbind());
        }
        let len_bits = self.len();
        if len_bits.is_multiple_of(8)
            && let Some(bytes) = self.byte_aligned_raw_data()
        {
            return Ok(PyBytes::new(py, bytes).unbind());
        }
        PyBytes::new_with(py, len_bits.div_ceil(8), |out| {
            self.write_padded_bytes(out);
            Ok(())
        })
        .map(Bound::unbind)
    }

    /// Write the bits into `out`, which is `len().div_ceil(8)` bytes long,
    /// left aligned and with the padding after the last bit cleared.
    ///
    /// For a destination that already exists, such as a Python `bytes` being
    /// filled in place, where [`to_padded_byte_data`](Self::to_padded_byte_data)
    /// would build a `Vec` only for it to be copied again.
    #[inline]
    fn write_padded_bytes(&self, out: &mut [u8]) {
        let len_bits = self.len();
        debug_assert_eq!(out.len(), len_bits.div_ceil(8));
        if len_bits == 0 {
            return;
        }
        let (bytes, bit_offset, _) = self.raw_data_ref();
        if bit_offset == 0 {
            out.copy_from_slice(&bytes[..out.len()]);
            mask_padding_bits(out, len_bits);
        } else {
            copy_unaligned_padded_bytes(bytes, bit_offset, len_bits, out);
        }
    }

    #[inline]
    fn byte_aligned_raw_data(&self) -> Option<&[u8]> {
        let (bytes, bit_offset, len_bits) = self.raw_data_ref();
        if bit_offset == 0 {
            Some(&bytes[..len_bits.div_ceil(8)])
        } else {
            None
        }
    }

    /// Build a Python int from more bits than fit in a machine word.
    ///
    /// The bits are left padded to a whole number of bytes so that
    /// `int.from_bytes` can do the arithmetic. For a signed reading the pad
    /// repeats the sign bit, which is exactly the sign extension that
    /// `from_bytes(..., signed=True)` then expects.
    fn to_big_int<'py>(
        &self,
        py: Python<'py>,
        is_little_endian: bool,
        signed: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let length = self.len();
        let pad = (8 - length % 8) % 8;
        let bytes = self.to_padded_byte_data();
        let args = (PyBytes::new(py, &bytes), byte_order_name(is_little_endian));
        let int_type = py.get_type::<PyInt>();
        // `signed` is keyword-only and defaults to False, so the unsigned case
        // can skip building a kwargs dict.
        let value = if signed {
            let kwargs = PyDict::new(py);
            kwargs.set_item(intern!(py, "signed"), true)?;
            int_type.call_method(intern!(py, "from_bytes"), args, Some(&kwargs))
        } else {
            int_type.call_method1(intern!(py, "from_bytes"), args)
        }?;
        if pad == 0 {
            Ok(value)
        } else {
            // `to_padded_byte_data` leaves its dead tail bits at the low end.
            // An arithmetic shift removes them and sign-extends a signed value.
            debug_assert!(!is_little_endian);
            value.call_method1(intern!(py, "__rshift__"), (pad,))
        }
    }

    #[inline]
    fn to_uint<'py>(&self, py: Python<'py>, is_little_endian: bool) -> PyResult<Bound<'py, PyAny>> {
        let length = self.len();
        if length == 0 {
            return Err(PyValueError::new_err(
                "Cannot convert to unsigned int when bit length is zero.",
            ));
        }
        if length > FAST_INT_BITS {
            return self.to_big_int(py, is_little_endian, false);
        }
        let raw = if is_little_endian {
            self.as_bitslice().load_le::<u64>()
        } else {
            self.as_bitslice().load_be::<u64>()
        };
        raw.into_bound_py_any(py)
    }

    #[inline]
    fn to_int<'py>(&self, py: Python<'py>, is_little_endian: bool) -> PyResult<Bound<'py, PyAny>> {
        let length = self.len();
        if length == 0 {
            return Err(PyValueError::new_err(
                "Cannot convert to signed int when bit length is zero.",
            ));
        }
        if length > FAST_INT_BITS {
            return self.to_big_int(py, is_little_endian, true);
        }
        let raw = if is_little_endian {
            self.as_bitslice().load_le::<u64>()
        } else {
            self.as_bitslice().load_be::<u64>()
        };

        let shift = FAST_INT_BITS - length;
        (((raw << shift) as i64) >> shift).into_bound_py_any(py)
    }

    fn to_f64(&self, is_little_endian: bool) -> PyResult<f64> {
        let length = self.len();
        match length {
            64 => {
                let bits = if is_little_endian {
                    self.as_bitslice().load_le::<u64>()
                } else {
                    self.as_bitslice().load_be::<u64>()
                };
                Ok(f64::from_bits(bits))
            }
            32 => {
                let bits = if is_little_endian {
                    self.as_bitslice().load_le::<u32>()
                } else {
                    self.as_bitslice().load_be::<u32>()
                };
                Ok(f32::from_bits(bits) as f64)
            }
            16 => {
                let bits = if is_little_endian {
                    self.as_bitslice().load_le::<u16>()
                } else {
                    self.as_bitslice().load_be::<u16>()
                };
                Ok(f16::from_bits(bits).to_f64())
            }
            _ => Err(PyValueError::new_err(format!(
                "Unsupported float bit length '{length}'. Only 16, 32 and 64 are supported."
            ))),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.as_bitslice().is_empty()
    }

    #[inline]
    fn len(&self) -> usize {
        self.as_bitslice().len()
    }

    #[inline]
    fn get_slice(&self, start_bit: usize, length: usize) -> PyResult<Self> {
        if length == 0 {
            return Ok(BitCollection::empty());
        }
        if start_bit + length > self.len() {
            return Err(PyIndexError::new_err(
                "End bit of the slice goes past the end of the container.".to_string(),
            ));
        }
        Ok(self.get_slice_unchecked(start_bit, length))
    }
}

/// Validate the arguments shared by eager and lazy chunking APIs.
pub(crate) fn validate_chunk_args(
    chunk_size: i64,
    count: Option<i64>,
    output: &str,
) -> PyResult<(usize, usize)> {
    if chunk_size <= 0 {
        return Err(PyValueError::new_err(format!(
            "Cannot create chunk {output} - chunk_size of {chunk_size} given, but it must be > 0."
        )));
    }
    let max_chunks = match count {
        Some(count) if count < 0 => {
            return Err(PyValueError::new_err(format!(
                "Cannot create chunk {output} - count of {count} given, but it must be >= 0{}.",
                if output == "generator" {
                    " if present"
                } else {
                    ""
                }
            )));
        }
        // More chunks than a `usize` can count, possible on a 32-bit build, is
        // no limit at all, rather than the count with its top bits dropped.
        Some(count) => usize::try_from(count).unwrap_or(usize::MAX),
        None => usize::MAX,
    };
    Ok((chunk_size as usize, max_chunks))
}

/// `count` copies of `bits`, laid end to end.
///
/// The first copy comes from the collection; subsequent copies grow by
/// duplicating the completed prefix, so small patterns do not pay per-copy
/// dispatch.
pub(crate) fn repeat_bitcollection(bits: &impl BitCollection, count: usize) -> PyResult<BV> {
    let len = bits.len();
    if count == 0 || len == 0 {
        return Ok(BV::new());
    }
    let total = validate_repeat_length(len, count)?;
    // A total asked for by number, so its space is reserved fallibly.
    let mut out = BitConcat::with_buffer(try_byte_buffer(total)?);
    let (bytes, offset, _) = bits.raw_data_ref();
    out.push_repeated_run(bytes, offset, len, count);
    Ok(out.into_bitvec())
}

/// Append every bit of `bits` to `out`, borrowing its raw storage.
pub(crate) fn push_collection_run(out: &mut BitConcat, bits: &impl BitCollection) {
    let (bytes, offset, _) = bits.raw_data_ref();
    out.push_run(bytes, offset, bits.len());
}

pub(crate) fn concatenate_bitcollections(
    left: &impl BitCollection,
    right: &impl BitCollection,
) -> BV {
    let mut out = BitConcat::with_bit_capacity(left.len() + right.len());
    push_collection_run(&mut out, left);
    push_collection_run(&mut out, right);
    out.into_bitvec()
}

impl BitCollection for Tibs {
    #[inline]
    fn from_bv(bv: BV) -> Self {
        Tibs::from_bv(bv)
    }

    #[inline]
    fn to_bitvec(&self) -> BV {
        Tibs::to_bitvec(self)
    }

    #[inline]
    fn as_bitslice(&self) -> &BS {
        Tibs::as_bitslice(self)
    }

    #[inline]
    fn len(&self) -> usize {
        Tibs::stored_length(self)
    }

    #[inline]
    fn is_empty(&self) -> bool {
        Tibs::stored_length(self) == 0
    }

    #[inline]
    fn get_slice_unchecked(&self, start_bit: usize, length: usize) -> Self {
        Tibs::get_slice_unchecked(self, start_bit, length)
    }

    #[inline]
    fn raw_data_ref(&self) -> (&[u8], usize, usize) {
        Tibs::raw_data_ref(self)
    }
}

impl BitCollection for Mutibs {
    fn from_bv(bv: BV) -> Self {
        Mutibs::from_bv(bv)
    }

    #[inline]
    fn to_bitvec(&self) -> BV {
        Mutibs::to_bitvec(self)
    }

    #[inline]
    fn as_bitslice(&self) -> &BS {
        Mutibs::as_bitslice(self)
    }

    #[inline]
    fn get_slice_unchecked(&self, start_bit: usize, length: usize) -> Self {
        Self::from_bv(Mutibs::copied_range(self, start_bit, length))
    }

    #[inline]
    fn raw_data_ref(&self) -> (&[u8], usize, usize) {
        (
            self.data.as_raw_slice(),
            self.storage_head_offset(),
            self.len(),
        )
    }
}

// Only Tibs needs a PartialEq impl, for View::__eq__ comparing its source.
// The Python-level `==` on Tibs and Mutibs goes through their __eq__ methods,
// which reach the same comparison directly.
impl PartialEq for Tibs {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.bits_equal(other)
    }
}
