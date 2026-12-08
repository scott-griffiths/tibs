#!/usr/bin/env python
import pytest
from tibs import Tibs, Mutibs, ByteOrder, Codec
import hashlib
import io
import random
import sys


def _reference_bits_from_bytes(data, offset=0, length=None):
    bit_string = "".join(f"{byte:08b}" for byte in data)
    if length is None:
        length = len(bit_string) - offset
    return bit_string[offset:offset + length]


def _reference_padded_bytes(bit_string):
    if not bit_string:
        return b""
    padding = (-len(bit_string)) % 8
    padded = bit_string + "0" * padding
    return int(padded, 2).to_bytes(len(padded) // 8, "big")


def test_from_bin():
    a = Tibs.from_bin('010')
    b = Tibs.from_string('0b010')
    c = Mutibs.from_bin('0b010')
    d = Tibs('0b010')
    assert a == b == c == d


def test_to_bin():
    a = Tibs('0b1001')
    assert a.to_bin() == '1001'
    assert a.to_mutibs().to_bin() == '1001'


def test_to_base_conversions_with_bit_range():
    for cls in (Tibs, Mutibs):
        bits = cls('0x123456')
        assert bits.to_bin(4, 12) == '00100011'
        assert bits.to_bin(start=4, end=12) == '00100011'
        assert bits.to_bin(-20, -12) == '00100011'
        assert bits.to_bin(None, 4) == '0001'
        assert bits.to_bin(20, None) == '0110'
        assert bits.bin == '000100100011010001010110'

        assert bits.to_oct(4, 16) == '1064'
        assert bits.to_oct(start=4, end=16) == '1064'
        assert bits.oct == '04432126'

        assert bits.to_hex(4, 20) == '2345'
        assert bits.to_hex(start=4, end=20) == '2345'
        assert bits.hex == '123456'

        assert bits.to_bytes(4, 20) == b'\x23\x45'
        assert bits.to_bytes(start=4, end=20) == b'\x23\x45'
        assert bits.bytes == b'\x12\x34\x56'
        assert bits.to_padded_bytes() == b'\x12\x34\x56'
        assert bits.to_padded_bytes(0, 12) == b'\x12\x30'
        assert bits.to_padded_bytes(start=0, end=12) == b'\x12\x30'


def test_to_base_conversions_with_bit_range_errors():
    for cls in (Tibs, Mutibs):
        bits = cls('0x123456')
        with pytest.raises(ValueError, match="Invalid slice positions"):
            bits.to_bin(12, 4)
        with pytest.raises(ValueError, match="Invalid slice positions"):
            bits.to_bytes(-30, 8)
        with pytest.raises(ValueError, match="Invalid slice positions"):
            bits.to_padded_bytes(-30, 8)
        with pytest.raises(ValueError, match="not a multiple of 3"):
            bits.to_oct(0, 4)
        with pytest.raises(ValueError, match="not a multiple of 4"):
            bits.to_hex(0, 6)
        with pytest.raises(ValueError, match="not a multiple of 8"):
            bits.to_bytes(0, 12)
        assert bits.to_padded_bytes(0, 12) == b'\x12\x30'


@pytest.mark.parametrize("cls", (Tibs, Mutibs))
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("", b""),
        ("0b1", b"\x80"),
        ("0b101", b"\xa0"),
        ("0b1010101", b"\xaa"),
        ("0b10101010", b"\xaa"),
        ("0b101010101", b"\xaa\x80"),
    ],
)
def test_to_padded_bytes_zero_pads_rhs(cls, source, expected):
    bits = cls(source)
    assert bits.to_padded_bytes() == expected


def test_to_padded_bytes_handles_offset_slices():
    bits = Tibs.from_bytes(b"\xff")[:5]

    assert bits.to_padded_bytes() == b"\xf8"
    with pytest.raises(ValueError, match="not a multiple of 8"):
        bits.to_bytes()


def test_from_oct():
    a = Tibs.from_oct('12')
    b = Tibs.from_string('0o12')
    c = Mutibs.from_oct('0o12')
    d = Tibs('0o12')
    assert a == b == c == d


def test_to_oct():
    a = Tibs('0b001100')
    assert a.to_oct() == '14'
    assert a.to_mutibs().to_oct() == '14'


def test_from_hex():
    a = Tibs.from_hex('A')
    b = Tibs.from_string('0xA')
    c = Mutibs.from_hex('0xA')
    d = Tibs('0xA')
    assert a == b == c == d


def test_to_hex():
    a = Tibs('0b1010')
    assert a.to_hex() == 'a'
    assert a.to_mutibs().to_hex() == 'a'


def test_rfind():
    a = Mutibs()
    a += '0b1110001110'
    b = a.rfind('0b111')
    assert b == 6


def test_mutibs_find_byte_aligned_whole_bytes():
    a = Mutibs.from_bytes(b"\x11\x22\x33\x22")
    assert a.find("0x22", byte_aligned=True) == 8
    assert a.rfind("0x22", byte_aligned=True) == 24


def test_count_large():
    a = Tibs('0b' + '1' * 72)
    b = a[:65]
    assert b.count(1) == 65


def test_from_u():
    a = Tibs.from_u(15, 8)
    assert a == Tibs('0b00001111')
    b = Mutibs.from_u(15, 8)
    assert a == b
    c = a.to_u()
    assert c == 15


def test_to_numeric_with_bit_range():
    for cls in (Tibs, Mutibs):
        bits = cls('0b11100101000')
        assert bits.to_u(3, 8) == 5
        assert bits.to_u(start=3, end=8) == 5
        assert bits.to_u(-8, -3) == 5
        assert bits.to_u(None, 4) == 14
        assert bits.to_u(3, None) == int('00101000', 2)
        assert bits.u == int('11100101000', 2)

        signed_bits = cls('0b00111000')
        assert signed_bits.to_i(2, 6) == -2
        assert signed_bits.to_i(start=2, end=6) == -2
        assert signed_bits.i == 56

        float_bits = cls.from_joined([
            cls('0b101'),
            cls.from_f(0.25, 32),
            cls('0b00'),
        ])
        assert float_bits.to_f(3, 35) == 0.25
        assert float_bits.to_f(start=3, end=35) == 0.25


def test_to_numeric_with_bit_range_errors():
    for cls in (Tibs, Mutibs):
        bits = cls('0b11100101000')
        with pytest.raises(ValueError, match="Invalid slice positions"):
            bits.to_u(8, 3)
        with pytest.raises(ValueError, match="Invalid slice positions"):
            bits.to_i(-20, 3)
        with pytest.raises(ValueError, match="Cannot convert to unsigned int"):
            bits.to_u(3, 3)
        with pytest.raises(ValueError, match="Cannot convert to signed int"):
            bits.to_i(3, 3)
        with pytest.raises(ValueError, match="Unsupported float bit length"):
            bits.to_f(0, 8)


def test_from_u_errors():
    with pytest.raises(ValueError):
        _ = Tibs.from_u(0, -1)
    with pytest.raises(ValueError):
        _ = Tibs.from_u(0, 0)
    # Windows raises a ValueError instead of an OverflowError. :shrug:
    with pytest.raises((OverflowError, ValueError)):
        _ = Tibs.from_u(-1, 5)


def test_negative_length_with_byte_endianness_reports_negative_length():
    for cls in (Tibs, Mutibs):
        for method_name, value in (
            ("from_u", 0),
            ("from_i", 0),
            ("from_f", 0.0),
        ):
            method = getattr(cls, method_name)
            with pytest.raises(ValueError, match="Negative bit length"):
                method(value, -1, ByteOrder.Big)


def test_from_i():
    a = Tibs.from_i(-9, 100)
    b = Mutibs.from_i(-9, 100)
    assert a == b
    assert len(a) == 100
    assert a.to_i() == -9
    assert b.to_i() == -9


def test_from_i_errors():
    with pytest.raises(ValueError):
        _ = Tibs.from_i(4, 2)


def test_signed_int_from_large_ints():
    # 129 bits used to be rejected; there's no upper limit on the length now.
    # See test_large_ints.py for fuller coverage.
    assert Tibs.from_i(-1, 129).all()
    a = Tibs.from_i(-1, 128)
    assert a.all()
    assert a.to_i() == -1
    assert not Tibs.from_i(0, 128).any()
    assert Tibs.from_i(17, 128).to_i() == 17
    assert Tibs.from_i(-17, 128).to_i() == -17
    assert Mutibs.from_i(-1, 129).all()
    b = Mutibs.from_i(-1, 128)
    assert b.all()
    assert b.to_i() == -1


def test_unsigned_int_from_large_ints():
    assert not Tibs.from_u(0, 129).any()
    a = Tibs.from_u(0, 128)
    assert not a.any()
    assert a.to_u() == 0
    assert Tibs.from_u((1 << 128) - 1, 128).all()
    assert Tibs.from_u(17, 128).to_u() == 17
    assert not Mutibs.from_u(0, 129).any()
    b = Mutibs.from_u(0, 128)
    assert not b.any()
    assert b.to_u() == 0
    assert Mutibs.from_u((1 << 128) - 1, 128).all()


def test_from_f():
    a = Tibs.from_f(0.25, 16)
    b = Tibs.from_f(0.25, 32)
    c = Tibs.from_f(0.25, 64)
    a2 = Mutibs.from_f(0.25, 16)
    b2 = Mutibs.from_f(0.25, 32)
    c2 = Mutibs.from_f(0.25, 64)
    assert a == a2
    assert len(a) == 16
    assert len(b) == 32
    assert len(c) == 64
    assert b == b2
    assert c == c2
    f = a.to_f()
    g = b.to_f()
    h = c.to_f()
    f2 = a2.to_f()
    g2 = b2.to_f()
    h2 = c2.to_f()
    assert f == g == h == f2 == g2 == h2 == 0.25


def test_raw_bytes_and_offset():
    a = Tibs('0xff00ff')
    raw_bytes, offset, length = a._raw_data()
    assert raw_bytes == b'\xff\x00\xff'
    assert offset == 0
    b = a[4:20]
    raw_bytes, offset, length = b._raw_data()
    assert offset == 4
    assert raw_bytes == b'\xff\x00\xff'
    assert Tibs.from_bytes(raw_bytes) & '0x0ffff0' == Tibs('0x0f00f0')


def test_buffer_protocol_round_trip():
    a = Tibs.from_bytes(b'hello world')
    mv = memoryview(a)
    assert bytes(mv) == a.to_bytes()
    assert mv.readonly is True
    assert mv.format == 'B'
    assert len(mv) == len(a.to_bytes())


def test_buffer_protocol_is_writable_false():
    a = Tibs('0xff00')
    mv = memoryview(a)
    with pytest.raises(TypeError):
        mv[0] = 0


def test_buffer_protocol_keeps_owner_alive():
    data = bytes(range(256)) * 4
    a = Tibs.from_bytes(data)
    mv = memoryview(a)
    del a
    assert bytes(mv) == data


def test_buffer_protocol_mid_byte_offset_raises():
    a = Tibs.from_bytes(b'hello')
    b = a[3:]
    with pytest.raises(BufferError):
        memoryview(b)


def test_buffer_protocol_unaligned_length_raises():
    # A byte-aligned start isn't enough: a partial final byte can't be exported
    # either, because the bits past the logical length belong to whatever the
    # storage was sliced out of.
    a = Tibs('0b101')
    with pytest.raises(BufferError):
        memoryview(a)
    assert a.to_padded_bytes() == b'\xa0'


def test_buffer_protocol_bytes_do_not_depend_on_provenance():
    # Equal values must present equal bytes, and unequal values unequal ones.
    # Exporting a partial final byte broke both directions: Tibs('0xffff')[0:4]
    # would have shown 0xff where Tibs('0b1111') showed 0xf0, and 0b1010 and
    # 0b10100 would both have shown 0xa0.
    sliced, literal = Tibs('0xffff')[0:4], Tibs('0b1111')
    assert sliced == literal
    for a in (sliced, literal, Tibs('0b1010'), Tibs('0b10100')):
        with pytest.raises(BufferError):
            memoryview(a)
    # Whole bytes are unaffected, however the Tibs was made.
    assert bytes(memoryview(Tibs('0xffff')[0:8])) == bytes(memoryview(Tibs('0xff')))


def test_buffer_protocol_simple_consumer():
    # hashlib and BytesIO.write request PyBUF_SIMPLE, which asks for no format
    # string. That is a separate branch from the memoryview() path above.
    a = Tibs.from_bytes(b'hello world')
    assert hashlib.sha256(a).hexdigest() == hashlib.sha256(b'hello world').hexdigest()
    buffer = io.BytesIO()
    buffer.write(a)
    assert buffer.getvalue() == b'hello world'


def test_buffer_protocol_repeated_export_releases_owner():
    a = Tibs.from_bytes(b'hello world')
    before = sys.getrefcount(a)
    for _ in range(1000):
        memoryview(a).release()
    for _ in range(1000):
        memoryview(a)
    assert sys.getrefcount(a) == before


def test_mutibs_raw_bytes_and_offset():
    a = Mutibs('0xff')
    b = a[4:]
    b += '0x77'
    assert b == Tibs('0xf77')
    # The offset says where the value starts within the bytes returned, and is
    # what has to be fed back to read them. Slicing a Mutibs copies rather than
    # sharing, so the copy is free to start on a byte boundary and does; only
    # Tibs, which slices by sharing storage, has to report a non-zero offset.
    raw_bytes, offset, length = b._raw_data()
    assert Tibs.from_bytes(raw_bytes, offset, length) == Tibs('0xf77')
    assert length == 12
    assert b == Tibs('0xf77')
    raw_bytes, offset, length = b.take_raw_data()
    assert Tibs.from_bytes(raw_bytes, offset, length) == Tibs('0xf77')
    assert length == 12
    assert b == Tibs()


def test_from_bytes_offsets():
    x = b'\xff\x00\xee\x11'
    a = Tibs.from_bytes(x)
    assert a == Tibs('0xff00ee11')
    b = Tibs.from_bytes(x, None, 16)
    assert b == Tibs('0xff00')
    c = Tibs.from_bytes(x, bit_offset=16)
    assert c == Tibs('0xee11')
    d = Tibs.from_bytes(x, 4, 12)
    assert d == Tibs('0xf00')
    e = Mutibs.from_bytes(x, bit_length=4, bit_offset=28)
    assert e == Tibs('0x1')
    f = Mutibs.from_bytes(x, 0, 32)
    assert f == a
    g = Mutibs.from_bytes(x, 0, 0)
    assert g == Tibs()


@pytest.mark.parametrize("cls", (Tibs, Mutibs))
def test_from_bytes_offset_length_matches_reference(cls):
    data = b"\x01\x23\x45\x67\x89\xab\xcd\xef"
    data_length = len(data) * 8
    for offset in range(0, 16):
        for length in (0, 1, 2, 7, 8, 9, 15, 16, 17, 31, data_length - offset):
            if offset + length > data_length:
                continue
            bits = cls.from_bytes(data, offset, length)
            expected = _reference_bits_from_bytes(data, offset, length)
            assert bits.to_bin() == expected
            assert bits.to_padded_bytes() == _reference_padded_bytes(expected)


def test_to_padded_bytes_unaligned_slices_match_reference():
    data = b"\x01\x23\x45\x67\x89\xab\xcd\xef"
    data_length = len(data) * 8
    bits = Tibs.from_bytes(data)
    for start in range(0, 16):
        for length in (0, 1, 2, 7, 8, 9, 15, 16, 17, 31, data_length - start):
            if start + length > data_length:
                continue
            expected_bits = _reference_bits_from_bytes(data, start, length)
            expected = _reference_padded_bytes(expected_bits)
            assert bits[start:start + length].to_padded_bytes() == expected
            assert bits.to_padded_bytes(start, start + length) == expected


def test_from_bytes_errors():
    x = b'\xff\x00\xee\x11'
    with pytest.raises(ValueError):
        _ = Tibs.from_bytes(x, bit_length=33)
    with pytest.raises(ValueError):
        _ = Tibs.from_bytes(x, None, -1)
    with pytest.raises(ValueError):
        _ = Tibs.from_bytes(x, bit_offset=-1)
    with pytest.raises(ValueError):
        _ = Tibs.from_bytes(x, bit_length=-1)
    with pytest.raises(ValueError):
        _ = Tibs.from_bytes(x, bit_offset=28, bit_length=5)


def test_bit_ops_alignments():
    a = Tibs('0x00ff00')
    b = a[4:20]
    c = a[2:18]
    assert b & c == Tibs('0b0000001111110000')

    a = Mutibs('0x00ff00')
    b = a[4:20]
    c = a[2:18]
    assert b & c == Tibs('0b0000001111110000')


def test_raw_data_bug():
    a = Mutibs.from_bytes(b'hello')
    b = a[8:]
    assert a._raw_data() == (b'hello', 0, 40)
    assert b._raw_data() == (b'ello', 0, 32)

    a = Tibs.from_bytes(b'hello')
    b = a[8:]
    assert a._raw_data() == (b'hello', 0, 40)
    assert b._raw_data() == (b'ello', 0, 32)


def test_from_bools_generator():
    bits = [1, 0, 0, 1, 0]
    generator = (y for y in bits)
    t = Tibs.from_bools(generator)
    assert list(t) == bits


def test_to_bools():
    assert Tibs().to_bools() == []
    assert Tibs('0b101').to_bools() == [True, False, True]
    assert Mutibs('0b101').to_bools() == [True, False, True]
    for length in [1, 7, 8, 9, 64, 100, 1000]:
        t = Tibs.from_random(length, seed=b'to_bools')
        assert t.to_bools() == list(t)
        assert Tibs.from_bools(t.to_bools()) == t
    t = Tibs.from_random(100, seed=b'to_bools')
    assert t.to_bools(10, 50) == list(t)[10:50]
    assert t.to_bools(-20) == list(t)[-20:]
    assert t.to_bools(end=8) == list(t)[:8]
    # Unaligned views must convert correctly too.
    assert t[3:97].to_bools() == list(t)[3:97]
    with pytest.raises(ValueError):
        t.to_bools(50, 10)


def test_find_long_needles():
    # Needles over 64 bits take a different search path.
    haystack = Tibs.from_random(2000, seed=b'long_needle')
    for needle_length in [65, 100, 128, 200]:
        for at in [0, 3, 777, 2000 - needle_length]:
            needle = haystack[at:at + needle_length]
            assert haystack.find(needle) is not None
            assert haystack.rfind(needle) is not None
            assert at in haystack.find_all(needle)
    missing = Tibs.from_ones(65)
    assert haystack.find(missing) is None
    assert haystack.rfind(missing) is None


def test_find_long_needles_low_entropy():
    # Repetitive data exercises the prefix-filter fallback to KMP.
    zeros = Tibs.from_zeros(10_000)
    needle = Tibs.from_zeros(64) + Tibs('0b1')
    assert zeros.find(needle) is None
    assert zeros.rfind(needle) is None
    haystack = zeros + Tibs('0b1')
    assert haystack.find(needle) == 10_000 - 64
    assert haystack.rfind(needle) == 10_000 - 64
    all_zeros_needle = Tibs.from_zeros(65)
    assert zeros.find(all_zeros_needle) == 0
    assert zeros.rfind(all_zeros_needle) == 10_000 - 65
    assert zeros.count(all_zeros_needle) == 10_000 - 64


def test_count_expanded():
    a = Tibs('0xaaaa')
    b = a.count([1, 0, 1])
    assert b == 7
    b = a.count([1])
    assert b == 8
    b = a.count([1, 1])
    assert b == 0
    with pytest.raises(TypeError):
        a.count([1, 2])


def test_count_with_range():
    a = Tibs('0b0011010101100')
    assert a.count(1, 2, 10) == a[2:10].count(1)
    assert a.count([1, 0], 2, 10) == a[2:10].count([1, 0])
    assert a.count(0, -5) == a[-5:].count(0)
    with pytest.raises(ValueError):
        _ = a.count(1, 8, 2)


def test_count_byte_aligned():
    t = Tibs('0x1f2e3f')
    # Byte-aligned bytes with low nibble 0xf: only the first and last bytes.
    assert t.count('0x0f', mask='0x0f', byte_aligned=True) == 2
    # A whole-byte needle uses the byte-oriented fast path.
    t = Tibs('0xabababab')
    assert t.count('0xab', byte_aligned=True) == 4
    assert t.count('0xab') == 4
    # byte_aligned on a single bit restricts to bit positions on byte boundaries.
    b = Tibs('0b1000_0001_1000_0000')
    assert b.count(1) == 3
    assert b.count(1, byte_aligned=True) == 2


def test_count_byte_aligned_matches_find_all():
    # count must agree with len(find_all) across needle lengths, ranges,
    # alignment and masks, since it shares the same search dispatch.
    haystack = Tibs.from_random(20011, seed=b'count-fastpath')
    needles = ['0b0', '0b1', '0xa', '0xabc', '0xabcd', '0b101',
               Tibs.from_random(17, seed=b'n1'),
               Tibs.from_random(64, seed=b'n2'),
               Tibs.from_random(129, seed=b'n3')]
    for needle in needles:
        for byte_aligned in (False, True):
            for start, end in [(None, None), (3, 19997), (5, 12345)]:
                expected = len(haystack.find_all(
                    needle, start=start, end=end, byte_aligned=byte_aligned))
                assert haystack.count(
                    needle, start=start, end=end, byte_aligned=byte_aligned) == expected
    # And with a mask, against the masked find_all.
    for needle, mask in [('0x0f', '0x0f'), ('0xabcd', '0xf0f0')]:
        for byte_aligned in (False, True):
            expected = len(haystack.find_all(
                needle, mask=mask, byte_aligned=byte_aligned))
            assert haystack.count(
                needle, mask=mask, byte_aligned=byte_aligned) == expected


def test_tibs_with_set_returns_new_instance():
    a = Tibs('0b0000')
    b = a.with_set([0, -1])
    assert a == Tibs('0b0000')
    assert b == Tibs('0b1001')
    assert isinstance(b, Tibs)


def test_tibs_unwith_set_returns_new_instance():
    a = Tibs('0b1111')
    b = a.with_unset(range(2))
    assert a == Tibs('0b1111')
    assert b == Tibs('0b0011')


def test_tibs_inverted_returns_new_instance():
    a = Tibs('0b1010')
    b = a.inverted([0, -1])
    assert a == Tibs('0b1010')
    assert b == Tibs('0b0011')


def test_tibs_inserted_returns_new_instance():
    a = Tibs('0b1010')
    b = a.inserted(2, '0b11')
    assert a == Tibs('0b1010')
    assert b == Tibs('0b101110')


def test_tibs_replaced_returns_new_instance():
    a = Tibs('0b10101010')
    b = a.replaced('0b10', '0b11', count=2)
    assert a == Tibs('0b10101010')
    assert b == Tibs('0b11111010')


def test_tibs_rotated_left_returns_new_instance():
    a = Tibs('0b1010')
    b = a.rotated_left(1)
    assert a == Tibs('0b1010')
    assert b == Tibs('0b0101')
    assert isinstance(b, Tibs)


def test_tibs_rotated_right_with_slice():
    a = Tibs('0b10101100')
    b = a.rotated_right(2, start=2, end=6)
    assert a == Tibs('0b10101100')
    assert b == Tibs('0b10111000')


def test_start_and_ends_with():
    a = Tibs.from_bytes(b'xyz')
    assert a.starts_with(b'x')
    assert a.ends_with(b'z')

    b = Mutibs.from_bytes(b'abcde')
    assert b.starts_with(b'a')
    assert b.ends_with(b'e')


def test_special_method_creation_fails():
    m = Tibs('0xff')
    with pytest.raises(ValueError):
        _ = m + 'percy'
    with pytest.raises(ValueError):
        _ = 'percy' + m
    with pytest.raises(ValueError):
        _ = m & 'percy'
    with pytest.raises(ValueError):
        _ = m | 'percy'
    with pytest.raises(ValueError):
        _ = m ^ 'percy'


def test_rfind_all_iter():
    t = Mutibs.from_zeros(100)
    t.set([4, 8, 14, 99])
    a = t.to_tibs().rfind_all_iter([1])
    assert list(a) == [99, 14, 8, 4]
    a = t.to_tibs().rfind_all_iter([1, 0])
    assert list(a) == [14, 8, 4]


def test_endianness_i():
    t1 = Tibs.from_i(3, 16, ByteOrder.Big)
    assert t1.bin == '0000000000000011'
    t2 = Tibs.from_i(3, 16, ByteOrder.Little)
    assert t2.bin == '0000001100000000'
    assert t1.to_i() == 3
    assert t1.be.i == 3
    assert t2.le.i == 3
    assert t2.to_i() == 3 << 8

def test_endianness_u():
    t1 = Tibs.from_u(10001, 32)
    t2 = Tibs.from_u(10001, 32, ByteOrder.Big)
    t3 = Tibs.from_u(10001, 32, ByteOrder.Little)
    assert t1 == t2
    assert t1 != t3
    assert t2.to_u() == 10001
    assert t3.to_u() != 10001
    assert t3.le.to_u() == 10001
    with pytest.raises(ValueError):
        _ = Tibs.from_u(999, 31, ByteOrder.Big)
    with pytest.raises(ValueError):
        _ = Tibs('0x123').be.u


@pytest.mark.parametrize("cls", [Tibs, Mutibs])
def test_amounts_too_large_for_32_bits_are_not_truncated(cls):
    # On a 32-bit build these used to lose their top 32 bits, so that
    # 2**32 + 1 acted as 1 and 2**32 as 0.
    t = cls("0b1011")
    big = 2**32 + 1
    assert list(t.chunks(1, count=2**32)) == list(t.chunks(1))
    if cls is Tibs:
        assert list(t.chunks_iter(1, count=2**32)) == list(t.chunks(1))
        assert list(t.rchunks_iter(1, count=2**32)) == list(t.chunks(1))[::-1]
    assert (t << 2**32) == Tibs("0b0000")
    assert (t >> 2**32) == Tibs("0b0000")
    assert t.rotated_left(big) == t.rotated_left(big % 4)
    assert t.rotated_right(big) == t.rotated_right(big % 4)
    with pytest.raises(ValueError, match="multiple of"):
        cls("0x0102").byte_swapped(2**32 + 2)


def test_rchunks():
    t = Tibs('0b111')
    for i in range(5):
        t += Tibs.from_u(i, 7)
    c = list(t.rchunks_iter(7))
    assert c[-1] == Tibs('0b111')
    for i in range(5):
        assert c[i].to_u() == 4 - i
        assert len(c[i]) == 7


def test_rchunks_remainder_and_count():
    t = Tibs('0b1010110010')

    # Reverse chunks are yielded from the end of the bitstring.
    all_chunks = list(t.rchunks_iter(4))
    assert [chunk.bin for chunk in all_chunks] == ['0010', '1011', '10']

    # count limits the number of yielded chunks, even in reverse mode.
    limited_chunks = list(t.rchunks_iter(4, count=2))
    assert [chunk.bin for chunk in limited_chunks] == ['0010', '1011']


def test_split_at_single_position():
    t = Tibs('0b101100')

    pieces = t.split_at(3)

    assert pieces == (Tibs('0b101'), Tibs('0b100'))
    assert isinstance(pieces, tuple)
    assert all(isinstance(piece, Tibs) for piece in pieces)


def test_split_at_multiple_positions():
    t = Tibs('0b101100')

    assert t.split_at([2, 5]) == (
        Tibs('0b10'),
        Tibs('0b110'),
        Tibs('0b0'),
    )
    assert t.split_at((0, 2, 2, len(t))) == (
        Tibs(),
        Tibs('0b10'),
        Tibs(),
        Tibs('0b1100'),
        Tibs(),
    )
    assert t.split_at([]) == (t,)
    assert Tibs().split_at(0) == (Tibs(), Tibs())
    assert Tibs().split_at([]) == (Tibs(),)


def test_split_at_negative_positions():
    t = Tibs('0b101100')

    assert t.split_at([2, -1]) == (
        Tibs('0b10'),
        Tibs('0b110'),
        Tibs('0b0'),
    )
    assert t.split_at(-len(t)) == (Tibs(), t)


def test_split_at_errors():
    t = Tibs('0b101100')

    with pytest.raises(ValueError, match="out of range"):
        _ = t.split_at(len(t) + 1)
    with pytest.raises(ValueError, match="out of range"):
        _ = t.split_at(-len(t) - 1)
    with pytest.raises(ValueError, match="nondecreasing"):
        _ = t.split_at([4, 3])


def encode_long_int(u: int) -> Tibs:
    if u <= 127:
        return [0] + Tibs.from_u(u, 7)
    # Work out how many bits long it is
    t = Tibs.from_u(u, 64)
    t = t[t.find([1]):]
    # For each non-final chunk of 7, we want a continuation bit and then the data
    chunks = list(t.rchunks_iter(7))[::-1]
    if len(chunks[0]) < 7:
        chunks[0] = [0]*(7 - len(chunks[0])) + chunks[0]
    m = Mutibs()
    for chunk in chunks[:-1]:
        m += [1] + chunk  # With continuation bit
    m += [0] + chunks[-1]
    assert len(m) % 8 == 0
    return m.take_tibs()


def decode_to_long_int(t: Tibs) -> int:
    assert len(t) > 0 and len(t) % 8 == 0
    if len(t) == 8:
        assert t[0] == 0
        return t[1:].to_u()
    m = Mutibs()
    for byte in t.chunks(8):
        m += byte[1:]
        if byte[0] == 0:
            break
    return m.to_u()


def test_encoding_ints():
    lengths = [0, 1, 2, 3, 14, 55, 101, 1022, 1023123, 12312451251, 86987698138715283]
    for u in lengths:
        t = encode_long_int(u)
        u2 = decode_to_long_int(t)
        assert u == u2


def encode_tibs(t: Tibs) -> bytes:
    n = len(t)

    # Single-byte form: bit0=1, then prefix-coded length/data for 0..6 bits.
    if n <= 6:
        if n == 6:
            e = Mutibs.from_joined([[1, 1], t])
        elif n == 5:
            e = Mutibs.from_joined([[1, 0, 1], t])
        elif n == 4:
            e = Mutibs.from_joined([[1, 0, 0, 1], t])
        elif n == 3:
            e = Mutibs.from_joined([[1, 0, 0, 0, 1], t])
        elif n == 2:
            e = Mutibs.from_joined([[1, 0, 0, 0, 0, 1], t])
        elif n == 1:
            e = Mutibs.from_joined([[1, 0, 0, 0, 0, 0, 1], t])
        else:
            e = Mutibs([1, 0, 0, 0, 0, 0, 0, 1])
        assert len(e) == 8
        return e.to_bytes()

    # Short form: bit0=0, bit1=1, bit2..bit4 = byte_length_minus_1, bit5..bit7 = bit_padding.
    if n <= 64:
        byte_length = (n + 7) // 8
        bit_padding = byte_length * 8 - n
        header = Mutibs.from_joined([
            [0, 1],
            Tibs.from_u(byte_length - 1, 3),
            Tibs.from_u(bit_padding, 3),
        ])
        e = Mutibs.from_joined([header, t])
        if bit_padding:
            e += [0] * bit_padding
        return e.to_bytes()

    # Long form: bit0=0, bit1=0, codec=000(raw), bit_padding(3).
    byte_length = (n + 7) // 8
    bit_padding = byte_length * 8 - n
    header = Mutibs.from_joined([[0, 0, 0, 0, 0], Tibs.from_u(bit_padding, 3)])
    var_length = encode_long_int(byte_length)
    e = Mutibs.from_joined([header, var_length, t])
    if bit_padding:
        e += [0] * bit_padding
    assert len(e) % 8 == 0
    return e.to_bytes()


def decode_tibs(b: bytes) -> Tibs:
    m = Mutibs.from_bytes(b)
    single_byte_flag, short_form_flag = m[0], m[1]

    if single_byte_flag:
        if m[1] == 1:
            m_out = m[2:8]
        elif m[2] == 1:
            m_out = m[3:8]
        elif m[3] == 1:
            m_out = m[4:8]
        elif m[4] == 1:
            m_out = m[5:8]
        elif m[5] == 1:
            m_out = m[6:8]
        elif m[6] == 1:
            m_out = m[7:8]
        else:
            m_out = Mutibs()
        return m_out.take_tibs()

    if short_form_flag:
        byte_length = m[2:5].to_u() + 1
        bit_padding = m[5:8].to_u()
        short_length = byte_length * 8 - bit_padding
        m_out = m[8:8 + short_length]
        return m_out.take_tibs()

    codec = m[2:5].to_u()
    assert codec == 0
    bit_padding = m[5:8].to_u()
    u = Mutibs()
    for byte in m[8:].to_tibs().chunks(8):
        u += byte
        if byte[0] == 0:
            break
    data_start = 8 + len(u)
    byte_length = decode_to_long_int(u.take_tibs())
    m_out = m[data_start: data_start + byte_length * 8]
    if bit_padding:
        m_out = m_out[:-bit_padding]
    return m_out.take_tibs()


def test_encoding():
    for _ in [None]:
        for length in range(400):
            # value = random.randint(0, (1 << length) - 1)
            t = Tibs.from_zeros(length)
            # b = encode_tibs(t)
            b2 = t.encode()
            # assert b == b2
            # t2 = decode_tibs(b)
            t3 = Tibs.decode(b2)
            # assert t == t2
            assert t == t3


def test_encoding_boundaries():
    assert Tibs.from_zeros(0).encode() == bytes.fromhex("81")
    assert Tibs.from_zeros(6).encode() == bytes.fromhex("c0")
    assert Tibs.from_zeros(7).encode() == bytes.fromhex("4100")
    assert Tibs.from_zeros(24).encode() == bytes.fromhex("50000000")
    assert Tibs.from_zeros(25).encode() == bytes.fromhex("0a0124a0")


def test_more_encoding():
    t = Tibs.from_ones(50) + [0] + Tibs.from_ones(50)
    b1 = t.encode()
    b2 = t.encode(Codec.Raw)
    rice = t.encode(Codec.Rice)
    assert b1 == rice
    assert len(b2) > len(b1)
    assert Tibs.decode(b1) == t
    assert Tibs.decode(b2) == t

    t2 = Tibs.from_random(8191, seed=b'x') & Tibs.from_random(8191, seed=b'y')
    b_auto = t2.encode(Codec.Auto)
    b_zstd = t2.encode(Codec.Zstd)
    b_raw = t2.encode(Codec.Raw)
    b_rice = t2.encode(Codec.Rice)

    temp = Tibs.decode(b_zstd)
    assert len(temp) == 8191

    assert b_auto == b_zstd
    assert Tibs.decode(b_zstd) == Tibs.decode(b_raw) == Tibs.decode(b_rice)


def test_raw_encoding_is_stable_key_for_tibs_and_mutibs():
    values = [
        Tibs("0b101"),
        Tibs("0b101"),
        Tibs("0x05"),
        Mutibs("0b101"),
    ]

    keys = {value.encode(Codec.Raw) for value in values}

    assert len(keys) == 2
    assert Tibs("0b101").encode(Codec.Raw) in keys
    assert Mutibs("0b101").encode(Codec.Raw) in keys
    decoded_keys = {Tibs.decode(key).encode(Codec.Raw) for key in keys}
    assert decoded_keys == keys


def test_find_with_mask():
    t = Tibs('0x1f2e3f')
    # Every byte whose low nibble is 1111, whatever the high nibble.
    assert t.find('0x0f', mask='0x0f', byte_aligned=True) == 0
    assert t.rfind('0x0f', mask='0x0f', byte_aligned=True) == 16
    assert t.find_all('0x0f', mask='0x0f', byte_aligned=True) == [0, 16]
    # count honours byte_aligned too, so it matches the aligned find_all count.
    assert t.count('0x0f', mask='0x0f', byte_aligned=True) == 2
    # Without it, the unaligned matches are seen as well.
    assert t.count('0x0f', mask='0x0f') == 4
    assert t.find_all('0x0f', mask='0x0f') == [0, 14, 15, 16]
    # The masked-out bits of the needle are ignored, whatever they are.
    assert t.find_all('0xff', mask='0x0f', byte_aligned=True) == [0, 16]


def test_find_with_mask_matches_unmasked():
    t = Tibs('0b10111011')
    assert t.find_all('0b11', mask='0b11') == t.find_all('0b11') == [2, 3, 6]
    assert t.find('0b11', mask='0b11') == t.find('0b11')
    assert t.rfind('0b11', mask='0b11') == t.rfind('0b11')
    assert t.count('0b11', mask='0b11') == t.count('0b11')


def test_find_with_empty_mask_matches_everywhere():
    t = Tibs('0b10111011')
    assert t.find_all('0b11', mask='0b00') == [0, 1, 2, 3, 4, 5, 6]
    assert t.find('0b11', mask='0b00') == 0
    assert t.rfind('0b11', mask='0b00') == 6
    assert t.count('0b11', mask='0b00') == 7
    assert t.count(1, mask='0b0') == 8
    assert t.find_all('0b11', mask='0b00', byte_aligned=True) == [0]


def test_find_with_mask_and_slice():
    t = Tibs('0b10111011')
    assert t.find('0b00', mask='0b10') == 1
    assert t.find('0b00', mask='0b10', start=2) == 5
    assert t.rfind('0b00', mask='0b10') == 5
    assert t.find('0b00', mask='0b10', start=2, end=5) is None


def test_find_with_mask_long_needles():
    # Needles over 64 bits use a filter window plus verification.
    haystack = Tibs.from_random(4000, seed=b'masked')
    for needle_length in [64, 65, 100, 200]:
        for at in [0, 5, 1234, 4000 - needle_length]:
            needle = haystack[at:at + needle_length]
            # A mask with its set bits only at the very end, so the filter
            # window doesn't sit at the start of the needle.
            late = Tibs.from_zeros(needle_length - 8) + Tibs.from_ones(8)
            for mask in [Tibs.from_ones(needle_length), late]:
                assert haystack.find(needle, mask=mask) is not None
                assert at in haystack.find_all(needle, mask=mask)
                assert haystack.rfind(needle, mask=mask) >= at
    # Flipping a masked-out bit still matches, flipping a masked-in one doesn't.
    needle = Mutibs(haystack[100:300])
    mask = Mutibs.from_ones(200)
    mask[50] = 0
    needle[50] = not needle[50]
    assert haystack.find(needle, mask=mask) == 100
    assert haystack.find(needle) is None
    assert haystack.find(needle, mask=Tibs.from_ones(200)) is None


def test_find_all_iter_with_mask():
    t = Tibs('0x1f2e3f')
    positions = t.find_all('0x0f', mask='0x0f')
    assert list(t.find_all_iter('0x0f', mask='0x0f')) == positions
    assert list(t.rfind_all_iter('0x0f', mask='0x0f')) == positions[::-1]
    long_needle = Tibs.from_zeros(65)
    haystack = Tibs.from_zeros(500)
    mask = Tibs.from_ones(64) + Tibs('0b0')
    assert list(haystack.find_all_iter(long_needle, mask=mask)) == list(range(500 - 64))


def test_replaced_with_mask():
    t = Tibs('0x1f2e3f')
    assert t.replaced('0x0f', '0x00', mask='0x0f', byte_aligned=True) == Tibs('0x002e00')
    # The whole match is replaced, and new can be a different length.
    assert t.replaced('0x0f', '0b1', mask='0x0f', byte_aligned=True) == Tibs('0b1001011101')
    assert t.replaced('0x0f', '0x00', mask='0x0f', byte_aligned=True, count=1) == Tibs('0x002e3f')
    assert t.replaced('0x0f', '0x00', mask='0xff', byte_aligned=True) == t


def test_mask_length_must_match():
    t = Tibs('0x1f2e3f')
    with pytest.raises(ValueError):
        t.find('0x0f', mask='0b0')
    with pytest.raises(ValueError):
        t.rfind('0x0f', mask=Tibs.from_zeros(9))
    with pytest.raises(ValueError):
        t.find_all('0x0f', mask='0x0fff')
    with pytest.raises(ValueError):
        t.find_all_iter('0x0f', mask='0x0fff')
    with pytest.raises(ValueError):
        t.count('0x0f', mask='0x0fff')
    with pytest.raises(ValueError):
        t.replaced('0x0f', '0x00', mask='0b1')
    with pytest.raises(ValueError):
        t.find('', mask='')


def test_find_with_mask_against_reference():
    random.seed(42)
    for _ in range(200):
        haystack_length = random.choice([8, 17, 64, 70, 200])
        needle_length = random.randint(1, min(haystack_length, 80))
        haystack = Tibs.from_bools(random.choice([0, 0, 1]) for _ in range(haystack_length))
        needle = Tibs.from_bools(random.getrandbits(1) for _ in range(needle_length))
        mask = Tibs.from_bools(random.random() < random.choice([0.1, 0.5, 0.95])
                               for _ in range(needle_length))
        byte_aligned = random.random() < 0.4
        start = random.randint(0, haystack_length)
        end = random.randint(start, haystack_length)

        expected = [p for p in range(start, end - needle_length + 1)
                    if (not byte_aligned or p % 8 == 0)
                    and all(haystack[p + i] == needle[i]
                            for i in range(needle_length) if mask[i])]
        assert haystack.find_all(needle, start, end, byte_aligned, mask) == expected
        assert haystack.find(needle, start, end, byte_aligned, mask) == (
            expected[0] if expected else None)
        assert haystack.rfind(needle, start, end, byte_aligned, mask) == (
            expected[-1] if expected else None)
        assert list(haystack.find_all_iter(needle, start, end, byte_aligned, mask)) == expected
        assert list(haystack.rfind_all_iter(needle, start, end, byte_aligned, mask)) == expected[::-1]


def _pairwise_reference(a, b):
    """The eight operations spelled out with the pre-existing operators."""
    return (
        (a & b).count(1),
        (a | b).count(1),
        (a ^ b).count(1),
        a.count(1) - (a & b).count(1),
        (a & b).any(),
        not (a & b).any(),
        (a & b) == a,
        (a & b) == b,
    )


def _pairwise_actual(a, b):
    return (a.count_and(b), a.count_or(b), a.count_xor(b), a.count_andnot(b),
            a.intersects(b), a.is_disjoint(b), a.is_subset_of(b), a.is_superset_of(b))


def test_pairwise_worked_example():
    a, b = Tibs('0b1100'), Tibs('0b1010')
    assert a.count_and(b) == 1     # position 0 only
    assert a.count_or(b) == 3      # positions 0, 1, 2
    assert a.count_xor(b) == 2     # positions 1, 2 — the Hamming distance
    assert a.count_andnot(b) == 1  # position 1
    assert a.intersects(b) is True
    assert a.is_disjoint(b) is False
    assert a.is_subset_of(b) is False
    assert a.is_superset_of(b) is False  # position 2 is set in b but not in a
    # A set bit means membership, so the operations ignore matching zeros.
    assert Tibs('0b1000').is_subset_of('0b1010') is True
    assert Tibs('0b1010').is_superset_of('0b1000') is True
    assert Tibs('0b1100').intersects('0b0011') is False
    assert Tibs('0b1100').is_disjoint('0b0011') is True


def test_pairwise_promotes_arguments():
    assert Tibs('0xff').count_and('0x0f') == 4
    assert Tibs('0xff').count_and(b'\x0f') == 4
    assert Tibs('0xff').count_and(Mutibs('0x0f')) == 4
    assert Tibs('0b1010').is_subset_of([1, 1, 1, 1]) is True
    assert Tibs('0b1111').is_superset_of([1, 0, 1, 0]) is True
    assert Tibs('0xff').is_disjoint(b'\x00') is True


def test_pairwise_edge_cases():
    empty, zeros, ones = Tibs(''), Tibs('0b0000'), Tibs('0b1111')
    # The empty set is a subset of everything and intersects nothing.
    assert zeros.is_subset_of('0b1010') is True
    assert zeros.intersects(ones) is False
    assert zeros.is_disjoint(ones) is True
    assert empty.is_subset_of(empty) is True
    assert empty.is_superset_of(empty) is True
    assert empty.intersects(empty) is False
    assert empty.is_disjoint(empty) is True
    assert empty.count_and(empty) == 0
    # Subset is reflexive, and mutual subsets are equal.
    for t in [empty, zeros, ones, Tibs('0b1010')]:
        assert t.is_subset_of(t) is True
        assert t.is_superset_of(t) is True
    assert ones.is_subset_of(zeros) is False
    assert zeros.is_subset_of(ones) is True
    # Superset is subset with the operands swapped.
    assert ones.is_superset_of(zeros) is True
    assert zeros.is_superset_of(ones) is False
    # Everything is disjoint from all-zeros, including all-zeros itself.
    assert zeros.is_disjoint(zeros) is True
    assert ones.is_disjoint(ones) is False


def test_pairwise_length_mismatch():
    a = Tibs('0b1010')
    for call in [lambda: a.count_and('0b101'), lambda: a.count_or('0b101'),
                 lambda: a.count_xor('0b101'), lambda: a.count_andnot('0b101'),
                 lambda: a.intersects('0b101'), lambda: a.is_disjoint('0b101'),
                 lambda: a.is_subset_of('0b101'), lambda: a.is_superset_of('0b101')]:
        with pytest.raises(ValueError):
            call()


def test_pairwise_unaligned_operands():
    # Operands taken as slices of dense parents carry set padding bits either
    # side of their live range; those must not leak into the answers.
    parents = [Tibs.from_ones(600), Tibs.from_zeros(600),
               Tibs.from_random(600, seed=b'pairwise')]
    for pa in parents:
        for pb in parents:
            for offset_a in range(8):
                for offset_b in range(8):
                    for length in [1, 7, 8, 9, 63, 64, 65, 71, 128, 200]:
                        a = pa[offset_a:offset_a + length]
                        b = pb[offset_b:offset_b + length]
                        assert _pairwise_actual(a, b) == _pairwise_reference(a, b)


def test_pairwise_identities():
    random.seed(4)
    for _ in range(300):
        n = random.randint(0, 300)
        a = Tibs.from_bools(random.choice([0, 0, 1]) for _ in range(n))
        b = Tibs.from_bools(random.choice([0, 0, 1]) for _ in range(n))
        assert _pairwise_actual(a, b) == _pairwise_reference(a, b)
        assert a.count_xor(b) == a.count_or(b) - a.count_and(b)
        assert a.count_xor(b) == a.count_andnot(b) + b.count_andnot(a)
        assert a.count_or(b) == a.count(1) + b.count(1) - a.count_and(b)
        assert a.intersects(b) == (a.count_and(b) > 0)
        assert a.is_disjoint(b) == (a.count_and(b) == 0)
        assert a.is_subset_of(b) == (a.count_andnot(b) == 0)
        assert a.is_superset_of(b) == (b.count_andnot(a) == 0)
        assert (a.is_subset_of(b) and b.is_subset_of(a)) == (a == b)
        # Each new predicate is the mirror or the negation of an old one.
        assert a.is_disjoint(b) == (not a.intersects(b))
        assert a.is_superset_of(b) == b.is_subset_of(a)


def test_count_defaults_to_set_bits():
    for cls in (Tibs, Mutibs):
        t = cls('0xef')
        assert t.count() == t.count(1) == 7
        assert t.count(0) == 1
        # The optional value leaves the other parameters usable by keyword.
        assert t.count(start=0, end=4) == 3
        assert t.count(1, 0, 4) == 3
        assert cls('').count() == 0
        assert cls.from_ones(100).count() == 100
        assert cls.from_zeros(100).count() == 0
    # An unset one-bit mask still matches every position.
    assert Tibs('0xef').count(mask='0b0') == 8


def _ref_extract(word, mask):
    return Tibs.from_bools(b for b, m in zip(word, mask) if m)


def _ref_deposit(word, value, mask):
    vbits = iter(value)
    return Tibs.from_bools(next(vbits) if m else w for w, m in zip(word, mask))


def test_extract_deposit_worked_example():
    word, mask = Tibs('0b11010110'), Tibs('0b10110000')
    assert word.extracted(mask) == Tibs('0b101')
    assert word.deposited('0b111', mask) == Tibs('0b11110110')
    # extract reads, deposit writes; the original is untouched by deposited.
    assert word == Tibs('0b11010110')


def test_extract_deposit_edge_cases():
    t = Tibs('0b1011')
    # All-zeros mask: nothing selected.
    assert t.extracted('0b0000') == Tibs()
    assert t.deposited('', '0b0000') == t
    # All-ones mask: extract is a copy, deposit overwrites wholly.
    assert t.extracted('0b1111') == t
    assert t.deposited('0b0000', '0b1111') == Tibs('0b0000')
    # Empty container.
    assert Tibs('').extracted('') == Tibs()
    assert Tibs('').deposited('', '') == Tibs()


def test_extract_deposit_promotes_arguments():
    assert Tibs.from_zeros(8).deposited(b'\xff', Tibs.from_ones(8)) == Tibs('0xff')
    assert Tibs('0xff').extracted(Mutibs('0x0f')) == Tibs('0b1111')
    assert Tibs('0b0000').deposited([1, 1], [True, False, True, False]) == Tibs('0b1010')


def test_extract_deposit_errors():
    t = Tibs('0b1011')
    with pytest.raises(ValueError):
        t.extracted('0b101')                 # mask length != self length
    with pytest.raises(ValueError):
        t.deposited('0b1', '0b101')        # mask length != self length
    with pytest.raises(ValueError):
        t.deposited('0b1', '0b1100')       # value length != mask.count()


def test_extract_deposit_unaligned():
    # Slices taken at non-byte offsets from dense parents; a padding bug would
    # show up as extra or missing bits in the result.
    parents = [Tibs.from_ones(400), Tibs.from_zeros(400),
               Tibs.from_random(400, seed=b'ed')]
    for pw in parents:
        for pm in parents:
            for offset in range(8):
                for length in [1, 8, 9, 65, 130]:
                    word, mask = pw[offset:offset + length], pm[offset:offset + length]
                    got = word.extracted(mask)
                    assert got == _ref_extract(word, mask)
                    value = Tibs.from_ones(mask.count())
                    assert word.deposited(value, mask) == _ref_deposit(word, value, mask)


def test_extract_deposit_roundtrip_and_reference():
    random.seed(9)
    for _ in range(300):
        n = random.randint(0, 250)
        word = Tibs.from_bools(random.getrandbits(1) for _ in range(n))
        mask = Tibs.from_bools(random.random() < 0.5 for _ in range(n))
        value = Tibs.from_bools(random.getrandbits(1) for _ in range(mask.count()))
        assert word.extracted(mask) == _ref_extract(word, mask)
        assert word.deposited(value, mask) == _ref_deposit(word, value, mask)
        # extract and deposit are inverses.
        assert word.deposited(word.extracted(mask), mask) == word
        assert word.deposited(value, mask).extracted(mask) == value
