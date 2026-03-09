"""Tests for GGUF Metal dequantization kernels.

Each test packs weights into the raw GGUF block format, dequantizes via
the Metal kernel, and compares against a pure-Python/numpy reference.
"""

import struct

import numpy as np
import pytest
import torch


def get_device():
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def skip_if_no_mps():
    if get_device().type == "cpu":
        pytest.skip("Metal kernel requires MPS device")


def import_dequant_gguf():
    skip_if_no_mps()
    import dequant_gguf
    return dequant_gguf


def import_gguf_lib():
    try:
        from gguf import GGMLQuantizationType, dequantize
        return GGMLQuantizationType, dequantize
    except ImportError:
        pytest.skip("gguf library not installed")


def metal_dequant(raw: bytes, quant_type: int, num_rows: int, num_cols: int):
    """Run Metal kernel on raw packed bytes."""
    dq = import_dequant_gguf()
    device = get_device()
    W = torch.tensor(np.frombuffer(raw, dtype=np.int8).copy(),
                     dtype=torch.int8, device=device)
    W = W.reshape(num_rows, -1)
    result = dq.dequantize_gguf(W, quant_type, num_rows, num_cols)
    return result.cpu().to(torch.float32).numpy()


def gguf_lib_dequant(raw: bytes, ggml_type, num_rows: int, type_size: int):
    """Run gguf library dequantize on raw packed bytes."""
    _, dequantize = import_gguf_lib()
    raw_np = np.frombuffer(raw, dtype=np.uint8)
    blocks_per_row = raw_np.size // (num_rows * type_size)
    raw_reshaped = raw_np.reshape(num_rows, blocks_per_row * type_size)
    return dequantize(raw_reshaped, ggml_type)


def random_packed_bytes(num_rows: int, type_size: int, blocks_per_row: int,
                        rng: np.random.RandomState) -> bytes:
    """Generate random valid packed blocks (any random bytes are valid)."""
    total = num_rows * blocks_per_row * type_size
    return rng.randint(0, 256, total, dtype=np.uint8).tobytes()


def random_k_quant_bytes(num_rows: int, type_size: int, blocks_per_row: int,
                         rng: np.random.RandomState,
                         half_offsets: list) -> bytes:
    """Generate random K-quant blocks with valid half-precision scale values.

    Random bytes can produce NaN/inf in half fields, causing Metal (half math)
    and gguf library (float32 math) to diverge. This patches scale fields with
    small valid half values.
    """
    total = num_rows * blocks_per_row * type_size
    arr = rng.randint(0, 256, total, dtype=np.uint8)
    valid_halfs = np.array([0.5, -0.5, 1.0, -1.0, 0.25, -0.25, 2.0, -2.0],
                           dtype=np.float16)
    for row in range(num_rows):
        for blk in range(blocks_per_row):
            base = (row * blocks_per_row + blk) * type_size
            for off in half_offsets:
                val = valid_halfs[rng.randint(0, len(valid_halfs))]
                arr[base + off:base + off + 2] = np.frombuffer(
                    val.tobytes(), dtype=np.uint8)
    return arr.tobytes()


# ── Q4_0 reference ──

def pack_q4_0_blocks(values: np.ndarray) -> bytes:
    """Pack float values into Q4_0 blocks (18B per 32 values)."""
    assert values.shape[-1] % 32 == 0
    flat = values.reshape(-1, 32)
    raw = bytearray()
    for block_vals in flat:
        amax = np.max(np.abs(block_vals))
        d = amax / 7.0 if amax > 0 else 1.0
        d_half = np.float16(d)
        quantized = np.clip(np.round(block_vals / float(d_half)) + 8, 0, 15).astype(np.uint8)
        raw += struct.pack("<e", float(d_half))
        for i in range(16):
            raw += struct.pack("B", (quantized[i] & 0xF) | ((quantized[i + 16] & 0xF) << 4))
    return bytes(raw)


def ref_dequant_q4_0(raw: bytes, num_rows: int, num_cols: int) -> np.ndarray:
    """Reference Q4_0 dequantization."""
    blocks_per_row = num_cols // 32
    output = np.zeros((num_rows, num_cols), dtype=np.float16)
    for row in range(num_rows):
        for b in range(blocks_per_row):
            offset = (row * blocks_per_row + b) * 18
            d = np.frombuffer(raw[offset:offset + 2], dtype=np.float16)[0]
            qs = np.frombuffer(raw[offset + 2:offset + 18], dtype=np.uint8)
            for i in range(32):
                nibble = (qs[i] & 0xF) if i < 16 else ((qs[i - 16] >> 4) & 0xF)
                output[row, b * 32 + i] = np.float16(d) * np.float16(int(nibble) - 8)
    return output


# ── Q4_1 reference ──

def pack_q4_1_blocks(values: np.ndarray) -> bytes:
    """Pack float values into Q4_1 blocks (20B per 32 values).
    value = d * nibble + m
    """
    assert values.shape[-1] % 32 == 0
    flat = values.reshape(-1, 32)
    raw = bytearray()
    for block_vals in flat:
        vmin = float(np.min(block_vals))
        vmax = float(np.max(block_vals))
        d = (vmax - vmin) / 15.0 if vmax > vmin else 1.0
        m = vmin
        d_half = np.float16(d)
        m_half = np.float16(m)
        quantized = np.clip(np.round((block_vals - float(m_half)) / float(d_half)), 0, 15).astype(np.uint8)
        raw += struct.pack("<e", float(d_half))
        raw += struct.pack("<e", float(m_half))
        for i in range(16):
            raw += struct.pack("B", (quantized[i] & 0xF) | ((quantized[i + 16] & 0xF) << 4))
    return bytes(raw)


def ref_dequant_q4_1(raw: bytes, num_rows: int, num_cols: int) -> np.ndarray:
    """Reference Q4_1 dequantization."""
    blocks_per_row = num_cols // 32
    output = np.zeros((num_rows, num_cols), dtype=np.float16)
    for row in range(num_rows):
        for b in range(blocks_per_row):
            offset = (row * blocks_per_row + b) * 20
            d = np.frombuffer(raw[offset:offset + 2], dtype=np.float16)[0]
            m = np.frombuffer(raw[offset + 2:offset + 4], dtype=np.float16)[0]
            qs = np.frombuffer(raw[offset + 4:offset + 20], dtype=np.uint8)
            for i in range(32):
                nibble = (qs[i] & 0xF) if i < 16 else ((qs[i - 16] >> 4) & 0xF)
                output[row, b * 32 + i] = np.float16(d) * np.float16(nibble) + np.float16(m)
    return output


# ── Q5_0 reference ──

def pack_q5_0_blocks(values: np.ndarray) -> bytes:
    """Pack float values into Q5_0 blocks (22B per 32 values).
    value = d * (5bit_val - 16)
    """
    assert values.shape[-1] % 32 == 0
    flat = values.reshape(-1, 32)
    raw = bytearray()
    for block_vals in flat:
        amax = np.max(np.abs(block_vals))
        d = amax / 15.0 if amax > 0 else 1.0
        d_half = np.float16(d)
        quantized = np.clip(np.round(block_vals / float(d_half)) + 16, 0, 31).astype(np.uint8)
        raw += struct.pack("<e", float(d_half))
        # Build qh as uint32 bitmap of 5th bits
        qh = 0
        for i in range(16):
            # Element i (low nibble side): 5th bit at position i
            if quantized[i] & 0x10:
                qh |= (1 << i)
            # Element i+16 (high nibble side): 5th bit at position i+16
            # Extraction: ((qh >> (iqs+12)) & 0x10) reads bit (iqs+16)
            if quantized[i + 16] & 0x10:
                qh |= (1 << (i + 16))
        raw += struct.pack("<I", qh)
        # qs[16]: low 4 bits packed as split nibbles
        for i in range(16):
            low = quantized[i] & 0xF
            high = quantized[i + 16] & 0xF
            raw += struct.pack("B", low | (high << 4))
    return bytes(raw)


def ref_dequant_q5_0(raw: bytes, num_rows: int, num_cols: int) -> np.ndarray:
    """Reference Q5_0 dequantization."""
    blocks_per_row = num_cols // 32
    output = np.zeros((num_rows, num_cols), dtype=np.float16)
    for row in range(num_rows):
        for b in range(blocks_per_row):
            offset = (row * blocks_per_row + b) * 22
            d = np.frombuffer(raw[offset:offset + 2], dtype=np.float16)[0]
            qh = struct.unpack("<I", raw[offset + 2:offset + 6])[0]
            qs = np.frombuffer(raw[offset + 6:offset + 22], dtype=np.uint8)
            for i in range(32):
                if i < 16:
                    nibble = qs[i] & 0xF
                    high_bit = ((qh >> i) << 4) & 0x10
                else:
                    iqs = i - 16
                    nibble = (qs[iqs] >> 4) & 0xF
                    high_bit = ((qh >> (iqs + 12))) & 0x10
                val = nibble | high_bit
                output[row, b * 32 + i] = np.float16(d) * np.float16(int(val) - 16)
    return output


# ── Q5_1 reference ──

def pack_q5_1_blocks(values: np.ndarray) -> bytes:
    """Pack float values into Q5_1 blocks (24B per 32 values).
    value = d * 5bit_val + m
    """
    assert values.shape[-1] % 32 == 0
    flat = values.reshape(-1, 32)
    raw = bytearray()
    for block_vals in flat:
        vmin = float(np.min(block_vals))
        vmax = float(np.max(block_vals))
        d = (vmax - vmin) / 31.0 if vmax > vmin else 1.0
        m = vmin
        d_half = np.float16(d)
        m_half = np.float16(m)
        quantized = np.clip(np.round((block_vals - float(m_half)) / float(d_half)), 0, 31).astype(np.uint8)
        raw += struct.pack("<e", float(d_half))
        raw += struct.pack("<e", float(m_half))
        qh = 0
        for i in range(16):
            if quantized[i] & 0x10:
                qh |= (1 << i)
            if quantized[i + 16] & 0x10:
                qh |= (1 << (i + 16))
        raw += struct.pack("<I", qh)
        for i in range(16):
            low = quantized[i] & 0xF
            high = quantized[i + 16] & 0xF
            raw += struct.pack("B", low | (high << 4))
    return bytes(raw)


def ref_dequant_q5_1(raw: bytes, num_rows: int, num_cols: int) -> np.ndarray:
    """Reference Q5_1 dequantization."""
    blocks_per_row = num_cols // 32
    output = np.zeros((num_rows, num_cols), dtype=np.float16)
    for row in range(num_rows):
        for b in range(blocks_per_row):
            offset = (row * blocks_per_row + b) * 24
            d = np.frombuffer(raw[offset:offset + 2], dtype=np.float16)[0]
            m = np.frombuffer(raw[offset + 2:offset + 4], dtype=np.float16)[0]
            qh = struct.unpack("<I", raw[offset + 4:offset + 8])[0]
            qs = np.frombuffer(raw[offset + 8:offset + 24], dtype=np.uint8)
            for i in range(32):
                if i < 16:
                    nibble = qs[i] & 0xF
                    high_bit = ((qh >> i) << 4) & 0x10
                else:
                    iqs = i - 16
                    nibble = (qs[iqs] >> 4) & 0xF
                    high_bit = ((qh >> (iqs + 12))) & 0x10
                val = nibble | high_bit
                output[row, b * 32 + i] = np.float16(d) * np.float16(val) + np.float16(m)
    return output


# ── Q8_0 reference ──

def pack_q8_0_blocks(values: np.ndarray) -> bytes:
    """Pack float values into Q8_0 blocks (34B per 32 values)."""
    assert values.shape[-1] % 32 == 0
    flat = values.reshape(-1, 32)
    raw = bytearray()
    for block_vals in flat:
        amax = np.max(np.abs(block_vals))
        d = amax / 127.0 if amax > 0 else 1.0
        d_half = np.float16(d)
        quantized = np.clip(np.round(block_vals / float(d_half)), -128, 127).astype(np.int8)
        raw += struct.pack("<e", float(d_half))
        raw += quantized.tobytes()
    return bytes(raw)


def ref_dequant_q8_0(raw: bytes, num_rows: int, num_cols: int) -> np.ndarray:
    """Reference Q8_0 dequantization."""
    blocks_per_row = num_cols // 32
    output = np.zeros((num_rows, num_cols), dtype=np.float16)
    for row in range(num_rows):
        for b in range(blocks_per_row):
            offset = (row * blocks_per_row + b) * 34
            d = np.frombuffer(raw[offset:offset + 2], dtype=np.float16)[0]
            qs = np.frombuffer(raw[offset + 2:offset + 34], dtype=np.int8)
            for i in range(32):
                output[row, b * 32 + i] = np.float16(d) * np.float16(int(qs[i]))
    return output


# ── Q4_K reference ──

def get_scale_min_k4_ref(j: int, scales: bytes) -> tuple[int, int]:
    """Reference get_scale_min_k4 (from CUDA)."""
    if j < 4:
        sc = scales[j] & 63
        mn = scales[j + 4] & 63
    else:
        sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4)
        mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
    return sc, mn


def pack_q4_k_blocks(values: np.ndarray) -> bytes:
    """Pack float values into Q4_K blocks (144B per 256 values)."""
    assert values.shape[-1] % 256 == 0
    flat = values.reshape(-1, 256)
    raw = bytearray()
    for block_vals in flat:
        dall = np.float16(0.1)
        dmin = np.float16(0.0)
        scales_bytes = bytearray(12)
        for j in range(8):
            sc_val, mn_val = 1, 0
            if j < 4:
                scales_bytes[j] = (scales_bytes[j] & ~63) | (sc_val & 63)
                scales_bytes[j + 4] = (scales_bytes[j + 4] & ~63) | (mn_val & 63)
            else:
                scales_bytes[j + 4] = (scales_bytes[j + 4] & 0xF0) | (sc_val & 0xF)
                scales_bytes[j - 4] = (scales_bytes[j - 4] & 0x3F) | (((sc_val >> 4) & 3) << 6)
                scales_bytes[j + 4] = (scales_bytes[j + 4] & 0x0F) | ((mn_val & 0xF) << 4)
                scales_bytes[j] = (scales_bytes[j] & 0x3F) | (((mn_val >> 4) & 3) << 6)
        dall_f = float(dall)
        quantized_nibbles = np.zeros(256, dtype=np.uint8)
        for il in range(4):
            for pos in range(32):
                val = block_vals[64 * il + pos]
                quantized_nibbles[64 * il + pos] = int(np.clip(np.round(val / dall_f), 0, 15))
            for pos in range(32):
                val = block_vals[64 * il + 32 + pos]
                quantized_nibbles[64 * il + 32 + pos] = int(np.clip(np.round(val / dall_f), 0, 15))
        qs = bytearray(128)
        for il in range(4):
            for pos in range(32):
                qs[32 * il + pos] = (quantized_nibbles[64 * il + pos] & 0xF) | \
                                    ((quantized_nibbles[64 * il + 32 + pos] & 0xF) << 4)
        raw += struct.pack("<e", float(dall))
        raw += struct.pack("<e", float(dmin))
        raw += bytes(scales_bytes)
        raw += bytes(qs)
    return bytes(raw)


def ref_dequant_q4_k(raw: bytes, num_rows: int, num_cols: int) -> np.ndarray:
    """Reference Q4_K dequantization."""
    blocks_per_row = num_cols // 256
    output = np.zeros((num_rows, num_cols), dtype=np.float16)
    for row in range(num_rows):
        for b in range(blocks_per_row):
            offset = (row * blocks_per_row + b) * 144
            dall = np.frombuffer(raw[offset:offset + 2], dtype=np.float16)[0]
            dmin = np.frombuffer(raw[offset + 2:offset + 4], dtype=np.float16)[0]
            scales = raw[offset + 4:offset + 16]
            qs = raw[offset + 16:offset + 144]
            for il in range(4):
                is_idx = 2 * il
                sc0, mn0 = get_scale_min_k4_ref(is_idx, scales)
                sc1, mn1 = get_scale_min_k4_ref(is_idx + 1, scales)
                d1 = np.float16(dall) * np.float16(sc0)
                m1 = np.float16(dmin) * np.float16(mn0)
                d2 = np.float16(dall) * np.float16(sc1)
                m2 = np.float16(dmin) * np.float16(mn1)
                for pos in range(32):
                    qbyte = qs[32 * il + pos]
                    output[row, b * 256 + 64 * il + pos] = \
                        np.float16(d1) * np.float16(qbyte & 0xF) - np.float16(m1)
                    output[row, b * 256 + 64 * il + 32 + pos] = \
                        np.float16(d2) * np.float16((qbyte >> 4) & 0xF) - np.float16(m2)
    return output


# ══════════════════════════════════════════════════════════
# Tests: Phase 1 types (Q4_0, Q8_0, Q4_K)
# ══════════════════════════════════════════════════════════

@pytest.mark.kernels_ci
class TestQ4_0Dequant:
    def test_basic_identity(self):
        device = get_device()
        skip_if_no_mps()
        import dequant_gguf
        num_rows, num_cols = 2, 64
        values = np.tile(np.arange(-7, 9, dtype=np.float32), num_rows * num_cols // 16)
        values = values[:num_rows * num_cols].reshape(num_rows, num_cols)
        raw = pack_q4_0_blocks(values)
        expected = ref_dequant_q4_0(raw, num_rows, num_cols)
        result = metal_dequant(raw, 2, num_rows, num_cols)
        np.testing.assert_allclose(result, expected.astype(np.float32), atol=0.01, rtol=0.01)

    def test_random_values(self):
        skip_if_no_mps()
        num_rows, num_cols = 4, 128
        values = np.random.RandomState(42).randn(num_rows, num_cols).astype(np.float32) * 2.0
        raw = pack_q4_0_blocks(values)
        expected = ref_dequant_q4_0(raw, num_rows, num_cols)
        result = metal_dequant(raw, 2, num_rows, num_cols)
        np.testing.assert_allclose(result, expected.astype(np.float32), atol=0.01, rtol=0.01)


@pytest.mark.kernels_ci
class TestQ8_0Dequant:
    def test_basic_identity(self):
        skip_if_no_mps()
        num_rows, num_cols = 2, 64
        values = np.tile(np.arange(-10, 22, dtype=np.float32), num_rows * num_cols // 32)
        values = values[:num_rows * num_cols].reshape(num_rows, num_cols)
        raw = pack_q8_0_blocks(values)
        expected = ref_dequant_q8_0(raw, num_rows, num_cols)
        result = metal_dequant(raw, 8, num_rows, num_cols)
        np.testing.assert_allclose(result, expected.astype(np.float32), atol=0.01, rtol=0.01)

    def test_random_values(self):
        skip_if_no_mps()
        num_rows, num_cols = 4, 128
        values = np.random.RandomState(123).randn(num_rows, num_cols).astype(np.float32) * 5.0
        raw = pack_q8_0_blocks(values)
        expected = ref_dequant_q8_0(raw, num_rows, num_cols)
        result = metal_dequant(raw, 8, num_rows, num_cols)
        np.testing.assert_allclose(result, expected.astype(np.float32), atol=0.01, rtol=0.01)


@pytest.mark.kernels_ci
class TestQ4_KDequant:
    def test_basic_identity(self):
        skip_if_no_mps()
        num_rows, num_cols = 1, 256
        values = (np.arange(256, dtype=np.float32) % 16) * 0.1
        values = values.reshape(num_rows, num_cols)
        raw = pack_q4_k_blocks(values)
        expected = ref_dequant_q4_k(raw, num_rows, num_cols)
        result = metal_dequant(raw, 12, num_rows, num_cols)
        np.testing.assert_allclose(result, expected.astype(np.float32), atol=0.02, rtol=0.02)

    def test_larger_matrix(self):
        skip_if_no_mps()
        num_rows, num_cols = 4, 512
        values = np.random.RandomState(99).uniform(0, 1.5, (num_rows, num_cols)).astype(np.float32)
        raw = pack_q4_k_blocks(values)
        expected = ref_dequant_q4_k(raw, num_rows, num_cols)
        result = metal_dequant(raw, 12, num_rows, num_cols)
        np.testing.assert_allclose(result, expected.astype(np.float32), atol=0.02, rtol=0.02)


# ══════════════════════════════════════════════════════════
# Tests: Phase 2 simple types (Q4_1, Q5_0, Q5_1)
# ══════════════════════════════════════════════════════════

@pytest.mark.kernels_ci
class TestQ4_1Dequant:
    def test_basic(self):
        skip_if_no_mps()
        num_rows, num_cols = 2, 64
        values = np.random.RandomState(10).uniform(0, 5, (num_rows, num_cols)).astype(np.float32)
        raw = pack_q4_1_blocks(values)
        expected = ref_dequant_q4_1(raw, num_rows, num_cols)
        result = metal_dequant(raw, 3, num_rows, num_cols)
        np.testing.assert_allclose(result, expected.astype(np.float32), atol=0.05, rtol=0.05)

    def test_random(self):
        skip_if_no_mps()
        num_rows, num_cols = 4, 128
        values = np.random.RandomState(20).uniform(-3, 3, (num_rows, num_cols)).astype(np.float32)
        raw = pack_q4_1_blocks(values)
        expected = ref_dequant_q4_1(raw, num_rows, num_cols)
        result = metal_dequant(raw, 3, num_rows, num_cols)
        np.testing.assert_allclose(result, expected.astype(np.float32), atol=0.05, rtol=0.05)


@pytest.mark.kernels_ci
class TestQ5_0Dequant:
    def test_basic(self):
        skip_if_no_mps()
        num_rows, num_cols = 2, 64
        values = np.random.RandomState(30).randn(num_rows, num_cols).astype(np.float32) * 2.0
        raw = pack_q5_0_blocks(values)
        expected = ref_dequant_q5_0(raw, num_rows, num_cols)
        result = metal_dequant(raw, 6, num_rows, num_cols)
        np.testing.assert_allclose(result, expected.astype(np.float32), atol=0.05, rtol=0.05)

    def test_random(self):
        skip_if_no_mps()
        num_rows, num_cols = 4, 128
        values = np.random.RandomState(40).randn(num_rows, num_cols).astype(np.float32) * 3.0
        raw = pack_q5_0_blocks(values)
        expected = ref_dequant_q5_0(raw, num_rows, num_cols)
        result = metal_dequant(raw, 6, num_rows, num_cols)
        np.testing.assert_allclose(result, expected.astype(np.float32), atol=0.05, rtol=0.05)


@pytest.mark.kernels_ci
class TestQ5_1Dequant:
    def test_basic(self):
        skip_if_no_mps()
        num_rows, num_cols = 2, 64
        values = np.random.RandomState(50).uniform(0, 5, (num_rows, num_cols)).astype(np.float32)
        raw = pack_q5_1_blocks(values)
        expected = ref_dequant_q5_1(raw, num_rows, num_cols)
        result = metal_dequant(raw, 7, num_rows, num_cols)
        np.testing.assert_allclose(result, expected.astype(np.float32), atol=0.05, rtol=0.05)

    def test_random(self):
        skip_if_no_mps()
        num_rows, num_cols = 4, 128
        values = np.random.RandomState(60).uniform(-5, 5, (num_rows, num_cols)).astype(np.float32)
        raw = pack_q5_1_blocks(values)
        expected = ref_dequant_q5_1(raw, num_rows, num_cols)
        result = metal_dequant(raw, 7, num_rows, num_cols)
        np.testing.assert_allclose(result, expected.astype(np.float32), atol=0.05, rtol=0.05)


# ══════════════════════════════════════════════════════════
# Tests: Phase 2 K-quant types via gguf library comparison
# For K-quant types, comparing Metal kernel against gguf library
# reference is more reliable than writing complex pack functions.
# Random bytes are valid packed blocks for any GGUF type.
# ══════════════════════════════════════════════════════════

@pytest.mark.kernels_ci
class TestGGUFDequantAgainstGGUFLib:
    """Compare Metal kernel output against the gguf Python library's dequantize."""

    def test_q4_0_vs_gguf_lib(self):
        skip_if_no_mps()
        GGMLType, _ = import_gguf_lib()
        num_rows, num_cols = 4, 128
        raw = pack_q4_0_blocks(np.random.RandomState(77).randn(num_rows, num_cols).astype(np.float32))
        result = metal_dequant(raw, 2, num_rows, num_cols)
        ref = gguf_lib_dequant(raw, GGMLType.Q4_0, num_rows, 18)
        np.testing.assert_allclose(result, ref, atol=0.01, rtol=0.01)

    def test_q4_1_vs_gguf_lib(self):
        skip_if_no_mps()
        GGMLType, _ = import_gguf_lib()
        num_rows, num_cols = 4, 128
        raw = pack_q4_1_blocks(np.random.RandomState(78).uniform(-3, 3, (num_rows, num_cols)).astype(np.float32))
        result = metal_dequant(raw, 3, num_rows, num_cols)
        ref = gguf_lib_dequant(raw, GGMLType.Q4_1, num_rows, 20)
        np.testing.assert_allclose(result, ref, atol=0.05, rtol=0.05)

    def test_q5_0_vs_gguf_lib(self):
        skip_if_no_mps()
        GGMLType, _ = import_gguf_lib()
        num_rows, num_cols = 4, 128
        raw = pack_q5_0_blocks(np.random.RandomState(79).randn(num_rows, num_cols).astype(np.float32) * 2)
        result = metal_dequant(raw, 6, num_rows, num_cols)
        ref = gguf_lib_dequant(raw, GGMLType.Q5_0, num_rows, 22)
        np.testing.assert_allclose(result, ref, atol=0.05, rtol=0.05)

    def test_q5_1_vs_gguf_lib(self):
        skip_if_no_mps()
        GGMLType, _ = import_gguf_lib()
        num_rows, num_cols = 4, 128
        raw = pack_q5_1_blocks(np.random.RandomState(80).uniform(-3, 3, (num_rows, num_cols)).astype(np.float32))
        result = metal_dequant(raw, 7, num_rows, num_cols)
        ref = gguf_lib_dequant(raw, GGMLType.Q5_1, num_rows, 24)
        np.testing.assert_allclose(result, ref, atol=0.05, rtol=0.05)

    def test_q8_0_vs_gguf_lib(self):
        skip_if_no_mps()
        GGMLType, _ = import_gguf_lib()
        num_rows, num_cols = 4, 128
        raw = pack_q8_0_blocks(np.random.RandomState(88).randn(num_rows, num_cols).astype(np.float32) * 3)
        result = metal_dequant(raw, 8, num_rows, num_cols)
        ref = gguf_lib_dequant(raw, GGMLType.Q8_0, num_rows, 34)
        np.testing.assert_allclose(result, ref, atol=0.01, rtol=0.01)

    def test_q2_k_vs_gguf_lib(self):
        """Q2_K: Metal vs gguf lib with random packed bytes."""
        skip_if_no_mps()
        GGMLType, _ = import_gguf_lib()
        num_rows = 4
        blocks_per_row = 2
        num_cols = blocks_per_row * 256
        rng = np.random.RandomState(100)
        raw = random_k_quant_bytes(num_rows, 84, blocks_per_row, rng,
                                   half_offsets=[80, 82])
        result = metal_dequant(raw, 10, num_rows, num_cols)
        ref = gguf_lib_dequant(raw, GGMLType.Q2_K, num_rows, 84)
        np.testing.assert_allclose(result, ref.reshape(num_rows, num_cols),
                                   atol=0.1, rtol=0.1)

    def test_q3_k_vs_gguf_lib(self):
        """Q3_K: Metal vs gguf lib with random packed bytes."""
        skip_if_no_mps()
        GGMLType, _ = import_gguf_lib()
        num_rows = 4
        blocks_per_row = 2
        num_cols = blocks_per_row * 256
        rng = np.random.RandomState(110)
        raw = random_k_quant_bytes(num_rows, 110, blocks_per_row, rng,
                                   half_offsets=[108])
        result = metal_dequant(raw, 11, num_rows, num_cols)
        ref = gguf_lib_dequant(raw, GGMLType.Q3_K, num_rows, 110)
        np.testing.assert_allclose(result, ref.reshape(num_rows, num_cols),
                                   atol=0.1, rtol=0.1)

    def test_q4_k_vs_gguf_lib(self):
        """Q4_K: Metal vs gguf lib with random packed bytes."""
        skip_if_no_mps()
        GGMLType, _ = import_gguf_lib()
        num_rows = 4
        blocks_per_row = 2
        num_cols = blocks_per_row * 256
        rng = np.random.RandomState(120)
        raw = random_k_quant_bytes(num_rows, 144, blocks_per_row, rng,
                                   half_offsets=[0, 2])
        result = metal_dequant(raw, 12, num_rows, num_cols)
        ref = gguf_lib_dequant(raw, GGMLType.Q4_K, num_rows, 144)
        np.testing.assert_allclose(result, ref.reshape(num_rows, num_cols),
                                   atol=0.1, rtol=0.1)

    def test_q5_k_vs_gguf_lib(self):
        """Q5_K: Metal vs gguf lib with random packed bytes."""
        skip_if_no_mps()
        GGMLType, _ = import_gguf_lib()
        num_rows = 4
        blocks_per_row = 2
        num_cols = blocks_per_row * 256
        rng = np.random.RandomState(130)
        raw = random_k_quant_bytes(num_rows, 176, blocks_per_row, rng,
                                   half_offsets=[0, 2])
        result = metal_dequant(raw, 13, num_rows, num_cols)
        ref = gguf_lib_dequant(raw, GGMLType.Q5_K, num_rows, 176)
        np.testing.assert_allclose(result, ref.reshape(num_rows, num_cols),
                                   atol=0.1, rtol=0.1)

    def test_q6_k_vs_gguf_lib(self):
        """Q6_K: Metal vs gguf lib with random packed bytes."""
        skip_if_no_mps()
        GGMLType, _ = import_gguf_lib()
        num_rows = 4
        blocks_per_row = 2
        num_cols = blocks_per_row * 256
        rng = np.random.RandomState(140)
        raw = random_k_quant_bytes(num_rows, 210, blocks_per_row, rng,
                                   half_offsets=[208])
        result = metal_dequant(raw, 14, num_rows, num_cols)
        ref = gguf_lib_dequant(raw, GGMLType.Q6_K, num_rows, 210)
        np.testing.assert_allclose(result, ref.reshape(num_rows, num_cols),
                                   atol=0.1, rtol=0.1)
