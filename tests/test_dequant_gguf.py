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


# ── Q4_0 reference ──

def pack_q4_0_blocks(values: np.ndarray) -> bytes:
    """Pack float values into Q4_0 blocks.

    Each block: half d (2B) + uint8_t qs[16] (16B) = 18B for 32 values.
    Element layout (split, matching CUDA/Metal):
      Elements 0..15 → low nibbles of qs[0..15]
      Elements 16..31 → high nibbles of qs[0..15]
    Dequantization: v = d * (nibble - 8)
    """
    assert values.shape[-1] % 32 == 0
    flat = values.reshape(-1, 32)
    raw = bytearray()
    for block_vals in flat:
        amax = np.max(np.abs(block_vals))
        d = amax / 7.0 if amax > 0 else 1.0
        d_half = np.float16(d)

        # Quantize all 32 values
        quantized = np.clip(np.round(block_vals / float(d_half)) + 8, 0, 15).astype(np.uint8)

        raw += struct.pack("<e", float(d_half))

        # Pack: qs[i] = low_nibble(element i) | high_nibble(element i+16) << 4
        for i in range(16):
            low = quantized[i]       # element i → low nibble
            high = quantized[i + 16]  # element i+16 → high nibble
            raw += struct.pack("B", (low & 0xF) | ((high & 0xF) << 4))

    return bytes(raw)


def ref_dequant_q4_0(raw: bytes, num_rows: int, num_cols: int) -> np.ndarray:
    """Reference Q4_0 dequantization (split nibble layout)."""
    blocks_per_row = num_cols // 32
    output = np.zeros((num_rows, num_cols), dtype=np.float16)

    for row in range(num_rows):
        for b in range(blocks_per_row):
            offset = (row * blocks_per_row + b) * 18
            d = np.frombuffer(raw[offset:offset + 2], dtype=np.float16)[0]
            qs = np.frombuffer(raw[offset + 2:offset + 18], dtype=np.uint8)

            for i in range(32):
                if i < 16:
                    nibble = qs[i] & 0xF        # low nibble
                else:
                    nibble = (qs[i - 16] >> 4) & 0xF  # high nibble
                col = b * 32 + i
                output[row, col] = np.float16(d) * np.float16(int(nibble) - 8)

    return output


# ── Q8_0 reference ──

def pack_q8_0_blocks(values: np.ndarray) -> bytes:
    """Pack float values into Q8_0 blocks.

    Each block: half d (2B) + int8_t qs[32] (32B) = 34B for 32 values.
    Quantization: qs[i] = clamp(round(v / d), -128, 127)
    Dequantization: v = d * qs[i]
    """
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
                col = b * 32 + i
                output[row, col] = np.float16(d) * np.float16(int(qs[i]))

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
    """Pack float values into Q4_K blocks.

    Each block: half2 dm (4B) + uint8_t scales[12] (12B) + uint8_t qs[128] (128B) = 144B for 256 values.

    The 256 values are organized as 4 pairs of sub-blocks (il=0..3).
    Each pair has 64 values. Within a pair:
      - First 32 values use scale/min from get_scale_min_k4(is+0) and low nibble
      - Next 32 values use scale/min from get_scale_min_k4(is+1) and high nibble
    """
    assert values.shape[-1] % 256 == 0
    flat = values.reshape(-1, 256)
    raw = bytearray()

    for block_vals in flat:
        # For simplicity, use uniform quantization per sub-block
        # Compute per-sub-block scale and min
        sub_scales = []
        sub_mins = []
        quantized_nibbles = np.zeros(256, dtype=np.uint8)

        for il in range(4):
            is_idx = 2 * il

            # Sub-block 0 (low nibble): values at indices [64*il .. 64*il+31]
            sb0 = block_vals[64 * il:64 * il + 32]
            sb0_min = float(np.min(sb0))
            sb0_max = float(np.max(sb0))
            sb0_range = sb0_max - sb0_min
            sc0 = sb0_range / 15.0 if sb0_range > 0 else 1.0
            mn0 = sb0_min / sc0 if sc0 > 0 else 0.0
            # We want: value = dall * sc0 * nibble - dmin * mn0
            # For simplicity in testing, set sc, mn as integers 0..63

            # Sub-block 1 (high nibble): values at indices [64*il+32 .. 64*il+63]
            sb1 = block_vals[64 * il + 32:64 * il + 64]
            sb1_min = float(np.min(sb1))
            sb1_max = float(np.max(sb1))
            sb1_range = sb1_max - sb1_min
            sc1 = sb1_range / 15.0 if sb1_range > 0 else 1.0
            mn1 = sb1_min / sc1 if sc1 > 0 else 0.0

            sub_scales.append((sc0, mn0, sc1, mn1))

        # For testing: use dall=1, dmin=0, sc=1, mn=0 → value = nibble
        # This means we just store the nibble values directly

        # Actually, let's do a proper pack with known dall, dmin, scales
        # Use dall = 0.1, dmin = 0.05, all sub-block sc = 1, mn = 0
        dall = np.float16(0.1)
        dmin = np.float16(0.0)  # simpler: no min offset

        # Build scales[12] with sc=1, mn=0 for all sub-blocks
        scales_bytes = bytearray(12)
        for j in range(8):
            sc_val = 1
            mn_val = 0
            if j < 4:
                scales_bytes[j] = (scales_bytes[j] & ~63) | (sc_val & 63)
                scales_bytes[j + 4] = (scales_bytes[j + 4] & ~63) | (mn_val & 63)
            else:
                # Encode sc in lower 4 bits of scales[j+4], upper 2 bits in scales[j-4]
                scales_bytes[j + 4] = (scales_bytes[j + 4] & 0xF0) | (sc_val & 0xF)
                scales_bytes[j - 4] = (scales_bytes[j - 4] & 0x3F) | (((sc_val >> 4) & 3) << 6)
                # Encode mn in upper 4 bits of scales[j+4], upper 2 bits in scales[j]
                scales_bytes[j + 4] = (scales_bytes[j + 4] & 0x0F) | ((mn_val & 0xF) << 4)
                scales_bytes[j] = (scales_bytes[j] & 0x3F) | (((mn_val >> 4) & 3) << 6)

        # Quantize values: value = dall * sc * nibble - dmin * mn
        # With sc=1, mn=0: value = dall * nibble
        # So nibble = round(value / dall), clamped to [0, 15]
        dall_f = float(dall)
        for il in range(4):
            for pos in range(32):
                # Low nibble → sub-block 2*il
                val = block_vals[64 * il + pos]
                nib = int(np.clip(np.round(val / dall_f), 0, 15))
                quantized_nibbles[64 * il + pos] = nib
            for pos in range(32):
                # High nibble → sub-block 2*il+1
                val = block_vals[64 * il + 32 + pos]
                nib = int(np.clip(np.round(val / dall_f), 0, 15))
                quantized_nibbles[64 * il + 32 + pos] = nib

        # Pack qs[128]: each byte = low_nibble | (high_nibble << 4)
        # Byte at qs[32*il + pos] = low_nibble(64*il+pos) | high_nibble(64*il+32+pos) << 4
        qs = bytearray(128)
        for il in range(4):
            for pos in range(32):
                low_nib = quantized_nibbles[64 * il + pos]
                high_nib = quantized_nibbles[64 * il + 32 + pos]
                qs[32 * il + pos] = (low_nib & 0xF) | ((high_nib & 0xF) << 4)

        # Pack block: half2 dm (dall, dmin) + scales[12] + qs[128]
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
                sc0, mn0 = get_scale_min_k4_ref(is_idx + 0, scales)
                sc1, mn1 = get_scale_min_k4_ref(is_idx + 1, scales)

                d1 = np.float16(dall) * np.float16(sc0)
                m1 = np.float16(dmin) * np.float16(mn0)
                d2 = np.float16(dall) * np.float16(sc1)
                m2 = np.float16(dmin) * np.float16(mn1)

                for pos in range(32):
                    qbyte = qs[32 * il + pos]
                    # Low nibble → sub-block is+0, output at 64*il + pos
                    low_nib = qbyte & 0xF
                    col0 = b * 256 + 64 * il + pos
                    output[row, col0] = np.float16(d1) * np.float16(low_nib) - np.float16(m1)

                    # High nibble → sub-block is+1, output at 64*il + 32 + pos
                    high_nib = (qbyte >> 4) & 0xF
                    col1 = b * 256 + 64 * il + 32 + pos
                    output[row, col1] = np.float16(d2) * np.float16(high_nib) - np.float16(m2)

    return output


# ── Tests ──

@pytest.mark.kernels_ci
class TestQ4_0Dequant:

    def test_basic_identity(self):
        """Scale=1 with values in [-7,7] range should produce d*(nibble-8)."""
        device = get_device()
        if device.type == "cpu":
            pytest.skip("Metal kernel requires MPS device")

        import dequant_gguf

        num_rows, num_cols = 2, 64  # 2 rows, 2 blocks of 32 each
        # Create values that quantize cleanly: d=1.0, values = -7..7 repeating
        values = np.tile(np.arange(-7, 9, dtype=np.float32), num_rows * num_cols // 16)
        values = values[:num_rows * num_cols].reshape(num_rows, num_cols)

        raw = pack_q4_0_blocks(values)
        expected = ref_dequant_q4_0(raw, num_rows, num_cols)

        W = torch.tensor(np.frombuffer(raw, dtype=np.int8).copy(),
                         dtype=torch.int8, device=device)
        W = W.reshape(num_rows, -1)

        result = dequant_gguf.dequantize_gguf(W, 2, num_rows, num_cols)
        result_cpu = result.cpu().to(torch.float32).numpy()
        expected_f32 = expected.astype(np.float32)

        np.testing.assert_allclose(result_cpu, expected_f32, atol=0.01, rtol=0.01)

    def test_random_values(self):
        """Random values should match reference."""
        device = get_device()
        if device.type == "cpu":
            pytest.skip("Metal kernel requires MPS device")

        import dequant_gguf

        num_rows, num_cols = 4, 128
        rng = np.random.RandomState(42)
        values = rng.randn(num_rows, num_cols).astype(np.float32) * 2.0

        raw = pack_q4_0_blocks(values)
        expected = ref_dequant_q4_0(raw, num_rows, num_cols)

        W = torch.tensor(np.frombuffer(raw, dtype=np.int8).copy(),
                         dtype=torch.int8, device=device)
        W = W.reshape(num_rows, -1)

        result = dequant_gguf.dequantize_gguf(W, 2, num_rows, num_cols)
        result_cpu = result.cpu().to(torch.float32).numpy()
        expected_f32 = expected.astype(np.float32)

        np.testing.assert_allclose(result_cpu, expected_f32, atol=0.01, rtol=0.01)


@pytest.mark.kernels_ci
class TestQ8_0Dequant:

    def test_basic_identity(self):
        """Simple values should dequantize correctly."""
        device = get_device()
        if device.type == "cpu":
            pytest.skip("Metal kernel requires MPS device")

        import dequant_gguf

        num_rows, num_cols = 2, 64
        values = np.tile(np.arange(-10, 22, dtype=np.float32), num_rows * num_cols // 32)
        values = values[:num_rows * num_cols].reshape(num_rows, num_cols)

        raw = pack_q8_0_blocks(values)
        expected = ref_dequant_q8_0(raw, num_rows, num_cols)

        W = torch.tensor(np.frombuffer(raw, dtype=np.int8).copy(),
                         dtype=torch.int8, device=device)
        W = W.reshape(num_rows, -1)

        result = dequant_gguf.dequantize_gguf(W, 8, num_rows, num_cols)
        result_cpu = result.cpu().to(torch.float32).numpy()
        expected_f32 = expected.astype(np.float32)

        np.testing.assert_allclose(result_cpu, expected_f32, atol=0.01, rtol=0.01)

    def test_random_values(self):
        """Random values should match reference."""
        device = get_device()
        if device.type == "cpu":
            pytest.skip("Metal kernel requires MPS device")

        import dequant_gguf

        num_rows, num_cols = 4, 128
        rng = np.random.RandomState(123)
        values = rng.randn(num_rows, num_cols).astype(np.float32) * 5.0

        raw = pack_q8_0_blocks(values)
        expected = ref_dequant_q8_0(raw, num_rows, num_cols)

        W = torch.tensor(np.frombuffer(raw, dtype=np.int8).copy(),
                         dtype=torch.int8, device=device)
        W = W.reshape(num_rows, -1)

        result = dequant_gguf.dequantize_gguf(W, 8, num_rows, num_cols)
        result_cpu = result.cpu().to(torch.float32).numpy()
        expected_f32 = expected.astype(np.float32)

        np.testing.assert_allclose(result_cpu, expected_f32, atol=0.01, rtol=0.01)


@pytest.mark.kernels_ci
class TestQ4_KDequant:

    def test_basic_identity(self):
        """Simple values with dall=0.1, dmin=0, sc=1, mn=0."""
        device = get_device()
        if device.type == "cpu":
            pytest.skip("Metal kernel requires MPS device")

        import dequant_gguf

        num_rows, num_cols = 1, 256
        # Values that are multiples of 0.1 (dall), range [0, 1.5]
        values = (np.arange(256, dtype=np.float32) % 16) * 0.1
        values = values.reshape(num_rows, num_cols)

        raw = pack_q4_k_blocks(values)
        expected = ref_dequant_q4_k(raw, num_rows, num_cols)

        W = torch.tensor(np.frombuffer(raw, dtype=np.int8).copy(),
                         dtype=torch.int8, device=device)
        W = W.reshape(num_rows, -1)

        result = dequant_gguf.dequantize_gguf(W, 12, num_rows, num_cols)
        result_cpu = result.cpu().to(torch.float32).numpy()
        expected_f32 = expected.astype(np.float32)

        np.testing.assert_allclose(result_cpu, expected_f32, atol=0.02, rtol=0.02)

    def test_larger_matrix(self):
        """Multi-row Q4_K dequantization."""
        device = get_device()
        if device.type == "cpu":
            pytest.skip("Metal kernel requires MPS device")

        import dequant_gguf

        num_rows, num_cols = 4, 512  # 4 rows, 2 blocks per row
        rng = np.random.RandomState(99)
        # Keep values in [0, 1.5] range for our simple pack function
        values = rng.uniform(0, 1.5, (num_rows, num_cols)).astype(np.float32)

        raw = pack_q4_k_blocks(values)
        expected = ref_dequant_q4_k(raw, num_rows, num_cols)

        W = torch.tensor(np.frombuffer(raw, dtype=np.int8).copy(),
                         dtype=torch.int8, device=device)
        W = W.reshape(num_rows, -1)

        result = dequant_gguf.dequantize_gguf(W, 12, num_rows, num_cols)
        result_cpu = result.cpu().to(torch.float32).numpy()
        expected_f32 = expected.astype(np.float32)

        np.testing.assert_allclose(result_cpu, expected_f32, atol=0.02, rtol=0.02)


@pytest.mark.kernels_ci
class TestGGUFDequantAgainstGGUFLib:
    """Compare Metal kernel output against the gguf Python library's dequantize."""

    def test_q4_0_vs_gguf_lib(self):
        """Q4_0: Metal vs gguf.dequantize reference."""
        device = get_device()
        if device.type == "cpu":
            pytest.skip("Metal kernel requires MPS device")

        try:
            from gguf import GGMLQuantizationType, dequantize
        except ImportError:
            pytest.skip("gguf library not installed")

        import dequant_gguf

        num_rows, num_cols = 4, 128
        rng = np.random.RandomState(77)
        values = rng.randn(num_rows, num_cols).astype(np.float32)

        raw = pack_q4_0_blocks(values)
        raw_np = np.frombuffer(raw, dtype=np.uint8)

        # gguf library reference
        blocks_per_row = num_cols // 32
        type_size = 18
        raw_reshaped = raw_np.reshape(num_rows, blocks_per_row * type_size)
        ref = dequantize(raw_reshaped, GGMLQuantizationType.Q4_0)

        # Metal kernel
        W = torch.tensor(np.frombuffer(raw, dtype=np.int8).copy(),
                         dtype=torch.int8, device=device)
        W = W.reshape(num_rows, -1)
        result = dequant_gguf.dequantize_gguf(W, 2, num_rows, num_cols)
        result_cpu = result.cpu().to(torch.float32).numpy()

        np.testing.assert_allclose(result_cpu, ref, atol=0.01, rtol=0.01)

    def test_q8_0_vs_gguf_lib(self):
        """Q8_0: Metal vs gguf.dequantize reference."""
        device = get_device()
        if device.type == "cpu":
            pytest.skip("Metal kernel requires MPS device")

        try:
            from gguf import GGMLQuantizationType, dequantize
        except ImportError:
            pytest.skip("gguf library not installed")

        import dequant_gguf

        num_rows, num_cols = 4, 128
        rng = np.random.RandomState(88)
        values = rng.randn(num_rows, num_cols).astype(np.float32) * 3.0

        raw = pack_q8_0_blocks(values)
        raw_np = np.frombuffer(raw, dtype=np.uint8)

        blocks_per_row = num_cols // 32
        type_size = 34
        raw_reshaped = raw_np.reshape(num_rows, blocks_per_row * type_size)
        ref = dequantize(raw_reshaped, GGMLQuantizationType.Q8_0)

        W = torch.tensor(np.frombuffer(raw, dtype=np.int8).copy(),
                         dtype=torch.int8, device=device)
        W = W.reshape(num_rows, -1)
        result = dequant_gguf.dequantize_gguf(W, 8, num_rows, num_cols)
        result_cpu = result.cpu().to(torch.float32).numpy()

        np.testing.assert_allclose(result_cpu, ref, atol=0.01, rtol=0.01)
