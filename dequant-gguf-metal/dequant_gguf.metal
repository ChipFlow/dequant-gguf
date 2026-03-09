#include <metal_stdlib>
using namespace metal;

// GGUF block layout constants (from ggml-common.h).
// Phase 1: Q4_0, Q8_0, Q4_K
// Phase 2: Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q5_K, Q6_K

// ── Block size (elements per block) and type size (bytes per block) ──
constant uint BLOCK_SIZE_Q4_0 = 32;
constant uint TYPE_SIZE_Q4_0  = 18;   // half d(2) + qs[16]

constant uint BLOCK_SIZE_Q4_1 = 32;
constant uint TYPE_SIZE_Q4_1  = 20;   // half2 dm(4) + qs[16]

constant uint BLOCK_SIZE_Q5_0 = 32;
constant uint TYPE_SIZE_Q5_0  = 22;   // half d(2) + qh[4] + qs[16]

constant uint BLOCK_SIZE_Q5_1 = 32;
constant uint TYPE_SIZE_Q5_1  = 24;   // half2 dm(4) + qh[4] + qs[16]

constant uint BLOCK_SIZE_Q8_0 = 32;
constant uint TYPE_SIZE_Q8_0  = 34;   // half d(2) + qs[32]

constant uint BLOCK_SIZE_Q2_K = 256;
constant uint TYPE_SIZE_Q2_K  = 84;   // scales[16] + qs[64] + half2 dm(4)

constant uint BLOCK_SIZE_Q3_K = 256;
constant uint TYPE_SIZE_Q3_K  = 110;  // hmask[32] + qs[64] + scales[12] + half d(2)

constant uint BLOCK_SIZE_Q4_K = 256;
constant uint TYPE_SIZE_Q4_K  = 144;  // half2 dm(4) + scales[12] + qs[128]

constant uint BLOCK_SIZE_Q5_K = 256;
constant uint TYPE_SIZE_Q5_K  = 176;  // half2 dm(4) + scales[12] + qh[32] + qs[128]

constant uint BLOCK_SIZE_Q6_K = 256;
constant uint TYPE_SIZE_Q6_K  = 210;  // ql[128] + qh[64] + scales[16] + half d(2)


// ── Common preamble: compute block pointer from gid ──
// All kernels share the pattern: gid → row, col → block pointer + elem_in_block
#define DEQUANT_PREAMBLE(BLOCK_SIZE, TYPE_SIZE)           \
    uint total = num_rows * num_cols;                     \
    if (gid >= total) return;                             \
    uint row = gid / num_cols;                            \
    uint col = gid % num_cols;                            \
    uint block_in_row = col / BLOCK_SIZE;                 \
    uint elem_in_block = col % BLOCK_SIZE;                \
    uint blocks_per_row = num_cols / BLOCK_SIZE;           \
    device const uchar *block = data +                    \
        (row * blocks_per_row + block_in_row) * TYPE_SIZE;


// ══════════════════════════════════════════════════════════
// Q4_0: block_q4_0 { half d; uint8_t qs[16]; }
// Split layout: elements 0..15 = low nibbles, 16..31 = high nibbles
// value = d * (nibble - 8)
// ══════════════════════════════════════════════════════════
kernel void dequantize_q4_0(
    device const uchar *data   [[buffer(0)]],
    device       half  *output [[buffer(1)]],
    constant     uint  &num_rows [[buffer(2)]],
    constant     uint  &num_cols [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    DEQUANT_PREAMBLE(BLOCK_SIZE_Q4_0, TYPE_SIZE_Q4_0)

    half d = *((device const half *)block);

    uint nibble;
    if (elem_in_block < 16) {
        nibble = block[2 + elem_in_block] & 0xF;
    } else {
        nibble = (block[2 + elem_in_block - 16] >> 4) & 0xF;
    }

    output[gid] = d * (half(nibble) - half(8));
}


// ══════════════════════════════════════════════════════════
// Q4_1: block_q4_1 { half2 dm; uint8_t qs[16]; }
// Split layout: elements 0..15 = low nibbles, 16..31 = high nibbles
// value = d * nibble + m
// ══════════════════════════════════════════════════════════
kernel void dequantize_q4_1(
    device const uchar *data   [[buffer(0)]],
    device       half  *output [[buffer(1)]],
    constant     uint  &num_rows [[buffer(2)]],
    constant     uint  &num_cols [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    DEQUANT_PREAMBLE(BLOCK_SIZE_Q4_1, TYPE_SIZE_Q4_1)

    half d = *((device const half *)(block + 0));
    half m = *((device const half *)(block + 2));

    uint nibble;
    if (elem_in_block < 16) {
        nibble = block[4 + elem_in_block] & 0xF;
    } else {
        nibble = (block[4 + elem_in_block - 16] >> 4) & 0xF;
    }

    output[gid] = d * half(nibble) + m;
}


// ══════════════════════════════════════════════════════════
// Q5_0: block_q5_0 { half d; uint8_t qh[4]; uint8_t qs[16]; }
// 5-bit: 4 bits from qs nibbles + 1 bit from qh bitmap
// Split layout: elements 0..15 = low nibbles, 16..31 = high nibbles
// qh is a 32-bit bitmap: bit e = 5th bit of element e
// value = d * (5bit_value - 16)
// ══════════════════════════════════════════════════════════
kernel void dequantize_q5_0(
    device const uchar *data   [[buffer(0)]],
    device       half  *output [[buffer(1)]],
    constant     uint  &num_rows [[buffer(2)]],
    constant     uint  &num_cols [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    DEQUANT_PREAMBLE(BLOCK_SIZE_Q5_0, TYPE_SIZE_Q5_0)

    half d = *((device const half *)block);

    // qh[4] at offset 2: reconstruct uint32 from bytes to avoid alignment issues
    uint qh = uint(block[2]) | (uint(block[3]) << 8) |
              (uint(block[4]) << 16) | (uint(block[5]) << 24);

    // qs[16] at offset 6
    device const uchar *qs = block + 6;

    // Extract 4-bit nibble from qs (split layout)
    uint nibble;
    if (elem_in_block < 16) {
        nibble = qs[elem_in_block] & 0xF;
    } else {
        nibble = (qs[elem_in_block - 16] >> 4) & 0xF;
    }

    // 5th bit from qh: bit at position elem_in_block
    uint high_bit = ((qh >> elem_in_block) & 1u) << 4;

    uint val = nibble | high_bit;
    output[gid] = d * (half(val) - half(16));
}


// ══════════════════════════════════════════════════════════
// Q5_1: block_q5_1 { half2 dm; uint8_t qh[4]; uint8_t qs[16]; }
// 5-bit with scale+offset: value = d * 5bit_value + m
// ══════════════════════════════════════════════════════════
kernel void dequantize_q5_1(
    device const uchar *data   [[buffer(0)]],
    device       half  *output [[buffer(1)]],
    constant     uint  &num_rows [[buffer(2)]],
    constant     uint  &num_cols [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    DEQUANT_PREAMBLE(BLOCK_SIZE_Q5_1, TYPE_SIZE_Q5_1)

    half d = *((device const half *)(block + 0));
    half m = *((device const half *)(block + 2));

    // qh[4] at offset 4: reconstruct uint32 from bytes to avoid alignment issues
    uint qh = uint(block[4]) | (uint(block[5]) << 8) |
              (uint(block[6]) << 16) | (uint(block[7]) << 24);

    // qs[16] at offset 8
    device const uchar *qs = block + 8;

    // Extract 4-bit nibble from qs (split layout)
    uint nibble;
    if (elem_in_block < 16) {
        nibble = qs[elem_in_block] & 0xF;
    } else {
        nibble = (qs[elem_in_block - 16] >> 4) & 0xF;
    }

    // 5th bit from qh: bit at position elem_in_block
    uint high_bit = ((qh >> elem_in_block) & 1u) << 4;

    uint val = nibble | high_bit;
    output[gid] = d * half(val) + m;
}


// ══════════════════════════════════════════════════════════
// Q8_0: block_q8_0 { half d; int8_t qs[32]; }
// value = d * qs[i]
// ══════════════════════════════════════════════════════════
kernel void dequantize_q8_0(
    device const uchar *data   [[buffer(0)]],
    device       half  *output [[buffer(1)]],
    constant     uint  &num_rows [[buffer(2)]],
    constant     uint  &num_cols [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    DEQUANT_PREAMBLE(BLOCK_SIZE_Q8_0, TYPE_SIZE_Q8_0)

    half d = *((device const half *)block);
    int8_t qs = *((device const int8_t *)(block + 2 + elem_in_block));

    output[gid] = d * half(qs);
}


// ══════════════════════════════════════════════════════════
// Q2_K: block_q2_K { uint8_t scales[16]; uint8_t qs[64]; half2 dm; }
// 2-bit quants with 4-bit sub-block scales/mins
// value = dall * (scale & 0xF) * 2bit_quant - dmin * (scale >> 4)
// ══════════════════════════════════════════════════════════
kernel void dequantize_q2_k(
    device const uchar *data   [[buffer(0)]],
    device       half  *output [[buffer(1)]],
    constant     uint  &num_rows [[buffer(2)]],
    constant     uint  &num_cols [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    DEQUANT_PREAMBLE(BLOCK_SIZE_Q2_K, TYPE_SIZE_Q2_K)

    // Layout: scales[16] at +0, qs[64] at +16, half2 dm at +80
    device const uchar *scales = block;
    device const uchar *qs = block + 16;
    half dall = *((device const half *)(block + 80));
    half dmin = *((device const half *)(block + 82));

    // 256 elements: 2 halves of 128, each half has 4 groups of 32
    // Per-element derivation from CUDA kernel:
    uint n = elem_in_block / 128;              // 0 or 1
    uint remainder = elem_in_block % 128;
    uint shift_idx = remainder / 32;           // 0..3 (which 2-bit shift)
    uint l = remainder % 32;                   // 0..31

    uint is = 8 * n + l / 16;
    uint scale_idx = is + 2 * shift_idx;

    uchar qs_byte = qs[32 * n + l];
    uint quant = (qs_byte >> (2 * shift_idx)) & 3;

    uchar sc_byte = scales[scale_idx];
    half val = dall * half(sc_byte & 0xF) * half(quant) - dmin * half(sc_byte >> 4);

    output[gid] = val;
}


// ══════════════════════════════════════════════════════════
// Q3_K helper: extract 6-bit scale from 12-byte packed array
// 16 x 6-bit values packed into 12 bytes (from CUDA dequantize.cuh)
// ══════════════════════════════════════════════════════════
inline uint get_scale_q3_k(uint is, device const uchar *scales) {
    uint us;
    if (is < 4) {
        us = (scales[is] & 0xF) | (((uint)(scales[is + 8] >> 0) & 3) << 4);
    } else if (is < 8) {
        us = (scales[is] & 0xF) | (((uint)(scales[is + 4] >> 2) & 3) << 4);
    } else if (is < 12) {
        us = ((scales[is - 8] >> 4) & 0xF) | (((uint)(scales[is] >> 4) & 3) << 4);
    } else {
        us = ((scales[is - 8] >> 4) & 0xF) | (((uint)(scales[is - 4] >> 6) & 3) << 4);
    }
    return us;
}


// ══════════════════════════════════════════════════════════
// Q3_K: block_q3_K { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; half d; }
// 3-bit: 2 bits from qs + 1 inverted bit from hmask
// value = d * (us - 32) * (q2bit - h_inv)
// ══════════════════════════════════════════════════════════
kernel void dequantize_q3_k(
    device const uchar *data   [[buffer(0)]],
    device       half  *output [[buffer(1)]],
    constant     uint  &num_rows [[buffer(2)]],
    constant     uint  &num_cols [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    DEQUANT_PREAMBLE(BLOCK_SIZE_Q3_K, TYPE_SIZE_Q3_K)

    // Layout: hmask[32] at +0, qs[64] at +32, scales[12] at +96, half d at +108
    device const uchar *hmask = block;
    device const uchar *qs = block + 32;
    device const uchar *scales = block + 96;
    half d_all = *((device const half *)(block + 108));

    // Per-element derivation from CUDA kernel:
    uint n = elem_in_block / 128;              // 0 or 1 (half of super-block)
    uint sub_in_half = (elem_in_block % 128) / 32;  // j = 0..3
    uint pos_in_sub = (elem_in_block % 128) % 32;   // l = 0..31

    uint m = 1u << (4 * n + sub_in_half);      // bitmask for hmask
    uint is0 = (pos_in_sub >= 16) ? 1u : 0u;
    uint is = 8 * n + 2 * sub_in_half + is0;   // scale index
    uint shift = 2 * sub_in_half;              // shift for 2-bit extraction

    // Extract 6-bit scale, bias by -32 for signed range
    uint us = get_scale_q3_k(is, scales);
    half dl = d_all * half((int)us - 32);

    // Extract 2-bit quant from qs
    uchar qs_byte = qs[32 * n + pos_in_sub];
    uint q_2bit = (qs_byte >> shift) & 3;

    // High bit from hmask (INVERTED: set = 0, clear = 4)
    uint h_bit = (hmask[pos_in_sub] & m) ? 0u : 4u;

    output[gid] = dl * half((int)q_2bit - (int)h_bit);
}


// ══════════════════════════════════════════════════════════
// get_scale_min_k4 helper (shared by Q4_K and Q5_K)
// 6-bit scales and mins packed in 12-byte array
// ══════════════════════════════════════════════════════════
inline void get_scale_min_k4(uint j, device const uchar *scales,
                             thread uint &sc, thread uint &mn) {
    if (j < 4) {
        sc = scales[j] & 63;
        mn = scales[j + 4] & 63;
    } else {
        sc = (scales[j + 4] & 0xF) | ((uint)(scales[j - 4] >> 6) << 4);
        mn = (scales[j + 4] >> 4)  | ((uint)(scales[j]     >> 6) << 4);
    }
}


// ══════════════════════════════════════════════════════════
// Q4_K: block_q4_K { half2 dm; uint8_t scales[12]; uint8_t qs[128]; }
// 4-bit K-quant with 6-bit sub-block scales/mins
// value = dall * sc * nibble - dmin * mn
// ══════════════════════════════════════════════════════════
kernel void dequantize_q4_k(
    device const uchar *data   [[buffer(0)]],
    device       half  *output [[buffer(1)]],
    constant     uint  &num_rows [[buffer(2)]],
    constant     uint  &num_cols [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    DEQUANT_PREAMBLE(BLOCK_SIZE_Q4_K, TYPE_SIZE_Q4_K)

    half dall = *((device const half *)(block + 0));
    half dmin = *((device const half *)(block + 2));
    device const uchar *scales = block + 4;
    device const uchar *qs = block + 16;

    uint il = elem_in_block / 64;      // 0..3 (sub-block pair)
    uint pos_in_pair = elem_in_block % 64;
    uint is = 2 * il;

    uint sc0, mn0, sc1, mn1;
    get_scale_min_k4(is + 0, scales, sc0, mn0);
    get_scale_min_k4(is + 1, scales, sc1, mn1);

    half d1 = dall * half(sc0);
    half m1 = dmin * half(mn0);
    half d2 = dall * half(sc1);
    half m2 = dmin * half(mn1);

    if (pos_in_pair < 32) {
        uchar qbyte = qs[32 * il + pos_in_pair];
        uint nibble = qbyte & 0xF;
        output[gid] = d1 * half(nibble) - m1;
    } else {
        uint offset = pos_in_pair - 32;
        uchar qbyte = qs[32 * il + offset];
        uint nibble = (qbyte >> 4) & 0xF;
        output[gid] = d2 * half(nibble) - m2;
    }
}


// ══════════════════════════════════════════════════════════
// Q5_K: block_q5_K { half2 dm; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; }
// 5-bit K-quant: 4 bits from qs + 1 bit from qh
// value = dall * sc * 5bit_quant - dmin * mn
// ══════════════════════════════════════════════════════════
kernel void dequantize_q5_k(
    device const uchar *data   [[buffer(0)]],
    device       half  *output [[buffer(1)]],
    constant     uint  &num_rows [[buffer(2)]],
    constant     uint  &num_cols [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    DEQUANT_PREAMBLE(BLOCK_SIZE_Q5_K, TYPE_SIZE_Q5_K)

    // Layout: half2 dm(4) + scales[12](12) + qh[32](32) + qs[128](128) = 176 bytes
    half dall = *((device const half *)(block + 0));
    half dmin = *((device const half *)(block + 2));
    device const uchar *scales = block + 4;
    device const uchar *qh = block + 16;
    device const uchar *qs = block + 48;

    // 256 elements = 4 groups of 64
    uint il = elem_in_block / 64;      // 0..3
    uint pos_in_pair = elem_in_block % 64;
    uint is = 2 * il;

    uint hm_low  = 1u << (2 * il);      // high-bit mask for low nibble
    uint hm_high = 1u << (2 * il + 1);  // high-bit mask for high nibble

    if (pos_in_pair < 32) {
        // Low nibble side → sub-block is+0
        uint sc_val, mn_val;
        get_scale_min_k4(is + 0, scales, sc_val, mn_val);
        half d1 = dall * half(sc_val);
        half m1 = dmin * half(mn_val);

        uchar ql_byte = qs[32 * il + pos_in_pair];
        uchar qh_byte = qh[pos_in_pair];
        uint nibble = ql_byte & 0xF;
        uint high = (qh_byte & hm_low) ? 16u : 0u;
        output[gid] = d1 * half(nibble + high) - m1;
    } else {
        // High nibble side → sub-block is+1
        uint offset = pos_in_pair - 32;
        uint sc_val, mn_val;
        get_scale_min_k4(is + 1, scales, sc_val, mn_val);
        half d2 = dall * half(sc_val);
        half m2 = dmin * half(mn_val);

        uchar ql_byte = qs[32 * il + offset];
        uchar qh_byte = qh[offset];
        uint nibble = (ql_byte >> 4) & 0xF;
        uint high = (qh_byte & hm_high) ? 16u : 0u;
        output[gid] = d2 * half(nibble + high) - m2;
    }
}


// ══════════════════════════════════════════════════════════
// Q6_K: block_q6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; half d; }
// 6-bit: 4 bits from ql + 2 bits from qh, signed int8 scales
// value = d * scale * (6bit_quant - 32)
// ══════════════════════════════════════════════════════════
kernel void dequantize_q6_k(
    device const uchar *data   [[buffer(0)]],
    device       half  *output [[buffer(1)]],
    constant     uint  &num_rows [[buffer(2)]],
    constant     uint  &num_cols [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    DEQUANT_PREAMBLE(BLOCK_SIZE_Q6_K, TYPE_SIZE_Q6_K)

    // Layout: ql[128] at +0, qh[64] at +128, scales[16] at +192, half d at +208
    device const uchar *ql = block;
    device const uchar *qh = block + 128;
    device const char  *scales = (device const char *)(block + 192);  // signed int8!
    half d = *((device const half *)(block + 208));

    // 256 elements organized as: ip(0..1) x slot(0..3) x il(0..31)
    // element = 128*ip + 32*slot + il
    uint ip = elem_in_block / 128;             // 0 or 1
    uint remainder = elem_in_block % 128;
    uint slot = remainder / 32;                // 0..3
    uint il = remainder % 32;                  // 0..31

    uint is = 8 * ip + il / 16;               // base scale index
    uint scale_idx = is + 2 * slot;

    uchar qh_byte = qh[32 * ip + il];

    // Extract 4-bit nibble from ql and 2-bit high from qh based on slot
    uint ql_nibble;
    uint qh_bits;
    switch (slot) {
        case 0:
            ql_nibble = ql[64 * ip + il] & 0xF;
            qh_bits = (qh_byte >> 0) & 3;
            break;
        case 1:
            ql_nibble = ql[64 * ip + 32 + il] & 0xF;
            qh_bits = (qh_byte >> 2) & 3;
            break;
        case 2:
            ql_nibble = (ql[64 * ip + il] >> 4) & 0xF;
            qh_bits = (qh_byte >> 4) & 3;
            break;
        default: // case 3
            ql_nibble = (ql[64 * ip + 32 + il] >> 4) & 0xF;
            qh_bits = (qh_byte >> 6) & 3;
            break;
    }

    uint quant_6bit = ql_nibble | (qh_bits << 4);
    int8_t sc = scales[scale_idx];

    output[gid] = d * half(sc) * (half((int)quant_6bit) - half(32));
}
