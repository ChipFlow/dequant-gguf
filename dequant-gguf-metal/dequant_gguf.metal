#include <metal_stdlib>
using namespace metal;

// GGUF block layout constants (from ggml-common.h).
// Q4_0: half d (2B) + uint8_t qs[16] (16B) = 18 bytes, 32 values/block
// Q8_0: half d (2B) + int8_t  qs[32] (32B) = 34 bytes, 32 values/block
// Q4_K: half2 dm (4B) + uint8_t scales[12] (12B) + uint8_t qs[128] (128B) = 144 bytes, 256 values/block

constant uint BLOCK_SIZE_Q4_0 = 32;
constant uint TYPE_SIZE_Q4_0  = 18;

constant uint BLOCK_SIZE_Q8_0 = 32;
constant uint TYPE_SIZE_Q8_0  = 34;

constant uint BLOCK_SIZE_Q4_K = 256;
constant uint TYPE_SIZE_Q4_K  = 144;

// ── Q4_0 ──
// block_q4_0 { half d; uint8_t qs[16]; }
// qs packs 2 nibbles/byte: low nibble = element 2*i, high nibble = element 2*i+1
// value = d * (nibble - 8)
kernel void dequantize_q4_0(
    device const uchar *data   [[buffer(0)]],
    device       half  *output [[buffer(1)]],
    constant     uint  &num_rows [[buffer(2)]],
    constant     uint  &num_cols [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = num_rows * num_cols;
    if (gid >= total) return;

    uint row = gid / num_cols;
    uint col = gid % num_cols;

    // Each block produces 32 values
    uint block_in_row = col / BLOCK_SIZE_Q4_0;
    uint elem_in_block = col % BLOCK_SIZE_Q4_0;

    // Calculate number of blocks per row
    uint blocks_per_row = num_cols / BLOCK_SIZE_Q4_0;

    // Pointer to this block's raw bytes
    device const uchar *block = data + (row * blocks_per_row + block_in_row) * TYPE_SIZE_Q4_0;

    // First 2 bytes: half d (scale)
    half d = *((device const half *)block);

    // Bytes 2..17: qs[16], each byte has 2 nibbles
    uint byte_idx = elem_in_block / 2;
    uchar qbyte = block[2 + byte_idx];
    uint nibble;
    if (elem_in_block % 2 == 0) {
        nibble = qbyte & 0xF;        // low nibble
    } else {
        nibble = (qbyte >> 4) & 0xF;  // high nibble
    }

    output[gid] = d * (half(nibble) - half(8));
}

// ── Q8_0 ──
// block_q8_0 { half d; int8_t qs[32]; }
// value = d * qs[i]
kernel void dequantize_q8_0(
    device const uchar *data   [[buffer(0)]],
    device       half  *output [[buffer(1)]],
    constant     uint  &num_rows [[buffer(2)]],
    constant     uint  &num_cols [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = num_rows * num_cols;
    if (gid >= total) return;

    uint row = gid / num_cols;
    uint col = gid % num_cols;

    uint block_in_row = col / BLOCK_SIZE_Q8_0;
    uint elem_in_block = col % BLOCK_SIZE_Q8_0;
    uint blocks_per_row = num_cols / BLOCK_SIZE_Q8_0;

    device const uchar *block = data + (row * blocks_per_row + block_in_row) * TYPE_SIZE_Q8_0;

    // First 2 bytes: half d
    half d = *((device const half *)block);

    // Bytes 2..33: int8_t qs[32]
    int8_t qs = *((device const int8_t *)(block + 2 + elem_in_block));

    output[gid] = d * half(qs);
}

// ── Q4_K helper: get_scale_min_k4 ──
// Ported from CUDA dequantize.cuh.
// The 12-byte scales array encodes 6-bit sub-block scales and mins for
// 8 sub-blocks (256/32). j = sub-block index [0..7].
//   j < 4: d = scales[j] & 63,      m = scales[j+4] & 63
//   j >= 4: d = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4)
//           m = (scales[j+4] >>  4) | ((scales[j]   >> 6) << 4)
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

// ── Q4_K ──
// block_q4_K { half2 dm; uint8_t scales[12]; uint8_t qs[128]; }
// dm.x = super-block scale (dall), dm.y = super-block min (dmin)
// 256 values per super-block, organized as 8 sub-blocks of 32 values.
// Each sub-block has a 6-bit scale and 6-bit min extracted from scales[12].
// qs[128] stores 256 x 4-bit values (2 nibbles/byte).
// Layout: qs[0..63] stores low nibbles for sub-blocks 0-3 (values 0..127),
//         qs[0..63] upper nibbles are for sub-blocks 4-7 (values 128..255).
//         Wait, no — let me re-read the CUDA kernel more carefully.
//
// CUDA kernel: for thread tid, il = tid/8 (0..3), ir = tid%8 (0..7)
//   y = output + i*256 + 64*il + 4*ir
//   q = x[i].qs + 32*il + 4*ir
//   is = 2*il (sub-block pair index)
//   get_scale_min_k4(is+0) → d1, m1  (sub-block 2*il)
//   get_scale_min_k4(is+1) → d2, m2  (sub-block 2*il+1)
//   for l in 0..3:
//     y[l+0]  = dall * sc * (q[l] & 0xF) - dmin * m     // low nibble → sub-block is+0
//     y[l+32] = dall * sc * (q[l] >> 4)  - dmin * m      // high nibble → sub-block is+1
//
// So in sub-block pair il:
//   - qs bytes at offset 32*il cover 32 bytes (64 nibbles)
//   - Low nibbles → 32 values for sub-block 2*il, at output offsets 64*il + [0..31]
//   - High nibbles → 32 values for sub-block 2*il+1, at output offsets 64*il + [32..63]
kernel void dequantize_q4_k(
    device const uchar *data   [[buffer(0)]],
    device       half  *output [[buffer(1)]],
    constant     uint  &num_rows [[buffer(2)]],
    constant     uint  &num_cols [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = num_rows * num_cols;
    if (gid >= total) return;

    uint row = gid / num_cols;
    uint col = gid % num_cols;

    uint block_in_row = col / BLOCK_SIZE_Q4_K;
    uint elem_in_block = col % BLOCK_SIZE_Q4_K;
    uint blocks_per_row = num_cols / BLOCK_SIZE_Q4_K;

    device const uchar *block = data + (row * blocks_per_row + block_in_row) * TYPE_SIZE_Q4_K;

    // half2 dm at offset 0: dall = low half, dmin = high half
    half dall = *((device const half *)(block + 0));
    half dmin = *((device const half *)(block + 2));

    // scales[12] at offset 4
    device const uchar *scales = block + 4;

    // qs[128] at offset 16
    device const uchar *qs = block + 16;

    // Determine which sub-block pair (il) and position within it
    // 256 values = 4 pairs of 64 values each
    uint il = elem_in_block / 64;  // 0..3 (sub-block pair)
    uint pos_in_pair = elem_in_block % 64;

    uint is = 2 * il;  // sub-block pair index

    uint sc0, mn0, sc1, mn1;
    get_scale_min_k4(is + 0, scales, sc0, mn0);
    get_scale_min_k4(is + 1, scales, sc1, mn1);

    half d1 = dall * half(sc0);
    half m1 = dmin * half(mn0);
    half d2 = dall * half(sc1);
    half m2 = dmin * half(mn1);

    if (pos_in_pair < 32) {
        // Low nibble → sub-block is+0
        uchar qbyte = qs[32 * il + pos_in_pair];
        uint nibble = qbyte & 0xF;
        output[gid] = d1 * half(nibble) - m1;
    } else {
        // High nibble → sub-block is+1
        uint offset = pos_in_pair - 32;
        uchar qbyte = qs[32 * il + offset];
        uint nibble = (qbyte >> 4) & 0xF;
        output[gid] = d2 * half(nibble) - m2;
    }
}
