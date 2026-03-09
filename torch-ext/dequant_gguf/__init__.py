import torch

from ._ops import ops


def dequantize_gguf(
    W: torch.Tensor,
    quant_type: int,
    m: int,
    n: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Dequantize GGUF-packed weights to fp16.

    Supports Q4_0 (type 2), Q8_0 (type 8), Q4_K (type 12).

    Args:
        W: raw packed weight bytes as int8 tensor [rows, type_size_bytes]
        quant_type: GGML quantization type ID
        m: number of output rows
        n: number of output columns (unpacked elements per row)
        dtype: output dtype (default: torch.float16)

    Returns:
        [m, n] dequantized weight matrix
    """
    return ops.dequantize_gguf(W, quant_type, m, n, dtype)


__all__ = ["dequantize_gguf", "ops"]
