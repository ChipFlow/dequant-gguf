"""Re-export from kernels_test_utils for backward compatibility."""

from kernels_test_utils import (
    DEFAULT_TOLERANCES,
    fp8_allclose,
    get_device,
    get_tolerances,
    skip_if_no_gpu as skip_if_no_metal,
)

__all__ = [
    "DEFAULT_TOLERANCES",
    "fp8_allclose",
    "get_device",
    "get_tolerances",
    "skip_if_no_metal",
]
