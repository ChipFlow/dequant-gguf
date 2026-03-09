"""Shared test utilities for Metal kernel tests."""

import pytest
import torch


# ── Device detection ──


def get_device():
    """Get the best available compute device."""
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def skip_if_no_metal():
    """Skip test if MPS device is not available."""
    if get_device().type != "mps":
        pytest.skip("Metal kernel requires MPS device")


# ── Tolerance helpers ──

DEFAULT_TOLERANCES = {
    torch.float32: {"atol": 1e-5, "rtol": 1e-5},
    torch.float16: {"atol": 1e-3, "rtol": 1e-3},
    torch.bfloat16: {"atol": 1e-2, "rtol": 1.6e-2},
}


def get_tolerances(dtype):
    """Get atol/rtol for a given dtype."""
    return DEFAULT_TOLERANCES.get(dtype, {"atol": 0.1, "rtol": 0.1})


# ── Fixtures ──


@pytest.fixture
def device():
    """Provide the best available compute device."""
    return get_device()
