"""Pytest conftest — fixtures auto-injected by pytest."""

import pytest

from helpers import get_device


@pytest.fixture
def device():
    """Provide the best available compute device."""
    return get_device()
