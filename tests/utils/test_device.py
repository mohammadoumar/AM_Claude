import torch
from argmining.utils.device import get_device, use_quantization

def test_get_device_returns_string():
    device = get_device()
    assert device in ("cuda", "mps", "cpu")

def test_use_quantization_only_on_cuda():
    device = get_device()
    if device == "cuda":
        assert use_quantization() is True
    else:
        assert use_quantization() is False
