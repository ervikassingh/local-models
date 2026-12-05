"""Pick the best available torch device/dtype (CUDA > Apple MPS > CPU)."""

import torch


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_dtype(device: str | None = None) -> torch.dtype:
    """bf16 on CUDA, fp16 on MPS, fp32 on CPU."""
    device = device or get_device()
    if device == "cuda":
        return torch.bfloat16
    if device == "mps":
        return torch.float16
    return torch.float32
