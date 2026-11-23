"""Device / dtype helpers shared by the model steps (imported lazily, so torch is only
needed on the machine that actually runs the models)."""
import gc

import torch


def get_device():
    """Return "cuda" when a GPU is visible, else "cpu"."""
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_half_dtype():
    """fp16 on GPU; fp32 on CPU, where half precision is not supported by most ops."""
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


def get_bf16_dtype():
    """bf16 on GPU (VLMs are trained in bf16); fp32 on CPU."""
    if torch.cuda.is_available():
        return torch.bfloat16
    return torch.float32


def make_generator(seed):
    """CPU random generator: gives the same noise on any machine for the same seed."""
    return torch.Generator(device="cpu").manual_seed(seed)


def free_gpu_memory():
    """Release cached GPU memory after a model has been deleted."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
