"""
Device utilities for cross-platform training.

Supports:
- CUDA (NVIDIA GPUs)
- MPS (Apple Silicon - M1/M2/M3)
- CPU (fallback)
"""

import torch


def get_best_device(preferred: str = "auto") -> str:
    """
    Get the best available device for training.
    
    Args:
        preferred: "auto", "cuda", "mps", or "cpu"
    
    Returns:
        Device string for torch
    """
    if preferred == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    elif preferred == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        print("Warning: CUDA requested but not available, falling back to CPU")
        return "cpu"
    elif preferred == "mps":
        if torch.backends.mps.is_available():
            return "mps"
        print("Warning: MPS requested but not available, falling back to CPU")
        return "cpu"
    else:
        return "cpu"


def get_device_info() -> dict:
    """Get information about available devices."""
    info = {
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "best_device": get_best_device("auto"),
    }
    
    if info["cuda_available"]:
        info["cuda_device_count"] = torch.cuda.device_count()
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
    
    return info


def print_device_info():
    """Print device information."""
    info = get_device_info()
    print("=" * 50)
    print("Device Information")
    print("=" * 50)
    print(f"  CUDA available: {info['cuda_available']}")
    print(f"  MPS available (Apple Silicon): {info['mps_available']}")
    print(f"  Best device: {info['best_device']}")
    if info.get("cuda_device_name"):
        print(f"  CUDA device: {info['cuda_device_name']}")
    print("=" * 50)


if __name__ == "__main__":
    print_device_info()
