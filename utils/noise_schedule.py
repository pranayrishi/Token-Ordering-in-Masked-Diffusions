"""
Noise schedule utilities for MDM training and inference.

From Section 2 of the paper:
- Linear noise schedule: α_t = 1 - t
- At time t, each token is independently masked with probability 1 - α_t = t
"""

import numpy as np
import torch
from typing import Union


def linear_noise_schedule(t: Union[float, torch.Tensor]) -> Union[float, torch.Tensor]:
    """
    Linear noise schedule: α_t = 1 - t
    
    Args:
        t: time step(s) in [0, 1]
    
    Returns:
        α_t: probability of keeping original token
    """
    return 1.0 - t


def get_mask_ratio(t: Union[float, torch.Tensor]) -> Union[float, torch.Tensor]:
    """
    Get masking probability at time t.
    
    mask_ratio = 1 - α_t = t
    
    Args:
        t: time step(s) in [0, 1]
    
    Returns:
        mask ratio (probability of masking each token)
    """
    return t


def sample_timesteps(
    batch_size: int,
    device: str = "cpu",
    min_t: float = 0.0,
    max_t: float = 1.0,
) -> torch.Tensor:
    """
    Sample random timesteps for training.
    
    Args:
        batch_size: number of timesteps to sample
        device: device for output tensor
        min_t: minimum timestep (default 0)
        max_t: maximum timestep (default 1)
    
    Returns:
        t: (batch_size,) tensor of timesteps
    """
    return torch.rand(batch_size, device=device) * (max_t - min_t) + min_t


def apply_noise(
    x: torch.Tensor,
    t: torch.Tensor,
    mask_token_id: int = 0,
) -> tuple:
    """
    Apply forward diffusion noise to sequences.
    
    For each position, independently mask with probability t.
    
    Args:
        x: (batch_size, seq_len) original token sequences
        t: (batch_size,) or scalar timestep(s)
        mask_token_id: token ID for [MASK]
    
    Returns:
        x_t: (batch_size, seq_len) noised sequences
        mask: (batch_size, seq_len) boolean mask (True = masked)
    """
    batch_size, seq_len = x.shape
    device = x.device
    
    if t.dim() == 0:
        t = t.expand(batch_size)
    
    mask_probs = t.unsqueeze(1).expand(batch_size, seq_len)
    
    mask = torch.rand(batch_size, seq_len, device=device) < mask_probs
    
    x_t = x.clone()
    x_t[mask] = mask_token_id
    
    return x_t, mask


def get_inference_timesteps(
    num_steps: int,
    schedule: str = "linear",
) -> np.ndarray:
    """
    Get timesteps for inference (reverse diffusion).
    
    Args:
        num_steps: number of denoising steps
        schedule: timestep schedule type
    
    Returns:
        timesteps: array from 1.0 to 0.0 (decreasing)
    """
    if schedule == "linear":
        return np.linspace(1.0, 0.0, num_steps + 1)[:-1]
    elif schedule == "cosine":
        s = 0.008
        steps = np.arange(num_steps + 1) / num_steps
        alphas = np.cos((steps + s) / (1 + s) * np.pi / 2) ** 2
        alphas = alphas / alphas[0]
        return 1.0 - alphas[:-1]
    else:
        return np.linspace(1.0, 0.0, num_steps + 1)[:-1]


def get_unmask_count(
    t_current: float,
    t_next: float,
    num_masked: int,
    total_positions: int,
) -> int:
    """
    Compute how many positions to unmask in this step.
    
    Based on the change in expected number of masked positions:
    E[masked at t] = t * total_positions
    
    Args:
        t_current: current timestep
        t_next: next timestep (should be smaller)
        num_masked: current number of masked positions
        total_positions: total sequence length
    
    Returns:
        number of positions to unmask
    """
    expected_current = t_current * total_positions
    expected_next = t_next * total_positions
    
    expected_unmask = expected_current - expected_next
    
    ratio = expected_unmask / max(expected_current, 1)
    num_to_unmask = int(np.ceil(ratio * num_masked))
    
    return min(num_to_unmask, num_masked)
