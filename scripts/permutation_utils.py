"""
Permutation sampling utilities for π-learner experiments.

From Appendix C.1:
- "identity": π = identity (standard ARM)
- "uniform": π ~ Uniform(S_L) (approximates MDM training)
- "closer": Start from identity, apply L/10 random swaps
- "much_closer": Start from identity, apply sqrt(L) random swaps

Background: L*log(L) swaps gives distribution close to Uniform(S_L)
(Bormashenko, 2011: "A coupling argument for the random transposition walk").
"""

import numpy as np
from typing import Literal


def sample_permutation(
    L: int,
    distribution: Literal["identity", "uniform", "closer", "much_closer"] = "uniform",
    seed: int = None,
) -> np.ndarray:
    """
    Sample a permutation from one of the distributions described in the paper.
    
    Args:
        L: sequence length
        distribution: one of "identity", "uniform", "closer", "much_closer"
        seed: random seed for reproducibility
    
    Returns:
        perm: np.ndarray of shape (L,) representing the permutation
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random
    
    perm = np.arange(L)
    
    if distribution == "identity":
        return perm
    
    if distribution == "uniform":
        rng.shuffle(perm)
        return perm
    
    if distribution == "closer":
        num_swaps = L // 10
    elif distribution == "much_closer":
        num_swaps = int(np.sqrt(L))
    else:
        raise ValueError(f"Unknown distribution: {distribution}")
    
    for _ in range(num_swaps):
        i, j = rng.choice(L, size=2, replace=False)
        perm[i], perm[j] = perm[j], perm[i]
    
    return perm


def compute_permutation_distance(perm: np.ndarray) -> dict:
    """
    Compute various distance metrics for a permutation from identity.
    
    Returns:
        dict with:
        - kendall_tau: number of inversions (0 for identity)
        - displacement: sum of |perm[i] - i|
        - num_fixed_points: number of positions where perm[i] == i
    """
    L = len(perm)
    
    inversions = 0
    for i in range(L):
        for j in range(i + 1, L):
            if perm[i] > perm[j]:
                inversions += 1
    
    displacement = np.sum(np.abs(perm - np.arange(L)))
    
    fixed_points = np.sum(perm == np.arange(L))
    
    return {
        "kendall_tau": inversions,
        "max_kendall_tau": L * (L - 1) // 2,
        "normalized_kendall_tau": inversions / (L * (L - 1) // 2) if L > 1 else 0,
        "displacement": int(displacement),
        "num_fixed_points": int(fixed_points),
        "fraction_fixed": fixed_points / L,
    }


def sample_multiple_permutations(
    L: int,
    distribution: str,
    num_samples: int = 3,
    base_seed: int = 42,
) -> list[np.ndarray]:
    """
    Sample multiple permutations from the same distribution.
    
    Used for π-learner experiments where we train 3 models per distribution.
    """
    perms = []
    for i in range(num_samples):
        perm = sample_permutation(L, distribution, seed=base_seed + i)
        perms.append(perm)
    return perms


if __name__ == "__main__":
    L = 2048
    print(f"Sequence length L = {L}")
    print()
    
    for dist in ["identity", "much_closer", "closer", "uniform"]:
        perm = sample_permutation(L, dist, seed=42)
        metrics = compute_permutation_distance(perm)
        print(f"{dist:15s}: "
              f"inversions={metrics['kendall_tau']:,} "
              f"({metrics['normalized_kendall_tau']:.3f}), "
              f"fixed_points={metrics['num_fixed_points']}")
