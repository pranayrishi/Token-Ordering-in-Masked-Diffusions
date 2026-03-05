"""
Generate L&O-NAE-SAT synthetic distribution data.

From Section 3.3:
- N latent tokens, P observation tokens, N + P = L
- Latent tokens: sampled uniformly from {1, ..., m}
- Each observation O_j = NAE(x_{i1}, x_{i2}, x_{i3}) for pre-fixed triples
- NAE(x1, x2, x3) = 1 - 1[x1 = x2 = x3]

Key insight: m=2 (binary) gives 75% naive guessing accuracy (matches Table 1).
"""

import argparse
import os
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm


def generate_lo_nae_sat_dataset(
    N: int,
    P: int,
    m: int,
    num_samples: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate L&O-NAE-SAT distribution samples.
    
    Args:
        N: number of latent tokens
        P: number of observation tokens  
        m: alphabet size (vocabulary size for latent tokens)
        num_samples: number of samples to generate
        seed: random seed
    
    Returns:
        data: np.array of shape (num_samples, N+P)
              - First N positions: latent tokens (values in {1,...,m})
              - Next P positions: observation tokens (values in {0,1})
        triples: np.array of shape (P, 3) - the fixed triples used
    """
    rng = np.random.RandomState(seed)
    
    triples = np.zeros((P, 3), dtype=np.int64)
    for j in range(P):
        triples[j] = rng.choice(N, size=3, replace=True)
    
    data = np.zeros((num_samples, N + P), dtype=np.int64)
    
    for s in tqdm(range(num_samples), desc=f"Generating N={N}, P={P}"):
        latents = rng.randint(1, m + 1, size=N)
        data[s, :N] = latents
        
        for j in range(P):
            i1, i2, i3 = triples[j]
            nae_value = 1 - int(latents[i1] == latents[i2] == latents[i3])
            data[s, N + j] = nae_value
    
    return data, triples


def compute_naive_accuracy(m: int) -> float:
    """
    Compute naive guessing accuracy for NAE predicate.
    
    P(NAE=1) = 1 - P(all equal)
    P(all equal) = m * (1/m)^3 = 1/m^2
    P(NAE=1) = 1 - 1/m^2
    
    For m=2: P(NAE=1) = 1 - 1/4 = 0.75 (75%)
    For m=3: P(NAE=1) = 1 - 1/9 ≈ 0.889 (89%)
    """
    return 1.0 - 1.0 / (m ** 2)


def main():
    parser = argparse.ArgumentParser(description="Generate L&O-NAE-SAT data")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["20,280", "25,275", "30,270", "40,260", "50,250", "100,200"],
        help="N,P configurations as comma-separated pairs"
    )
    parser.add_argument("--alphabet_size", type=int, default=2, help="Alphabet size m")
    parser.add_argument("--num_train", type=int, default=100000, help="Training samples")
    parser.add_argument("--num_test", type=int, default=10000, help="Test samples")
    parser.add_argument("--output_dir", type=str, default="data/lo_nae_sat")
    parser.add_argument("--pad_to_seq_len", type=int, default=512, help="Pad sequences to this length")
    parser.add_argument("--pad_token", type=int, default=2, help="Token value for padding")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Alphabet size m = {args.alphabet_size}")
    print(f"Naive guessing accuracy: {compute_naive_accuracy(args.alphabet_size):.2%}")
    
    for config in args.configs:
        N, P = map(int, config.split(","))
        L = N + P
        
        print(f"\n=== Generating N={N}, P={P} (L={L}) ===")
        
        config_dir = output_dir / f"N{N}_P{P}"
        config_dir.mkdir(parents=True, exist_ok=True)
        
        train_data, triples = generate_lo_nae_sat_dataset(
            N=N, P=P, m=args.alphabet_size,
            num_samples=args.num_train,
            seed=args.seed
        )
        
        test_data, _ = generate_lo_nae_sat_dataset(
            N=N, P=P, m=args.alphabet_size,
            num_samples=args.num_test,
            seed=args.seed + 1000
        )
        
        if args.pad_to_seq_len > L:
            pad_length = args.pad_to_seq_len - L
            train_pad = np.full((args.num_train, pad_length), args.pad_token, dtype=np.int64)
            test_pad = np.full((args.num_test, pad_length), args.pad_token, dtype=np.int64)
            train_data = np.concatenate([train_data, train_pad], axis=1)
            test_data = np.concatenate([test_data, test_pad], axis=1)
            print(f"Padded to sequence length {args.pad_to_seq_len}")
        
        np.save(config_dir / "train_data.npy", train_data)
        np.save(config_dir / "test_data.npy", test_data)
        np.save(config_dir / "triples.npy", triples)
        
        metadata = {
            "N": N,
            "P": P,
            "L": L,
            "m": args.alphabet_size,
            "num_train": args.num_train,
            "num_test": args.num_test,
            "pad_to_seq_len": args.pad_to_seq_len,
            "pad_token": args.pad_token,
            "naive_accuracy": compute_naive_accuracy(args.alphabet_size),
            "seed": args.seed,
        }
        with open(config_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Saved to {config_dir}")
        print(f"  Train shape: {train_data.shape}")
        print(f"  Test shape: {test_data.shape}")
        
        nae_values = train_data[:, N:N+P].flatten()
        empirical_nae_rate = nae_values.mean()
        print(f"  Empirical NAE=1 rate: {empirical_nae_rate:.4f} (expected: {compute_naive_accuracy(args.alphabet_size):.4f})")


if __name__ == "__main__":
    main()
