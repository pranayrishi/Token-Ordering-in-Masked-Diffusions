"""
Evaluate L&O-NAE-SAT error imbalance (Figure 2 Right Bottom).

From Appendix C.2.1:
- Distribution: L&O-NAE-SAT with (N=20, P=280), m=2
- Model: 19M MDM with RoPE, max sequence length 512
- Train MDM for 2×10³ iterations
- Train proxy Bayes-optimal MDM for 5×10⁴ iterations

Error measurement:
For each ℓ ∈ [1, N-1], randomly mask ℓ latent positions and ℓ*(P/N) observation positions.
Measure prediction error at each position compared to proxy (Bayes-optimal approximation).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.architectures.mdm_model import create_mdm_model


def load_model(checkpoint_path: str, config: dict, device: str = "cuda"):
    """Load trained MDM model from checkpoint."""
    model = create_mdm_model(
        vocab_size=config.get("vocab_size", 4),
        hidden_dim=config.get("hidden_dim", 512),
        num_layers=config.get("num_layers", 6),
        num_heads=config.get("num_heads", 8),
        max_seq_len=config.get("max_seq_len", 512),
        pos_embedding=config.get("pos_embedding", "rope"),
        mask_token_id=0,
    )
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    return model


def measure_error_imbalance(
    model,
    proxy_model,
    data: np.ndarray,
    N: int,
    P: int,
    ell: int = 11,
    num_trials: int = 1000,
    device: str = "cuda",
) -> np.ndarray:
    """
    Measure prediction error imbalance across positions.
    
    For each trial:
    1. Sample x0 from data
    2. Randomly mask ell latent positions
    3. Randomly mask ell * (P/N) observation positions
    4. Compute squared error between model and proxy log-probabilities
    
    Args:
        model: trained MDM (2K iterations)
        proxy_model: proxy Bayes-optimal MDM (50K iterations)
        data: test data array
        N: number of latent tokens
        P: number of observation tokens
        ell: number of latent positions to mask
        num_trials: number of trials for averaging
    
    Returns:
        errors: (N+P,) array of average squared errors per position
    """
    model.eval()
    proxy_model.eval()
    
    errors = np.zeros(N + P)
    position_counts = np.zeros(N + P)
    
    obs_mask_count = max(1, int(ell * P / N))
    
    for trial in tqdm(range(num_trials), desc=f"Measuring error (ell={ell})"):
        idx = np.random.randint(len(data))
        x0 = torch.from_numpy(data[idx]).long().to(device)
        
        latent_mask_indices = np.random.choice(N, size=ell, replace=False)
        obs_mask_indices = np.random.choice(
            range(N, N + P), 
            size=min(obs_mask_count, P), 
            replace=False
        )
        
        mask_indices = np.concatenate([latent_mask_indices, obs_mask_indices])
        
        x_masked = x0.clone()
        x_masked[mask_indices] = 0
        
        with torch.no_grad():
            logits_model = model(x_masked.unsqueeze(0))
            logits_proxy = proxy_model(x_masked.unsqueeze(0))
        
        for idx in mask_indices:
            log_p_model = F.log_softmax(logits_model[0, idx], dim=-1)
            log_p_proxy = F.log_softmax(logits_proxy[0, idx], dim=-1)
            
            true_token = x0[idx].item()
            if true_token < len(log_p_model):
                err = (log_p_model[true_token] - log_p_proxy[true_token]).item() ** 2
                errors[idx] += err
                position_counts[idx] += 1
    
    position_counts = np.maximum(position_counts, 1)
    errors = errors / position_counts
    
    return errors


def main():
    parser = argparse.ArgumentParser(description="Evaluate error imbalance")
    parser.add_argument("--model_path", type=str, required=True, help="Path to 2K-iteration model")
    parser.add_argument("--proxy_path", type=str, required=True, help="Path to 50K-iteration proxy model")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--N", type=int, default=20)
    parser.add_argument("--P", type=int, default=280)
    parser.add_argument("--ell", type=int, default=11)
    parser.add_argument("--num_trials", type=int, default=1000)
    parser.add_argument("--output_file", type=str, default="results/error_imbalance.json")
    parser.add_argument("--device", type=str, default="cuda")
    
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--vocab_size", type=int, default=4)
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    test_data = np.load(data_dir / "test_data.npy")
    print(f"Loaded {len(test_data)} test samples")
    
    config = {
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "max_seq_len": args.max_seq_len,
        "vocab_size": args.vocab_size,
        "pos_embedding": "rope",
    }
    
    model = load_model(args.model_path, config, args.device)
    proxy_model = load_model(args.proxy_path, config, args.device)
    print(f"Loaded models from {args.model_path} and {args.proxy_path}")
    
    errors = measure_error_imbalance(
        model=model,
        proxy_model=proxy_model,
        data=test_data,
        N=args.N,
        P=args.P,
        ell=args.ell,
        num_trials=args.num_trials,
        device=args.device,
    )
    
    results = {
        "N": args.N,
        "P": args.P,
        "ell": args.ell,
        "num_trials": args.num_trials,
        "errors": errors.tolist(),
        "latent_mean_error": float(errors[:args.N].mean()),
        "observation_mean_error": float(errors[args.N:args.N+args.P].mean()),
    }
    
    print(f"\nLatent positions mean error: {results['latent_mean_error']:.6f}")
    print(f"Observation positions mean error: {results['observation_mean_error']:.6f}")
    
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
