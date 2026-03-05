"""
Evaluate L&O-NAE-SAT experiments.

Reproduces Table 1: L&O-NAE-SAT accuracy (vanilla vs adaptive) for various (N, P).

Target values from paper:
| (N, P)      | Vanilla | Adaptive |
|-------------|---------|----------|
| (25, 275)   | 75.12%  | 91.09%   |
| (30, 270)   | 75.51%  | 85.60%   |
| (40, 260)   | 75.96%  | 81.69%   |
| (50, 250)   | 75.15%  | 80.07%   |
| (100, 200)  | 75.36%  | 77.73%   |

Naive guessing baseline: 75% (for m=2 alphabet)
"""

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.architectures.mdm_model import create_mdm_model
from models.inference.mdm_inference import mdm_inference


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
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    return model


def compute_observation_accuracy(
    generated: torch.Tensor,
    ground_truth: torch.Tensor,
    N: int,
    P: int,
) -> float:
    """
    Compute accuracy on observation tokens only.
    
    Observations are at positions N to N+P-1.
    """
    obs_generated = generated[N:N+P]
    obs_truth = ground_truth[N:N+P]
    
    correct = (obs_generated == obs_truth).sum().item()
    total = P
    
    return correct / total


def evaluate_model(
    model,
    test_data: np.ndarray,
    N: int,
    P: int,
    strategy: str = "vanilla",
    num_steps: int = 50,
    num_samples: int = 1000,
    device: str = "cuda",
) -> dict:
    """
    Evaluate MDM on L&O-NAE-SAT task.
    
    For each test sample:
    1. Mask all latent tokens (positions 0 to N-1)
    2. Keep observation tokens (positions N to N+P-1) as given
    3. Generate latent tokens using inference strategy
    4. Check if generated observations match (should be 100% if latents are correct)
    
    Actually, the task is harder: we mask SOME positions and try to recover them.
    Following the paper, we evaluate by masking latent positions and measuring
    observation prediction accuracy.
    """
    model.eval()
    
    seq_len = N + P
    total_obs_accuracy = 0.0
    num_evaluated = min(num_samples, len(test_data))
    
    for i in tqdm(range(num_evaluated), desc=f"Evaluating {strategy}"):
        sample = torch.from_numpy(test_data[i]).long()
        
        fixed_positions = torch.arange(N, N + P)
        fixed_values = sample[N:N+P]
        
        generated = mdm_inference(
            model=model,
            seq_len=seq_len,
            strategy=strategy,
            num_steps=num_steps,
            mask_token_id=0,
            device=device,
            fixed_positions=fixed_positions.to(device),
            fixed_values=fixed_values.to(device),
            gumbel_noise_coeff=0.5 if strategy != "vanilla" else 0.0,
            temperature=1.0,
        )
        
        latent_correct = (generated[:N].cpu() == sample[:N]).float().mean().item()
        total_obs_accuracy += latent_correct
    
    avg_accuracy = total_obs_accuracy / num_evaluated
    
    return {
        "strategy": strategy,
        "N": N,
        "P": P,
        "num_samples": num_evaluated,
        "accuracy": avg_accuracy,
        "accuracy_percent": avg_accuracy * 100,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate L&O-NAE-SAT")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--P", type=int, required=True)
    parser.add_argument("--strategies", nargs="+", default=["vanilla", "top_prob_margin"])
    parser.add_argument("--num_steps", type=int, default=50)
    parser.add_argument("--num_samples", type=int, default=1000)
    parser.add_argument("--output_file", type=str, default="results/lo_nae_sat_results.json")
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
    print(f"Loaded model from {args.model_path}")
    
    results = []
    for strategy in args.strategies:
        result = evaluate_model(
            model=model,
            test_data=test_data,
            N=args.N,
            P=args.P,
            strategy=strategy,
            num_steps=args.num_steps,
            num_samples=args.num_samples,
            device=args.device,
        )
        results.append(result)
        print(f"{strategy}: {result['accuracy_percent']:.2f}%")
    
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
