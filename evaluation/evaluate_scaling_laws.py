"""
Evaluate scaling law experiments (Figure 2 Left).

IsoFLOP analysis from Appendix C.1 (citing Hoffmann et al. 2022):
- For a given FLOPs budget C, vary model size
- Set training iterations so total tokens = C / (6 × N_params)
- For each compute budget, pick the model size achieving lowest validation loss
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))


def compute_flops(num_params: int, num_tokens: int) -> float:
    """
    Compute approximate FLOPs for training.
    
    Using the Chinchilla formula: FLOPs ≈ 6 * N * D
    where N = non-embedding parameters, D = number of tokens
    """
    return 6 * num_params * num_tokens


def find_best_model_per_flops(
    results_dir: Path,
    model_type: str,
) -> List[Dict]:
    """
    Find the best model (lowest val loss) for each FLOPs budget.
    """
    best_per_flops = {}
    
    for checkpoint_dir in results_dir.glob(f"{model_type}_*"):
        history_file = checkpoint_dir / "training_history.json"
        if not history_file.exists():
            continue
        
        with open(history_file) as f:
            history = json.load(f)
        
        if not history.get('val_loss'):
            continue
        
        final_val_loss = history['val_loss'][-1]
        
        config_file = checkpoint_dir / "config.json"
        if config_file.exists():
            with open(config_file) as f:
                config = json.load(f)
            num_params = config.get('num_params', 0)
            num_tokens = config.get('num_tokens', 0)
            flops = compute_flops(num_params, num_tokens)
        else:
            parts = checkpoint_dir.name.split('_')
            flops = float(parts[-1]) if len(parts) > 1 else 0
        
        flops_bucket = round(np.log10(flops + 1), 1)
        
        if flops_bucket not in best_per_flops or final_val_loss < best_per_flops[flops_bucket]['val_loss']:
            best_per_flops[flops_bucket] = {
                'flops': flops,
                'val_loss': final_val_loss,
                'checkpoint_dir': str(checkpoint_dir),
            }
    
    sorted_results = sorted(best_per_flops.values(), key=lambda x: x['flops'])
    return sorted_results


def main():
    parser = argparse.ArgumentParser(description="Evaluate scaling laws")
    parser.add_argument("--models_dir", type=str, default="models/scaling_laws")
    parser.add_argument("--data_dir", type=str, default="data/slimpajama")
    parser.add_argument("--output_file", type=str, default="results/scaling_laws.json")
    args = parser.parse_args()
    
    models_dir = Path(args.models_dir)
    
    results = {}
    
    for model_type in ['ar', 'mdm', 'pi_uniform', 'pi_closer', 'pi_much_closer']:
        type_results = find_best_model_per_flops(models_dir, model_type)
        results[model_type] = type_results
        print(f"{model_type}: {len(type_results)} compute points")
    
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")
    
    print("\n=== Summary ===")
    for model_type, type_results in results.items():
        if type_results:
            best = min(type_results, key=lambda x: x['val_loss'])
            print(f"{model_type}: best val_loss = {best['val_loss']:.4f} at {best['flops']:.2e} FLOPs")


if __name__ == "__main__":
    main()
