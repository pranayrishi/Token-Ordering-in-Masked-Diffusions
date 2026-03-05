"""
Evaluate Sudoku experiments.

Reproduces Table 2: Sudoku puzzle accuracy
Target values:
| Method                  | # Param | Accuracy |
|-------------------------|---------|----------|
| ARM (without ordering)  | 42M     | 1.27%    |
| ARM (with ordering)     | 42M     | 93.63%   |
| MDM (random)            | 6M      | 6.79%    |
| MDM (Top probability)   | 6M      | 60.87%   |
| MDM (Top prob. margin)  | 6M      | 94.21%   |

And Table 5: Hard Sudoku generalization
| Method                  | # Param | Accuracy |
|-------------------------|---------|----------|
| ARM (with ordering)     | 42M     | 32.57%   |
| MDM (random)            | 6M      | 3.62%    |
| MDM (Top probability)   | 6M      | 9.44%    |
| MDM (Top prob. margin)  | 6M      | 49.88%   |
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.architectures.mdm_model import create_mdm_model
from models.inference.mdm_inference import conditional_mdm_inference


def is_valid_sudoku(grid: np.ndarray) -> bool:
    """Check if a 9x9 Sudoku solution is valid."""
    grid = grid.reshape(9, 9)
    
    for i in range(9):
        row = grid[i, :]
        if len(set(row)) != 9 or set(row) != set(range(1, 10)):
            return False
    
    for j in range(9):
        col = grid[:, j]
        if len(set(col)) != 9 or set(col) != set(range(1, 10)):
            return False
    
    for box_row in range(3):
        for box_col in range(3):
            box = grid[box_row*3:(box_row+1)*3, box_col*3:(box_col+1)*3].flatten()
            if len(set(box)) != 9 or set(box) != set(range(1, 10)):
                return False
    
    return True


def load_mdm_model(checkpoint_path: str, config: dict, device: str = "cuda"):
    """Load trained MDM model."""
    model = create_mdm_model(
        vocab_size=config.get("vocab_size", 10),
        hidden_dim=config.get("hidden_dim", 256),
        num_layers=config.get("num_layers", 4),
        num_heads=config.get("num_heads", 4),
        max_seq_len=config.get("max_seq_len", 81),
        pos_embedding=config.get("pos_embedding", "learned"),
        mask_token_id=0,
    )
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    return model


def evaluate_mdm_sudoku(
    model,
    puzzles: np.ndarray,
    solutions: np.ndarray,
    strategy: str = "vanilla",
    num_steps: int = 50,
    gumbel_noise_coeff: float = 0.5,
    device: str = "cuda",
) -> dict:
    """
    Evaluate MDM on Sudoku puzzles.
    
    Returns:
        dict with accuracy and detailed results
    """
    model.eval()
    
    num_correct = 0
    num_valid = 0
    num_total = len(puzzles)
    
    for i in tqdm(range(num_total), desc=f"Evaluating {strategy}"):
        puzzle = torch.from_numpy(puzzles[i]).long()
        solution = torch.from_numpy(solutions[i]).long()
        
        output, correct = conditional_mdm_inference(
            model=model,
            puzzle=puzzle,
            solution=solution,
            strategy=strategy,
            num_steps=num_steps,
            mask_token_id=0,
            device=device,
            gumbel_noise_coeff=gumbel_noise_coeff,
            temperature=1.0,
        )
        
        if correct:
            num_correct += 1
        
        if is_valid_sudoku(output.cpu().numpy()):
            num_valid += 1
    
    return {
        "strategy": strategy,
        "num_correct": num_correct,
        "num_valid": num_valid,
        "num_total": num_total,
        "accuracy": num_correct / num_total,
        "accuracy_percent": 100.0 * num_correct / num_total,
        "validity_rate": num_valid / num_total,
        "validity_percent": 100.0 * num_valid / num_total,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Sudoku")
    parser.add_argument("--mdm_model", type=str, required=True)
    parser.add_argument("--test_data", type=str, required=True)
    parser.add_argument("--strategies", nargs="+", default=["vanilla", "top_prob", "top_prob_margin"])
    parser.add_argument("--num_steps", type=int, default=50)
    parser.add_argument("--gumbel_coeff", type=float, default=0.5)
    parser.add_argument("--max_puzzles", type=int, default=None)
    parser.add_argument("--output_file", type=str, default="results/sudoku_results.json")
    parser.add_argument("--device", type=str, default="cuda")
    
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--vocab_size", type=int, default=10)
    
    args = parser.parse_args()
    
    test_dir = Path(args.test_data)
    puzzles = np.load(test_dir / "puzzles.npy")
    solutions = np.load(test_dir / "solutions.npy")
    
    if args.max_puzzles:
        puzzles = puzzles[:args.max_puzzles]
        solutions = solutions[:args.max_puzzles]
    
    print(f"Loaded {len(puzzles)} puzzles")
    
    config = {
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "vocab_size": args.vocab_size,
        "max_seq_len": 81,
        "pos_embedding": "learned",
    }
    
    model = load_mdm_model(args.mdm_model, config, args.device)
    print(f"Loaded MDM from {args.mdm_model}")
    
    results = []
    for strategy in args.strategies:
        result = evaluate_mdm_sudoku(
            model=model,
            puzzles=puzzles,
            solutions=solutions,
            strategy=strategy,
            num_steps=args.num_steps,
            gumbel_noise_coeff=args.gumbel_coeff,
            device=args.device,
        )
        results.append(result)
        print(f"{strategy}: {result['accuracy_percent']:.2f}% (valid: {result['validity_percent']:.2f}%)")
    
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
