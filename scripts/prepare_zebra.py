"""
Prepare Zebra (Einstein) puzzle dataset.

The Zebra puzzle involves 5 houses with 5 attributes each:
- Color: red, green, ivory, yellow, blue
- Nationality: Englishman, Spaniard, Ukrainian, Norwegian, Japanese
- Drink: coffee, tea, milk, orange juice, water
- Smoke: Old Gold, Kools, Chesterfields, Lucky Strike, Parliaments
- Pet: dog, snails, fox, horse, zebra

15 clues constrain the solution.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


ATTRIBUTES = {
    'color': ['red', 'green', 'ivory', 'yellow', 'blue'],
    'nationality': ['englishman', 'spaniard', 'ukrainian', 'norwegian', 'japanese'],
    'drink': ['coffee', 'tea', 'milk', 'orange_juice', 'water'],
    'smoke': ['old_gold', 'kools', 'chesterfields', 'lucky_strike', 'parliaments'],
    'pet': ['dog', 'snails', 'fox', 'horse', 'zebra'],
}

GROUND_TRUTH = [
    {'color': 'yellow', 'nationality': 'norwegian', 'drink': 'water', 'smoke': 'kools', 'pet': 'fox'},
    {'color': 'blue', 'nationality': 'ukrainian', 'drink': 'tea', 'smoke': 'chesterfields', 'pet': 'horse'},
    {'color': 'red', 'nationality': 'englishman', 'drink': 'milk', 'smoke': 'old_gold', 'pet': 'snails'},
    {'color': 'ivory', 'nationality': 'spaniard', 'drink': 'orange_juice', 'smoke': 'lucky_strike', 'pet': 'dog'},
    {'color': 'green', 'nationality': 'japanese', 'drink': 'coffee', 'smoke': 'parliaments', 'pet': 'zebra'},
]


def create_vocabulary() -> Tuple[Dict[str, int], Dict[int, str]]:
    """Create vocabulary mapping for Zebra puzzle tokens."""
    vocab = {'[MASK]': 0, '[PAD]': 1, '[SEP]': 2}
    
    idx = 3
    for attr_type, values in ATTRIBUTES.items():
        for value in values:
            token = f"{attr_type}:{value}"
            vocab[token] = idx
            idx += 1
    
    for i in range(5):
        vocab[f'house:{i+1}'] = idx
        idx += 1
    
    idx2token = {v: k for k, v in vocab.items()}
    
    return vocab, idx2token


def encode_solution(solution: List[Dict], vocab: Dict[str, int]) -> np.ndarray:
    """
    Encode the Zebra puzzle solution as a token sequence.
    
    Format: [house:1] [attr:val] [attr:val] ... [SEP] [house:2] ...
    """
    tokens = []
    
    for house_idx, house in enumerate(solution):
        tokens.append(vocab[f'house:{house_idx+1}'])
        
        for attr_type in ['color', 'nationality', 'drink', 'smoke', 'pet']:
            value = house[attr_type]
            token = f"{attr_type}:{value}"
            tokens.append(vocab[token])
        
        if house_idx < 4:
            tokens.append(vocab['[SEP]'])
    
    return np.array(tokens, dtype=np.int32)


def create_partial_puzzle(
    solution: np.ndarray,
    vocab: Dict[str, int],
    num_given: int = 10,
    seed: int = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a partial puzzle by masking some positions.
    
    Args:
        solution: full solution token sequence
        vocab: vocabulary mapping
        num_given: number of attribute tokens to reveal (not including house markers)
        seed: random seed
    
    Returns:
        puzzle: solution with some positions masked
        mask: boolean array (True = masked position)
    """
    if seed is not None:
        np.random.seed(seed)
    
    puzzle = solution.copy()
    mask = np.zeros(len(solution), dtype=bool)
    
    attr_positions = []
    for i, token in enumerate(solution):
        token_str = None
        for k, v in vocab.items():
            if v == token:
                token_str = k
                break
        if token_str and ':' in token_str and not token_str.startswith('house:'):
            attr_positions.append(i)
    
    num_to_mask = len(attr_positions) - num_given
    if num_to_mask > 0:
        mask_indices = np.random.choice(attr_positions, size=num_to_mask, replace=False)
        for idx in mask_indices:
            puzzle[idx] = vocab['[MASK]']
            mask[idx] = True
    
    return puzzle, mask


def generate_zebra_variants(
    num_samples: int,
    num_given_range: Tuple[int, int] = (5, 15),
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate multiple puzzle variants by varying which clues are given.
    """
    vocab, idx2token = create_vocabulary()
    
    solution = encode_solution(GROUND_TRUTH, vocab)
    
    puzzles = []
    solutions = []
    masks = []
    
    np.random.seed(seed)
    
    for i in range(num_samples):
        num_given = np.random.randint(num_given_range[0], num_given_range[1] + 1)
        puzzle, mask = create_partial_puzzle(solution, vocab, num_given, seed=seed + i)
        
        puzzles.append(puzzle)
        solutions.append(solution.copy())
        masks.append(mask)
    
    return np.array(puzzles), np.array(solutions), np.array(masks)


def main():
    parser = argparse.ArgumentParser(description="Prepare Zebra puzzle dataset")
    parser.add_argument("--output_dir", type=str, default="data/zebra")
    parser.add_argument("--num_train", type=int, default=10000)
    parser.add_argument("--num_test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    vocab, idx2token = create_vocabulary()
    
    print(f"Vocabulary size: {len(vocab)}")
    
    print(f"Generating {args.num_train} training samples...")
    train_puzzles, train_solutions, train_masks = generate_zebra_variants(
        args.num_train, seed=args.seed
    )
    
    print(f"Generating {args.num_test} test samples...")
    test_puzzles, test_solutions, test_masks = generate_zebra_variants(
        args.num_test, seed=args.seed + 1000000
    )
    
    train_dir = output_dir / "train"
    train_dir.mkdir(exist_ok=True)
    np.save(train_dir / "puzzles.npy", train_puzzles)
    np.save(train_dir / "solutions.npy", train_solutions)
    np.save(train_dir / "masks.npy", train_masks)
    
    test_dir = output_dir / "test"
    test_dir.mkdir(exist_ok=True)
    np.save(test_dir / "puzzles.npy", test_puzzles)
    np.save(test_dir / "solutions.npy", test_solutions)
    np.save(test_dir / "masks.npy", test_masks)
    
    with open(output_dir / "vocab.json", "w") as f:
        json.dump(vocab, f, indent=2)
    
    metadata = {
        "vocab_size": len(vocab),
        "seq_len": len(train_solutions[0]),
        "num_train": args.num_train,
        "num_test": args.num_test,
        "attributes": list(ATTRIBUTES.keys()),
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nDataset saved to {output_dir}")
    print(f"  Sequence length: {len(train_solutions[0])}")
    print(f"  Train samples: {len(train_puzzles)}")
    print(f"  Test samples: {len(test_puzzles)}")


if __name__ == "__main__":
    main()
