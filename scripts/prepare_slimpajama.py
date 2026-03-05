"""
Prepare SlimPajama dataset for scaling law experiments.

From Section 3.2:
- Use GPT-2 tokenizer (vocab size 50257)
- Sequence length L = 2048
- Pack documents into fixed-length sequences
"""

import argparse
import os
from pathlib import Path
from typing import Iterator

import numpy as np
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description="Prepare SlimPajama dataset")
    parser.add_argument("--output_dir", type=str, default="data/slimpajama")
    parser.add_argument("--tokenizer", type=str, default="gpt2")
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--num_tokens", type=str, default="1B", 
                        help="Number of tokens to process (e.g., 1B, 10B)")
    parser.add_argument("--streaming", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        from datasets import load_dataset
        from transformers import AutoTokenizer
    except ImportError:
        print("Please install: pip install datasets transformers")
        return
    
    print(f"Loading tokenizer: {args.tokenizer}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    suffix_map = {'B': 1e9, 'M': 1e6, 'K': 1e3}
    num_str = args.num_tokens.upper()
    if num_str[-1] in suffix_map:
        target_tokens = int(float(num_str[:-1]) * suffix_map[num_str[-1]])
    else:
        target_tokens = int(num_str)
    
    print(f"Target tokens: {target_tokens:,}")
    print(f"Sequence length: {args.seq_len}")
    
    print("Loading SlimPajama dataset (streaming)...")
    try:
        dataset = load_dataset(
            "cerebras/SlimPajama-627B",
            split="train",
            streaming=args.streaming
        )
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("\nCreating synthetic placeholder data for testing...")
        create_placeholder_data(output_dir, args.seq_len, target_tokens, tokenizer)
        return
    
    all_tokens = []
    total_tokens = 0
    
    pbar = tqdm(total=target_tokens, desc="Processing tokens", unit="tok")
    
    for example in dataset:
        text = example.get('text', '')
        if not text:
            continue
        
        tokens = tokenizer.encode(text, add_special_tokens=False)
        all_tokens.extend(tokens)
        total_tokens += len(tokens)
        pbar.update(len(tokens))
        
        if total_tokens >= target_tokens:
            break
    
    pbar.close()
    
    all_tokens = np.array(all_tokens[:target_tokens], dtype=np.int32)
    
    num_sequences = len(all_tokens) // args.seq_len
    all_tokens = all_tokens[:num_sequences * args.seq_len]
    sequences = all_tokens.reshape(num_sequences, args.seq_len)
    
    np.random.seed(args.seed)
    indices = np.random.permutation(num_sequences)
    sequences = sequences[indices]
    
    train_size = int(0.99 * num_sequences)
    train_data = sequences[:train_size]
    val_data = sequences[train_size:]
    
    np.save(output_dir / "train_data.npy", train_data)
    np.save(output_dir / "test_data.npy", val_data)
    
    metadata = {
        "tokenizer": args.tokenizer,
        "vocab_size": len(tokenizer),
        "seq_len": args.seq_len,
        "num_train_sequences": len(train_data),
        "num_val_sequences": len(val_data),
        "total_tokens": int(len(train_data) * args.seq_len + len(val_data) * args.seq_len),
    }
    
    import json
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nDataset saved to {output_dir}")
    print(f"  Train sequences: {len(train_data):,}")
    print(f"  Val sequences: {len(val_data):,}")
    print(f"  Total tokens: {metadata['total_tokens']:,}")


def create_placeholder_data(output_dir: Path, seq_len: int, target_tokens: int, tokenizer):
    """Create placeholder data when SlimPajama is not available."""
    num_sequences = min(10000, target_tokens // seq_len)
    
    vocab_size = len(tokenizer)
    
    np.random.seed(42)
    sequences = np.random.randint(1, vocab_size, size=(num_sequences, seq_len), dtype=np.int32)
    
    train_size = int(0.99 * num_sequences)
    train_data = sequences[:train_size]
    val_data = sequences[train_size:]
    
    np.save(output_dir / "train_data.npy", train_data)
    np.save(output_dir / "test_data.npy", val_data)
    
    import json
    metadata = {
        "tokenizer": "gpt2",
        "vocab_size": vocab_size,
        "seq_len": seq_len,
        "num_train_sequences": len(train_data),
        "num_val_sequences": len(val_data),
        "total_tokens": int(len(train_data) * seq_len + len(val_data) * seq_len),
        "is_placeholder": True,
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Placeholder data saved to {output_dir}")
    print(f"  Train sequences: {len(train_data):,}")
    print(f"  Val sequences: {len(val_data):,}")


if __name__ == "__main__":
    main()
