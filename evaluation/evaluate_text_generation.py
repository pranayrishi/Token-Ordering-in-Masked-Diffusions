"""
Evaluate text generation quality (Figure 3).

From Appendix D.1.2:
- Generate text samples from MDM using vanilla and adaptive inference
- Evaluate using an external LLM (LLaMA-2 7B) as evaluator
- Compute Generative Perplexity: GenPPL = exp(-mean(log-likelihood per token))
- Compute Entropy of generated text
"""

import argparse
import json
from pathlib import Path
from typing import List, Dict

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.architectures.mdm_model import create_mdm_model
from models.inference.mdm_inference import mdm_inference


def load_mdm_model(checkpoint_path: str, config: dict, device: str = "cuda"):
    """Load trained MDM model."""
    model = create_mdm_model(
        vocab_size=config.get("vocab_size", 50258),
        hidden_dim=config.get("hidden_dim", 2048),
        num_layers=config.get("num_layers", 24),
        num_heads=config.get("num_heads", 16),
        max_seq_len=config.get("max_seq_len", 2048),
        pos_embedding=config.get("pos_embedding", "learned"),
        mask_token_id=0,
    )
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    return model


def generate_samples(
    model,
    num_samples: int,
    seq_len: int,
    strategy: str = "vanilla",
    num_steps: int = 1000,
    device: str = "cuda",
    gumbel_noise_coeff: float = 0.0,
) -> torch.Tensor:
    """Generate text samples from MDM."""
    model.eval()
    
    samples = []
    
    for _ in tqdm(range(num_samples), desc=f"Generating ({strategy})"):
        sample = mdm_inference(
            model=model,
            seq_len=seq_len,
            strategy=strategy,
            num_steps=num_steps,
            mask_token_id=0,
            device=device,
            gumbel_noise_coeff=gumbel_noise_coeff,
            temperature=1.0,
        )
        samples.append(sample.cpu())
    
    return torch.stack(samples)


def compute_entropy(samples: torch.Tensor, vocab_size: int) -> float:
    """
    Compute empirical entropy of generated samples.
    
    H = -sum(p(x) log p(x)) where p(x) is token frequency
    """
    flat_samples = samples.flatten()
    
    counts = torch.bincount(flat_samples, minlength=vocab_size).float()
    probs = counts / counts.sum()
    
    probs = probs[probs > 0]
    entropy = -(probs * torch.log(probs)).sum().item()
    
    return entropy


def compute_gen_ppl_with_evaluator(
    samples: torch.Tensor,
    evaluator_model,
    evaluator_tokenizer,
    device: str = "cuda",
) -> float:
    """
    Compute generative perplexity using an external evaluator model.
    
    GenPPL = exp(-mean(log p_evaluator(x)))
    """
    total_log_prob = 0.0
    total_tokens = 0
    
    for sample in tqdm(samples, desc="Computing GenPPL"):
        text = evaluator_tokenizer.decode(sample.tolist(), skip_special_tokens=True)
        
        inputs = evaluator_tokenizer(text, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = evaluator_model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss.item()
        
        seq_len = inputs["input_ids"].shape[1]
        total_log_prob -= loss * seq_len
        total_tokens += seq_len
    
    avg_log_prob = total_log_prob / total_tokens
    gen_ppl = np.exp(-avg_log_prob)
    
    return gen_ppl


def compute_gen_ppl_self(
    samples: torch.Tensor,
    model,
    device: str = "cuda",
) -> float:
    """
    Compute generative perplexity using the MDM model itself.
    
    This is a proxy when external evaluator is not available.
    """
    total_loss = 0.0
    num_samples = len(samples)
    
    for sample in tqdm(samples, desc="Computing self-PPL"):
        sample = sample.unsqueeze(0).to(device)
        
        with torch.no_grad():
            logits = model(sample)
            
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                sample.view(-1),
                reduction='mean'
            )
            total_loss += loss.item()
    
    avg_loss = total_loss / num_samples
    gen_ppl = np.exp(avg_loss)
    
    return gen_ppl


def main():
    parser = argparse.ArgumentParser(description="Evaluate text generation")
    parser.add_argument("--mdm_model", type=str, required=True)
    parser.add_argument("--strategies", nargs="+", default=["vanilla", "top_prob_margin"])
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--num_steps_list", nargs="+", type=int, 
                        default=[250, 500, 750, 1000, 1250, 1500, 1750, 2000])
    parser.add_argument("--use_external_evaluator", action="store_true")
    parser.add_argument("--evaluator_model", type=str, default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--device", type=str, default="cuda")
    
    parser.add_argument("--hidden_dim", type=int, default=2048)
    parser.add_argument("--num_layers", type=int, default=24)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--vocab_size", type=int, default=50258)
    parser.add_argument("--max_seq_len", type=int, default=2048)
    
    args = parser.parse_args()
    
    config = {
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "vocab_size": args.vocab_size,
        "max_seq_len": args.max_seq_len,
        "pos_embedding": "learned",
    }
    
    model = load_mdm_model(args.mdm_model, config, args.device)
    print(f"Loaded MDM from {args.mdm_model}")
    
    evaluator_model = None
    evaluator_tokenizer = None
    
    if args.use_external_evaluator:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            print(f"Loading evaluator: {args.evaluator_model}")
            evaluator_tokenizer = AutoTokenizer.from_pretrained(args.evaluator_model)
            evaluator_model = AutoModelForCausalLM.from_pretrained(
                args.evaluator_model, torch_dtype=torch.float16
            ).to(args.device)
            evaluator_model.eval()
        except Exception as e:
            print(f"Could not load evaluator: {e}")
            print("Falling back to self-evaluation")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for num_steps in args.num_steps_list:
        print(f"\n=== Evaluating with {num_steps} steps ===")
        
        results = {}
        
        for strategy in args.strategies:
            print(f"\nStrategy: {strategy}")
            
            gumbel = 0.0 if strategy == "vanilla" else 0.5
            
            samples = generate_samples(
                model=model,
                num_samples=args.num_samples,
                seq_len=args.seq_len,
                strategy=strategy,
                num_steps=num_steps,
                device=args.device,
                gumbel_noise_coeff=gumbel,
            )
            
            entropy = compute_entropy(samples, args.vocab_size)
            
            if evaluator_model is not None:
                gen_ppl = compute_gen_ppl_with_evaluator(
                    samples, evaluator_model, evaluator_tokenizer, args.device
                )
            else:
                gen_ppl = compute_gen_ppl_self(samples, model, args.device)
            
            results[strategy] = {
                "gen_ppl": gen_ppl,
                "entropy": entropy,
                "num_samples": args.num_samples,
                "num_steps": num_steps,
            }
            
            print(f"  GenPPL: {gen_ppl:.2f}, Entropy: {entropy:.4f}")
        
        output_file = output_dir / f"figure3_steps{num_steps}.json"
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved {output_file}")


if __name__ == "__main__":
    main()
