"""
Evaluation metrics for MDM and ARM experiments.
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional


def compute_accuracy(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> float:
    """
    Compute token-level accuracy.
    
    Args:
        predictions: (batch_size, seq_len) or (seq_len,) predicted tokens
        targets: same shape as predictions, ground truth tokens
        mask: optional mask (True = include in accuracy calculation)
    
    Returns:
        accuracy: fraction of correct predictions
    """
    correct = (predictions == targets)
    
    if mask is not None:
        correct = correct & mask
        total = mask.sum().item()
        num_correct = correct.sum().item()
    else:
        total = correct.numel()
        num_correct = correct.sum().item()
    
    if total == 0:
        return 0.0
    
    return num_correct / total


def compute_perplexity(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    reduction: str = "mean",
) -> float:
    """
    Compute perplexity from model logits.
    
    PPL = exp(cross_entropy_loss)
    
    Args:
        logits: (batch_size, seq_len, vocab_size) model outputs
        targets: (batch_size, seq_len) ground truth tokens
        mask: optional mask (True = include in calculation)
        reduction: "mean" or "sum"
    
    Returns:
        perplexity
    """
    batch_size, seq_len, vocab_size = logits.shape
    
    logits_flat = logits.view(-1, vocab_size)
    targets_flat = targets.view(-1)
    
    if mask is not None:
        mask_flat = mask.view(-1)
        logits_flat = logits_flat[mask_flat]
        targets_flat = targets_flat[mask_flat]
    
    loss = F.cross_entropy(logits_flat, targets_flat, reduction=reduction)
    
    return torch.exp(loss).item()


def compute_bits_per_byte(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_bytes: int,
) -> float:
    """
    Compute bits per byte (BPB) metric.
    
    BPB = cross_entropy_loss / log(2) / (num_tokens / num_bytes)
    
    Args:
        logits: (batch_size, seq_len, vocab_size)
        targets: (batch_size, seq_len)
        num_bytes: total number of bytes in the original text
    
    Returns:
        bits per byte
    """
    batch_size, seq_len, vocab_size = logits.shape
    
    logits_flat = logits.view(-1, vocab_size)
    targets_flat = targets.view(-1)
    
    loss = F.cross_entropy(logits_flat, targets_flat, reduction='sum')
    
    total_bits = loss.item() / np.log(2)
    
    return total_bits / num_bytes


def compute_top_k_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    k: int = 5,
    mask: Optional[torch.Tensor] = None,
) -> float:
    """
    Compute top-k accuracy.
    
    Args:
        logits: (batch_size, seq_len, vocab_size)
        targets: (batch_size, seq_len)
        k: number of top predictions to consider
        mask: optional mask
    
    Returns:
        top-k accuracy
    """
    batch_size, seq_len, vocab_size = logits.shape
    
    _, top_k_preds = torch.topk(logits, k, dim=-1)
    
    targets_expanded = targets.unsqueeze(-1).expand_as(top_k_preds)
    correct = (top_k_preds == targets_expanded).any(dim=-1)
    
    if mask is not None:
        correct = correct & mask
        total = mask.sum().item()
        num_correct = correct.sum().item()
    else:
        total = correct.numel()
        num_correct = correct.sum().item()
    
    if total == 0:
        return 0.0
    
    return num_correct / total


def compute_puzzle_accuracy(
    generated_solutions: torch.Tensor,
    ground_truth: torch.Tensor,
    puzzles: Optional[torch.Tensor] = None,
    mask_token_id: int = 0,
) -> dict:
    """
    Compute puzzle-level metrics.
    
    Args:
        generated_solutions: (num_puzzles, seq_len)
        ground_truth: (num_puzzles, seq_len)
        puzzles: optional (num_puzzles, seq_len) original puzzles
        mask_token_id: token ID for masked positions
    
    Returns:
        dict with accuracy metrics
    """
    num_puzzles = len(generated_solutions)
    
    puzzle_correct = (generated_solutions == ground_truth).all(dim=-1)
    puzzle_accuracy = puzzle_correct.float().mean().item()
    
    token_correct = (generated_solutions == ground_truth).float().mean().item()
    
    if puzzles is not None:
        masked_positions = (puzzles == mask_token_id)
        masked_correct = ((generated_solutions == ground_truth) & masked_positions).sum()
        masked_total = masked_positions.sum()
        masked_accuracy = (masked_correct / masked_total).item() if masked_total > 0 else 0.0
    else:
        masked_accuracy = token_correct
    
    return {
        "puzzle_accuracy": puzzle_accuracy,
        "puzzle_accuracy_percent": puzzle_accuracy * 100,
        "token_accuracy": token_correct,
        "masked_token_accuracy": masked_accuracy,
        "num_puzzles": num_puzzles,
        "num_correct": puzzle_correct.sum().item(),
    }


def compute_generation_diversity(
    samples: torch.Tensor,
    vocab_size: int,
) -> dict:
    """
    Compute diversity metrics for generated samples.
    
    Args:
        samples: (num_samples, seq_len) generated sequences
        vocab_size: vocabulary size
    
    Returns:
        dict with diversity metrics
    """
    flat_samples = samples.flatten()
    
    unique_tokens = torch.unique(flat_samples)
    token_coverage = len(unique_tokens) / vocab_size
    
    counts = torch.bincount(flat_samples, minlength=vocab_size).float()
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    entropy = -(probs * torch.log(probs)).sum().item()
    
    unique_sequences = len(torch.unique(samples, dim=0))
    sequence_diversity = unique_sequences / len(samples)
    
    return {
        "token_coverage": token_coverage,
        "entropy": entropy,
        "max_entropy": np.log(vocab_size),
        "normalized_entropy": entropy / np.log(vocab_size),
        "sequence_diversity": sequence_diversity,
        "unique_sequences": unique_sequences,
        "total_sequences": len(samples),
    }
