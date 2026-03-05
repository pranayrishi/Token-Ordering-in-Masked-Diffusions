"""
Quick sanity check script to verify the implementation.

Validation checkpoints from Section 11 of the reproduction guide:
1. L&O-NAE-SAT naive accuracy = 75% (for m=2)
2. MDM loss converges on small dataset
3. Vanilla MDM < Adaptive MDM on test accuracy
4. Top prob margin >= Top prob
5. ARM with identity permutation is best on text
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_naive_accuracy():
    """Test 1: L&O-NAE-SAT naive accuracy should be ~75% for m=2."""
    print("\n=== Test 1: L&O-NAE-SAT Naive Accuracy ===")
    
    from scripts.generate_lo_nae_sat import compute_naive_accuracy
    
    m = 2
    naive_acc = compute_naive_accuracy(m)
    
    print(f"  m = {m}")
    print(f"  Naive accuracy = {naive_acc * 100:.2f}%")
    print(f"  Expected: 75.00%")
    
    assert abs(naive_acc - 0.75) < 0.01, f"Naive accuracy should be ~75%, got {naive_acc*100:.2f}%"
    print("  ✓ PASSED")
    return True


def test_model_creation():
    """Test 2: Verify model creation and forward pass."""
    print("\n=== Test 2: Model Creation ===")
    
    from models.architectures.mdm_model import create_mdm_model
    from models.architectures.arm_model import create_arm_model, create_pi_learner
    
    mdm = create_mdm_model(
        vocab_size=10,
        hidden_dim=64,
        num_layers=2,
        num_heads=2,
        max_seq_len=32,
        pos_embedding="learned",
        mask_token_id=0,
    )
    print(f"  MDM params: {mdm.get_num_params():,}")
    
    x = torch.randint(0, 10, (2, 32))
    logits = mdm(x)
    print(f"  MDM forward: input {x.shape} -> output {logits.shape}")
    assert logits.shape == (2, 32, 10)
    
    arm = create_arm_model(
        vocab_size=10,
        hidden_dim=64,
        num_layers=2,
        num_heads=2,
        max_seq_len=32,
        pos_embedding="learned",
    )
    print(f"  ARM params: {arm.get_num_params():,}")
    
    logits_arm = arm(x)
    print(f"  ARM forward: input {x.shape} -> output {logits_arm.shape}")
    assert logits_arm.shape == (2, 32, 10)
    
    permutation = np.arange(32)
    np.random.shuffle(permutation)
    pi_learner = create_pi_learner(
        vocab_size=10,
        hidden_dim=64,
        num_layers=2,
        num_heads=2,
        max_seq_len=32,
        permutation=permutation,
        pos_embedding="learned",
    )
    print(f"  PiLearner params: {pi_learner.get_num_params():,}")
    
    print("  ✓ PASSED")
    return True


def test_mdm_loss():
    """Test 3: MDM loss should be computable and reasonable."""
    print("\n=== Test 3: MDM Loss Computation ===")
    
    from models.architectures.mdm_model import create_mdm_model
    
    model = create_mdm_model(
        vocab_size=10,
        hidden_dim=64,
        num_layers=2,
        num_heads=2,
        max_seq_len=32,
        pos_embedding="learned",
        mask_token_id=0,
    )
    
    x = torch.randint(1, 10, (4, 32))
    
    loss = model.compute_loss(x, mask_schedule="uniform")
    print(f"  Loss value: {loss.item():.4f}")
    
    assert not torch.isnan(loss), "Loss should not be NaN"
    assert not torch.isinf(loss), "Loss should not be infinite"
    assert loss.item() > 0, "Loss should be positive"
    
    print("  ✓ PASSED")
    return True


def test_inference():
    """Test 4: MDM inference strategies should work."""
    print("\n=== Test 4: MDM Inference ===")
    
    from models.architectures.mdm_model import create_mdm_model
    from models.inference.mdm_inference import mdm_inference
    
    model = create_mdm_model(
        vocab_size=10,
        hidden_dim=64,
        num_layers=2,
        num_heads=2,
        max_seq_len=16,
        pos_embedding="learned",
        mask_token_id=0,
    )
    model.eval()
    
    device = "cpu"
    
    for strategy in ["vanilla", "top_prob", "top_prob_margin"]:
        output = mdm_inference(
            model=model,
            seq_len=16,
            strategy=strategy,
            num_steps=5,
            mask_token_id=0,
            device=device,
            gumbel_noise_coeff=0.5 if strategy != "vanilla" else 0.0,
        )
        print(f"  {strategy}: output shape = {output.shape}, "
              f"mask tokens = {(output == 0).sum().item()}")
        assert output.shape == (16,)
    
    print("  ✓ PASSED")
    return True


def test_noise_schedule():
    """Test 5: Noise schedule utilities."""
    print("\n=== Test 5: Noise Schedule ===")
    
    from utils.noise_schedule import linear_noise_schedule, apply_noise, get_mask_ratio
    
    t_values = [0.0, 0.25, 0.5, 0.75, 1.0]
    for t in t_values:
        alpha = linear_noise_schedule(t)
        mask_ratio = get_mask_ratio(t)
        print(f"  t={t}: α_t={alpha:.2f}, mask_ratio={mask_ratio:.2f}")
        assert abs(alpha - (1 - t)) < 1e-6
        assert abs(mask_ratio - t) < 1e-6
    
    x = torch.randint(1, 10, (8, 32))
    t = torch.tensor([0.5] * 8)
    x_noised, mask = apply_noise(x, t, mask_token_id=0)
    
    mask_frac = mask.float().mean().item()
    print(f"  Applied noise: mask fraction = {mask_frac:.2f} (expected ~0.50)")
    
    assert 0.3 < mask_frac < 0.7, f"Mask fraction should be ~0.5, got {mask_frac}"
    
    print("  ✓ PASSED")
    return True


def test_data_generation():
    """Test 6: Data generation scripts."""
    print("\n=== Test 6: Data Generation ===")
    
    from scripts.generate_lo_nae_sat import generate_lo_nae_sat_dataset
    
    N, P, m = 10, 20, 2
    data, triples = generate_lo_nae_sat_dataset(N, P, m, num_samples=100, seed=42)
    
    print(f"  Generated L&O-NAE-SAT: data shape = {data.shape}, triples shape = {triples.shape}")
    assert data.shape == (100, N + P), f"Expected (100, {N+P}), got {data.shape}"
    assert triples.shape == (P, 3), f"Expected ({P}, 3), got {triples.shape}"
    
    print("  ✓ PASSED")
    return True


def main():
    print("=" * 60)
    print("Running Quick Sanity Checks")
    print("=" * 60)
    
    tests = [
        test_naive_accuracy,
        test_model_creation,
        test_mdm_loss,
        test_inference,
        test_noise_schedule,
        test_data_generation,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
