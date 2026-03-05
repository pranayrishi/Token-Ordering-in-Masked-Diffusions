"""
Belief Propagation experiment for planted CSP (Figure 4 in Appendix).

From the paper:
- Parameters: k=3, m=3, g=NAE, N=10000
- x-axis: D/k (average degree / arity)
- y-axis: overlap with ground truth
- Two lines: "planted init" and "random init"

This demonstrates the phase transition in planted CSP recovery,
showing that BP initialized at ground truth maintains high overlap
while random init fails below the computational threshold.
"""

import argparse
import json
from pathlib import Path
from itertools import permutations as iter_permutations

import numpy as np
from tqdm import tqdm


def nae_predicate(values: list) -> int:
    """
    NAE(x1, x2, x3) = 1 - 1[x1 = x2 = x3]
    Returns 1 if NOT all equal, 0 if all equal.
    """
    return 0 if (values[0] == values[1] == values[2]) else 1


def generate_planted_csp_clauses(
    N: int,
    k: int,
    m: int,
    phi: float,
    sigma: np.ndarray,
    predicate_func,
    seed: int = None,
) -> list:
    """
    Generate clauses for a planted CSP instance.
    
    Args:
        N: number of variables
        k: arity of predicate (k=3 for NAE)
        m: alphabet size
        phi: clause density parameter (D/k where D is average degree)
        sigma: planted assignment (N,) array with values in {1,...,m}
        predicate_func: predicate function (e.g., NAE)
        seed: random seed
    
    Returns:
        clauses: list of k-tuples of variable indices
    """
    if seed is not None:
        np.random.seed(seed)
    
    num_candidate_clauses = int(phi * N * 10)
    clauses = []
    
    for _ in range(num_candidate_clauses):
        indices = np.random.choice(N, size=k, replace=True)
        values = [sigma[i] for i in indices]
        
        if predicate_func(values) == 1:
            if np.random.rand() < 1.0 / (N ** (k - 1)):
                clauses.append(tuple(indices))
    
    return clauses


def run_bp(
    N: int,
    m: int,
    clauses: list,
    sigma: np.ndarray,
    init: str = 'random',
    max_iter: int = 100,
    damping: float = 0.5,
    tol: float = 1e-6,
) -> float:
    """
    Run belief propagation for planted CSP.
    
    Args:
        N: number of variables
        m: alphabet size
        clauses: list of k-tuples of variable indices
        sigma: ground truth assignment
        init: 'random' or 'planted'
        max_iter: maximum iterations
        damping: message damping factor
        tol: convergence tolerance
    
    Returns:
        overlap: fraction of correctly recovered variables (best over permutations)
    """
    var_clauses = {i: [] for i in range(N)}
    for c_idx, clause in enumerate(clauses):
        for var in clause:
            var_clauses[var].append(c_idx)
    
    var_to_clause = {}
    clause_to_var = {}
    
    for c_idx, clause in enumerate(clauses):
        for var in clause:
            if init == 'random':
                msg = np.ones(m) / m + np.random.randn(m) * 0.01
            elif init == 'planted':
                msg = np.zeros(m)
                msg[sigma[var] - 1] = 0.9
                msg += 0.1 / m
            msg = np.abs(msg)
            msg = msg / msg.sum()
            var_to_clause[(var, c_idx)] = msg.copy()
            clause_to_var[(c_idx, var)] = np.ones(m) / m
    
    for iteration in range(max_iter):
        max_change = 0.0
        
        new_clause_to_var = {}
        for c_idx, clause in enumerate(clauses):
            for var in clause:
                msg = np.zeros(m)
                other_vars = [v for v in clause if v != var]
                
                for c in range(m):
                    total = 0.0
                    if len(other_vars) == 2:
                        for c1 in range(m):
                            for c2 in range(m):
                                values = [0, 0, 0]
                                var_pos = list(clause).index(var)
                                pos1 = list(clause).index(other_vars[0])
                                pos2 = list(clause).index(other_vars[1])
                                values[var_pos] = c + 1
                                values[pos1] = c1 + 1
                                values[pos2] = c2 + 1
                                
                                if nae_predicate(values):
                                    w1 = var_to_clause.get((other_vars[0], c_idx), np.ones(m)/m)[c1]
                                    w2 = var_to_clause.get((other_vars[1], c_idx), np.ones(m)/m)[c2]
                                    total += w1 * w2
                    msg[c] = total
                
                msg = msg + 1e-10
                msg = msg / msg.sum()
                new_clause_to_var[(c_idx, var)] = msg
        
        for key in clause_to_var:
            old_msg = clause_to_var[key]
            new_msg = new_clause_to_var.get(key, old_msg)
            updated = damping * old_msg + (1 - damping) * new_msg
            max_change = max(max_change, np.abs(updated - old_msg).max())
            clause_to_var[key] = updated
        
        for var in range(N):
            for c_idx in var_clauses[var]:
                msg = np.ones(m)
                for other_c_idx in var_clauses[var]:
                    if other_c_idx != c_idx:
                        msg *= clause_to_var.get((other_c_idx, var), np.ones(m)/m)
                msg = msg + 1e-10
                msg = msg / msg.sum()
                var_to_clause[(var, c_idx)] = msg
        
        if max_change < tol:
            break
    
    sigma_hat = np.zeros(N, dtype=int)
    for var in range(N):
        marginal = np.ones(m)
        for c_idx in var_clauses[var]:
            marginal *= clause_to_var.get((c_idx, var), np.ones(m)/m)
        sigma_hat[var] = np.argmax(marginal) + 1
    
    best_overlap = 0.0
    for perm in iter_permutations(range(1, m + 1)):
        mapped = np.array([perm[s - 1] for s in sigma_hat])
        overlap = np.mean(mapped == sigma)
        best_overlap = max(best_overlap, overlap)
    
    return best_overlap


def run_experiment(
    N: int = 10000,
    k: int = 3,
    m: int = 3,
    D_over_k_values: np.ndarray = None,
    num_trials: int = 10,
    seed: int = 42,
) -> dict:
    """
    Run the full BP experiment over a range of D/k values.
    """
    if D_over_k_values is None:
        D_over_k_values = np.linspace(43, 68, 26)
    
    results = {
        'D_over_k': D_over_k_values.tolist(),
        'planted_init': [],
        'random_init': [],
    }
    
    for D_over_k in tqdm(D_over_k_values, desc="Running BP experiments"):
        phi = D_over_k
        
        overlaps_planted = []
        overlaps_random = []
        
        for trial in range(num_trials):
            trial_seed = seed + int(D_over_k * 1000) + trial
            np.random.seed(trial_seed)
            
            sigma = np.random.randint(1, m + 1, size=N)
            
            clauses = generate_planted_csp_clauses(
                N=N, k=k, m=m, phi=phi, sigma=sigma,
                predicate_func=nae_predicate, seed=trial_seed
            )
            
            if len(clauses) < 10:
                continue
            
            overlap_p = run_bp(N, m, clauses, sigma, init='planted', max_iter=50)
            overlaps_planted.append(overlap_p)
            
            overlap_r = run_bp(N, m, clauses, sigma, init='random', max_iter=50)
            overlaps_random.append(overlap_r)
        
        results['planted_init'].append(np.mean(overlaps_planted) if overlaps_planted else 0.0)
        results['random_init'].append(np.mean(overlaps_random) if overlaps_random else 0.0)
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run belief propagation experiment")
    parser.add_argument("--N", type=int, default=1000, help="Number of variables (use 10000 for paper)")
    parser.add_argument("--k", type=int, default=3, help="Predicate arity")
    parser.add_argument("--m", type=int, default=3, help="Alphabet size")
    parser.add_argument("--D_over_k_min", type=float, default=43)
    parser.add_argument("--D_over_k_max", type=float, default=68)
    parser.add_argument("--num_points", type=int, default=26)
    parser.add_argument("--num_trials", type=int, default=5)
    parser.add_argument("--output_file", type=str, default="results/figure4.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    D_over_k_values = np.linspace(args.D_over_k_min, args.D_over_k_max, args.num_points)
    
    print(f"Running BP experiment: N={args.N}, k={args.k}, m={args.m}")
    print(f"D/k range: [{args.D_over_k_min}, {args.D_over_k_max}], {args.num_points} points")
    print(f"Trials per point: {args.num_trials}")
    
    results = run_experiment(
        N=args.N,
        k=args.k,
        m=args.m,
        D_over_k_values=D_over_k_values,
        num_trials=args.num_trials,
        seed=args.seed,
    )
    
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")
    print(f"Planted init overlap range: [{min(results['planted_init']):.3f}, {max(results['planted_init']):.3f}]")
    print(f"Random init overlap range: [{min(results['random_init']):.3f}, {max(results['random_init']):.3f}]")


if __name__ == "__main__":
    main()
