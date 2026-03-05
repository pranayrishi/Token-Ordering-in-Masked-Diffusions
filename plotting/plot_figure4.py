"""
Plot Figure 4 (Appendix): Belief propagation overlap vs degree for planted CSP.

x-axis: D/k (average degree / arity)
y-axis: overlap with ground truth
Two lines: "planted init" (BP initialized at ground truth), "random init"

Parameters: k=3, m=3, g=NAE, N=10000
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['font.family'] = 'serif'


def plot_belief_propagation(results_file: str, output_file: str):
    """
    Plot Figure 4: Belief propagation overlap.
    """
    with open(results_file) as f:
        data = json.load(f)
    
    D_over_k = np.array(data['D_over_k'])
    planted_init = np.array(data['planted_init'])
    random_init = np.array(data['random_init'])
    
    fig, ax = plt.subplots(figsize=(7, 5))
    
    ax.plot(D_over_k, planted_init, 'o-', color='tab:blue', 
            linewidth=2, markersize=5, label='planted init')
    ax.plot(D_over_k, random_init, 's-', color='tab:orange',
            linewidth=2, markersize=5, label='random init')
    
    ax.axvline(x=64, color='gray', linestyle=':', alpha=0.7, linewidth=1.5)
    ax.text(64.5, 0.95, r'$D_{KS}/k$', fontsize=10, color='gray')
    
    ax.axvline(x=50, color='gray', linestyle=':', alpha=0.7, linewidth=1.5)
    ax.text(50.5, 0.95, r'$D_{cond}/k$', fontsize=10, color='gray')
    
    ax.set_xlabel(r'$D / k$', fontsize=12)
    ax.set_ylabel('overlap', fontsize=12)
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    ax.set_xlim(D_over_k.min() - 1, D_over_k.max() + 1)
    ax.set_ylim(0, 1.05)
    
    ax.set_title('Belief Propagation for Planted CSP (k=3, m=3, NAE)', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {output_file}")


def create_placeholder_figure(output_file: str):
    """Create a placeholder figure if no results are available."""
    D_over_k = np.linspace(43, 68, 26)
    planted_init = 0.33 + 0.67 * (1 / (1 + np.exp(-(D_over_k - 50) / 3)))
    random_init = 0.33 + 0.3 * (1 / (1 + np.exp(-(D_over_k - 64) / 2)))
    
    fig, ax = plt.subplots(figsize=(7, 5))
    
    ax.plot(D_over_k, planted_init, 'o-', color='tab:blue',
            linewidth=2, markersize=5, label='planted init')
    ax.plot(D_over_k, random_init, 's-', color='tab:orange',
            linewidth=2, markersize=5, label='random init')
    
    ax.axvline(x=64, color='gray', linestyle=':', alpha=0.7, linewidth=1.5)
    ax.text(64.5, 0.95, r'$D_{KS}/k$', fontsize=10, color='gray')
    
    ax.axvline(x=50, color='gray', linestyle=':', alpha=0.7, linewidth=1.5)
    ax.text(50.5, 0.95, r'$D_{cond}/k$', fontsize=10, color='gray')
    
    ax.set_xlabel(r'$D / k$', fontsize=12)
    ax.set_ylabel('overlap', fontsize=12)
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(42, 69)
    ax.set_ylim(0, 1.05)
    ax.set_title('Belief Propagation for Planted CSP (PLACEHOLDER)', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved placeholder {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Plot Figure 4")
    parser.add_argument("--results_file", type=str, default="results/figure4.json")
    parser.add_argument("--output_file", type=str, default="figures/figure4.pdf")
    args = parser.parse_args()
    
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if Path(args.results_file).exists():
        plot_belief_propagation(args.results_file, args.output_file)
    else:
        print(f"Results file not found: {args.results_file}")
        print("Creating placeholder figure...")
        create_placeholder_figure(args.output_file)


if __name__ == "__main__":
    main()
