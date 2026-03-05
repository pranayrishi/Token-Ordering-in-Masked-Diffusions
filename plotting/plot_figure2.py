"""
Plot Figure 2: Scaling laws and L&O-NAE-SAT experiments.

Figure 2 Left: Scaling law comparison (ARM vs MDM vs π-learners on SlimPajama)
Figure 2 Right Top: Validation loss table
Figure 2 Right Bottom: Prediction error imbalance across positions for L&O-NAE-SAT
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['font.family'] = 'serif'


def plot_scaling_laws(results_file: str, output_file: str):
    """
    Plot Figure 2 Left: Scaling law comparison.
    
    x-axis: log(FLOPs)
    y-axis: -log p_θ(x) (validation loss)
    """
    with open(results_file) as f:
        data = json.load(f)
    
    fig, ax = plt.subplots(figsize=(7, 5))
    
    colors = {
        'ar': 'tab:orange',
        'mdm': 'tab:blue',
        'pi_much_closer': 'tab:green',
        'pi_closer': 'tab:red',
        'pi_uniform': 'tab:purple',
    }
    
    markers = {
        'ar': 'o',
        'mdm': 's',
        'pi_much_closer': '^',
        'pi_closer': 'v',
        'pi_uniform': 'D',
    }
    
    for model_type, results in data.items():
        if not results:
            continue
        
        flops = [r['flops'] for r in results]
        loss = [r['val_loss'] for r in results]
        
        label_map = {
            'ar': 'AR',
            'mdm': 'MDM',
            'pi_much_closer': 'π-learner-much-closer',
            'pi_closer': 'π-learner-closer',
            'pi_uniform': 'π-learner-unif',
        }
        
        ax.plot(flops, loss, 
                marker=markers.get(model_type, 'o'),
                color=colors.get(model_type, 'gray'),
                label=label_map.get(model_type, model_type),
                linewidth=2, markersize=6)
    
    ax.set_xlabel('FLOPs', fontsize=12)
    ax.set_ylabel(r'$-\log p_\theta(x)$', fontsize=12)
    ax.set_xscale('log')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_title('Scaling Law Comparison', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {output_file}")


def plot_error_imbalance(results_file: str, output_file: str):
    """
    Plot Figure 2 Right Bottom: Error imbalance across positions.
    
    x-axis: Position (0 to N+P-1)
    y-axis: Prediction Error
    """
    with open(results_file) as f:
        data = json.load(f)
    
    N = data['N']
    P = data['P']
    errors = np.array(data['errors'])
    
    fig, ax = plt.subplots(figsize=(8, 3))
    
    positions = np.arange(N + P)
    
    ax.bar(positions[:N], errors[:N], 
           color='lightcoral', alpha=0.8, label='Latent positions', width=1.0)
    ax.bar(positions[N:N+P], errors[N:N+P], 
           color='steelblue', alpha=0.8, label='Observation positions', width=1.0)
    
    ax.axvline(x=N-0.5, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('Position', fontsize=12)
    ax.set_ylabel('Prediction Error', fontsize=12)
    ax.legend(loc='upper right', fontsize=10)
    ax.set_title(f'Error Imbalance (N={N}, P={P})', fontsize=14)
    
    ax.set_xlim(-1, N + P)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {output_file}")


def plot_validation_loss_table(results_file: str, output_file: str):
    """
    Plot Figure 2 Right Top: Validation loss comparison table.
    """
    with open(results_file) as f:
        data = json.load(f)
    
    fig, ax = plt.subplots(figsize=(4, 1.5))
    ax.axis('off')
    
    headers = ['Task', 'π = id', 'π ~ Closer(S_L)', 'π ~ Unif(S_L)']
    
    val_losses = [
        data.get('identity', {}).get('val_loss', 'N/A'),
        data.get('closer', {}).get('val_loss', 'N/A'),
        data.get('uniform', {}).get('val_loss', 'N/A'),
    ]
    
    cell_text = [['Val. Loss'] + [f"{v:.3f}" if isinstance(v, float) else v for v in val_losses]]
    
    table = ax.table(
        cellText=cell_text,
        colLabels=headers,
        loc='center',
        cellLoc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {output_file}")


def create_figure2_combined(
    scaling_results: str,
    error_results: str,
    val_table_results: str,
    output_file: str,
):
    """Create combined Figure 2 layout."""
    fig = plt.figure(figsize=(14, 6))
    
    gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1], height_ratios=[1, 1])
    
    ax_left = fig.add_subplot(gs[:, 0])
    ax_right_top = fig.add_subplot(gs[0, 1])
    ax_right_bottom = fig.add_subplot(gs[1, 1])
    
    ax_left.set_xlabel('FLOPs')
    ax_left.set_ylabel(r'$-\log p_\theta(x)$')
    ax_left.set_title('(a) Scaling Laws')
    ax_left.text(0.5, 0.5, 'Load scaling_results.json\nto populate', 
                 ha='center', va='center', transform=ax_left.transAxes,
                 fontsize=10, style='italic', color='gray')
    
    ax_right_top.axis('off')
    ax_right_top.set_title('(b) Validation Loss')
    ax_right_top.text(0.5, 0.5, 'Load val_table_results.json\nto populate',
                      ha='center', va='center', transform=ax_right_top.transAxes,
                      fontsize=10, style='italic', color='gray')
    
    ax_right_bottom.set_xlabel('Position')
    ax_right_bottom.set_ylabel('Prediction Error')
    ax_right_bottom.set_title('(c) Error Imbalance')
    ax_right_bottom.text(0.5, 0.5, 'Load error_results.json\nto populate',
                         ha='center', va='center', transform=ax_right_bottom.transAxes,
                         fontsize=10, style='italic', color='gray')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Plot Figure 2")
    parser.add_argument("--scaling_results", type=str, default="results/scaling_laws.json")
    parser.add_argument("--error_results", type=str, default="results/error_imbalance.json")
    parser.add_argument("--val_table_results", type=str, default="results/val_loss_table.json")
    parser.add_argument("--output_dir", type=str, default="figures")
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if Path(args.scaling_results).exists():
        plot_scaling_laws(args.scaling_results, output_dir / "figure2_left.pdf")
    
    if Path(args.error_results).exists():
        plot_error_imbalance(args.error_results, output_dir / "figure2_right_bottom.pdf")
    
    if Path(args.val_table_results).exists():
        plot_validation_loss_table(args.val_table_results, output_dir / "figure2_right_top.pdf")
    
    create_figure2_combined(
        args.scaling_results,
        args.error_results,
        args.val_table_results,
        output_dir / "figure2_combined.pdf"
    )


if __name__ == "__main__":
    main()
