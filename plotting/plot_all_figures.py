"""
Master script to generate all figures and tables.
"""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description="Generate all figures and tables")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--output_dir", type=str, default="figures")
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    scripts = [
        ("plot_figure2.py", ["--output_dir", args.output_dir]),
        ("plot_figure3.py", ["--results_dir", args.results_dir, "--output_file", f"{args.output_dir}/figure3.pdf"]),
        ("plot_figure4.py", ["--results_file", f"{args.results_dir}/figure4.json", "--output_file", f"{args.output_dir}/figure4.pdf"]),
        ("plot_tables.py", ["--results_dir", args.results_dir, "--output_dir", args.output_dir]),
    ]
    
    script_dir = Path(__file__).parent
    
    for script_name, extra_args in scripts:
        script_path = script_dir / script_name
        if script_path.exists():
            print(f"\n=== Running {script_name} ===")
            cmd = [sys.executable, str(script_path)] + extra_args
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as e:
                print(f"Warning: {script_name} failed with error: {e}")
        else:
            print(f"Warning: {script_name} not found")
    
    print(f"\n=== All figures saved to {output_dir} ===")
    
    for f in output_dir.glob("*"):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
