#!/bin/bash
# master_run.sh — Execute all experiments for reproducing
# "Train for the Worst, Plan for the Best" (Kim et al., ICML 2025)

set -e

echo "============================================"
echo "PHASE A: Data Preparation"
echo "============================================"

# 1. Generate L&O-NAE-SAT data
echo "Generating L&O-NAE-SAT data..."
python scripts/generate_lo_nae_sat.py \
    --configs "20,280" "25,275" "30,270" "40,260" "50,250" "100,200" \
    --alphabet_size 2 \
    --num_train 100000 \
    --num_test 10000 \
    --output_dir data/lo_nae_sat

# 2. Prepare Sudoku data (requires downloading from Kaggle first)
echo "Preparing Sudoku data..."
if [ -f "data/sudoku-3m.csv" ]; then
    python scripts/prepare_sudoku.py \
        --kaggle_path data/sudoku-3m.csv \
        --output_dir data/sudoku \
        --use_strategy_filter
else
    echo "Warning: Sudoku dataset not found at data/sudoku-3m.csv"
    echo "Download from: https://www.kaggle.com/dsv/1495975"
    python scripts/prepare_sudoku.py \
        --kaggle_path data/sudoku-3m.csv \
        --output_dir data/sudoku
fi

echo "============================================"
echo "PHASE B: Training"
echo "============================================"

# 3. Train L&O-NAE-SAT MDM models
echo "Training L&O-NAE-SAT models..."

# Error imbalance experiment (Figure 2 Right Bottom)
python models/training/train_mdm.py \
    --data_dir data/lo_nae_sat/N20_P280 \
    --output_dir models/lo_nae_sat/N20_P280_model \
    --hidden_dim 512 --num_layers 6 --num_heads 8 \
    --max_seq_len 512 --vocab_size 4 \
    --pos_embedding rope \
    --num_iterations 2000 \
    --device cuda

# Proxy model (Bayes-optimal approximation)
python models/training/train_mdm.py \
    --data_dir data/lo_nae_sat/N20_P280 \
    --output_dir models/lo_nae_sat/N20_P280_proxy \
    --hidden_dim 512 --num_layers 6 --num_heads 8 \
    --max_seq_len 512 --vocab_size 4 \
    --pos_embedding rope \
    --num_iterations 50000 \
    --device cuda

# Table 1 models
for CONFIG in "25,275" "30,270" "40,260" "50,250" "100,200"; do
    N=$(echo $CONFIG | cut -d',' -f1)
    P=$(echo $CONFIG | cut -d',' -f2)
    echo "Training N=$N, P=$P model..."
    python models/training/train_mdm.py \
        --data_dir data/lo_nae_sat/N${N}_P${P} \
        --output_dir models/lo_nae_sat/N${N}_P${P}_model \
        --hidden_dim 512 --num_layers 6 --num_heads 8 \
        --max_seq_len 512 --vocab_size 4 \
        --pos_embedding rope \
        --num_iterations 10000 \
        --device cuda
done

# 4. Train Sudoku MDM
echo "Training Sudoku MDM..."
python models/training/train_mdm.py \
    --data_dir data/sudoku/train \
    --output_dir models/sudoku/mdm_6M \
    --hidden_dim 256 --num_layers 4 --num_heads 4 \
    --max_seq_len 81 --vocab_size 10 \
    --pos_embedding learned \
    --learning_rate 0.001 \
    --num_iterations 100000 \
    --device cuda

echo "============================================"
echo "PHASE C: Evaluation"
echo "============================================"

# 5. Evaluate L&O-NAE-SAT error imbalance
echo "Evaluating error imbalance..."
python evaluation/evaluate_error_imbalance.py \
    --model_path models/lo_nae_sat/N20_P280_model/model_final.pt \
    --proxy_path models/lo_nae_sat/N20_P280_proxy/model_final.pt \
    --data_dir data/lo_nae_sat/N20_P280 \
    --N 20 --P 280 --ell 11 --num_trials 1000 \
    --output_file results/error_imbalance.json \
    --device cuda

# 6. Evaluate L&O-NAE-SAT vanilla vs adaptive (Table 1)
echo "Evaluating Table 1..."
for CONFIG in "25,275" "30,270" "40,260" "50,250" "100,200"; do
    N=$(echo $CONFIG | cut -d',' -f1)
    P=$(echo $CONFIG | cut -d',' -f2)
    echo "Evaluating N=$N, P=$P..."
    python evaluation/evaluate_lo_nae_sat.py \
        --model_path models/lo_nae_sat/N${N}_P${P}_model/model_final.pt \
        --data_dir data/lo_nae_sat/N${N}_P${P} \
        --N $N --P $P \
        --strategies vanilla top_prob_margin \
        --num_steps 50 \
        --output_file results/table1_N${N}_P${P}.json \
        --device cuda
done

# 7. Evaluate Sudoku (Table 2)
echo "Evaluating Table 2 (Sudoku)..."
python evaluation/evaluate_sudoku.py \
    --mdm_model models/sudoku/mdm_6M/model_final.pt \
    --test_data data/sudoku/test_easy \
    --strategies vanilla top_prob top_prob_margin \
    --num_steps 50 --gumbel_coeff 0.5 \
    --output_file results/table2.json \
    --device cuda

# 8. Evaluate Hard Sudoku (Table 5)
echo "Evaluating Table 5 (Hard Sudoku)..."
python evaluation/evaluate_sudoku.py \
    --mdm_model models/sudoku/mdm_6M/model_final.pt \
    --test_data data/sudoku/test_hard \
    --strategies vanilla top_prob top_prob_margin \
    --num_steps 50 --gumbel_coeff 0.5 \
    --output_file results/table5.json \
    --device cuda

echo "============================================"
echo "PHASE D: Generate Figures and Tables"
echo "============================================"

# 9. Plot figures
echo "Generating figures..."
python plotting/plot_figure2.py \
    --error_results results/error_imbalance.json \
    --output_dir figures

python plotting/plot_figure3.py \
    --results_dir results \
    --output_file figures/figure3.pdf

# 10. Generate LaTeX tables
echo "Generating LaTeX tables..."
python plotting/plot_tables.py \
    --results_dir results \
    --output_dir figures

echo "============================================"
echo "COMPLETE"
echo "============================================"
echo "Results saved in: results/"
echo "Figures saved in: figures/"
