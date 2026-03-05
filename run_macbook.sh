#!/bin/bash
# run_macbook.sh — Full reproduction pipeline optimized for MacBook
# 
# This script runs the complete reproduction on MacBook (Apple Silicon or Intel)
# Expected runtime: 24-48 hours total
#
# Features:
# - Auto-detects MPS (Apple Silicon) or falls back to CPU
# - Uses optimized hyperparameters for longer training
# - Saves checkpoints frequently for resume capability
# - Logs progress to files for monitoring
#
# Usage:
#   ./run_macbook.sh           # Run full pipeline
#   ./run_macbook.sh quick     # Quick test (1 config, fewer iterations)
#
# Monitor progress:
#   tail -f logs/training.log

set -e

MODE=${1:-full}
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs"
RESULTS_DIR="results"
MODELS_DIR="models"

mkdir -p $LOG_DIR $RESULTS_DIR $MODELS_DIR

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_DIR/training.log"
}

log "============================================"
log "MacBook Reproduction Pipeline Started"
log "Mode: $MODE"
log "============================================"

# Check device availability
python -c "from utils.device import print_device_info; print_device_info()"

if [ "$MODE" == "quick" ]; then
    # Quick test mode - single config, fewer iterations
    CONFIGS="25,275"
    NUM_TRAIN=5000
    NUM_TEST=500
    NUM_ITERATIONS=1000
    HIDDEN_DIM=256
    NUM_LAYERS=3
    log "Running in QUICK mode for testing"
else
    # Full reproduction mode
    CONFIGS="25,275 30,270 40,260 50,250"
    NUM_TRAIN=50000
    NUM_TEST=5000
    NUM_ITERATIONS=15000
    HIDDEN_DIM=384
    NUM_LAYERS=4
    log "Running in FULL mode for paper reproduction"
fi

# ============================================
# PHASE 1: Data Generation
# ============================================
log ""
log "PHASE 1: Generating L&O-NAE-SAT Data"
log "============================================"

for CONFIG in $CONFIGS; do
    N=$(echo $CONFIG | cut -d',' -f1)
    P=$(echo $CONFIG | cut -d',' -f2)
    
    if [ -f "data/lo_nae_sat/N${N}_P${P}/train_data.npy" ]; then
        log "Data for N=$N, P=$P already exists, skipping..."
    else
        log "Generating data for N=$N, P=$P..."
        python scripts/generate_lo_nae_sat.py \
            --configs "$CONFIG" \
            --alphabet_size 2 \
            --num_train $NUM_TRAIN \
            --num_test $NUM_TEST \
            --output_dir data/lo_nae_sat \
            2>&1 | tee -a "$LOG_DIR/data_gen.log"
    fi
done

# ============================================
# PHASE 2: MDM Training
# ============================================
log ""
log "PHASE 2: Training MDM Models"
log "============================================"

for CONFIG in $CONFIGS; do
    N=$(echo $CONFIG | cut -d',' -f1)
    P=$(echo $CONFIG | cut -d',' -f2)
    
    MODEL_DIR="$MODELS_DIR/lo_nae_sat/N${N}_P${P}_model"
    
    if [ -f "$MODEL_DIR/model_final.pt" ]; then
        log "Model for N=$N, P=$P already trained, skipping..."
    else
        log "Training MDM for N=$N, P=$P (this may take several hours)..."
        log "  Hidden dim: $HIDDEN_DIM, Layers: $NUM_LAYERS, Iterations: $NUM_ITERATIONS"
        
        python models/training/train_mdm.py \
            --data_dir data/lo_nae_sat/N${N}_P${P} \
            --output_dir $MODEL_DIR \
            --hidden_dim $HIDDEN_DIM \
            --num_layers $NUM_LAYERS \
            --num_heads 6 \
            --max_seq_len 512 \
            --vocab_size 4 \
            --pos_embedding rope \
            --num_iterations $NUM_ITERATIONS \
            --batch_size 32 \
            --learning_rate 0.0004 \
            --warmup_steps 500 \
            --eval_interval 1000 \
            --save_interval 5000 \
            --device auto \
            2>&1 | tee -a "$LOG_DIR/train_N${N}_P${P}.log"
        
        log "Completed training for N=$N, P=$P"
    fi
done

# ============================================
# PHASE 3: Evaluation
# ============================================
log ""
log "PHASE 3: Evaluating Models"
log "============================================"

for CONFIG in $CONFIGS; do
    N=$(echo $CONFIG | cut -d',' -f1)
    P=$(echo $CONFIG | cut -d',' -f2)
    
    MODEL_PATH="$MODELS_DIR/lo_nae_sat/N${N}_P${P}_model/model_final.pt"
    OUTPUT_FILE="$RESULTS_DIR/table1_N${N}_P${P}.json"
    
    if [ -f "$OUTPUT_FILE" ]; then
        log "Results for N=$N, P=$P already exist, skipping..."
    else
        log "Evaluating N=$N, P=$P (vanilla vs adaptive)..."
        
        python evaluation/evaluate_lo_nae_sat.py \
            --model_path $MODEL_PATH \
            --data_dir data/lo_nae_sat/N${N}_P${P} \
            --N $N --P $P \
            --strategies vanilla top_prob_margin \
            --num_steps 50 \
            --num_samples 500 \
            --output_file $OUTPUT_FILE \
            --device auto \
            --hidden_dim $HIDDEN_DIM \
            --num_layers $NUM_LAYERS \
            --num_heads 6 \
            --max_seq_len 512 \
            --vocab_size 4 \
            2>&1 | tee -a "$LOG_DIR/eval_N${N}_P${P}.log"
    fi
done

# ============================================
# PHASE 4: Generate Figures and Tables
# ============================================
log ""
log "PHASE 4: Generating Figures and Tables"
log "============================================"

python plotting/plot_tables.py \
    --results_dir $RESULTS_DIR \
    --output_dir figures \
    2>&1 | tee -a "$LOG_DIR/plotting.log"

# ============================================
# Summary
# ============================================
log ""
log "============================================"
log "PIPELINE COMPLETE"
log "============================================"
log "Results saved in: $RESULTS_DIR/"
log "Figures saved in: figures/"
log "Logs saved in: $LOG_DIR/"
log ""
log "To view results:"
log "  cat $RESULTS_DIR/*.json"
log ""

# Print summary of results
log "Results Summary:"
for CONFIG in $CONFIGS; do
    N=$(echo $CONFIG | cut -d',' -f1)
    P=$(echo $CONFIG | cut -d',' -f2)
    if [ -f "$RESULTS_DIR/table1_N${N}_P${P}.json" ]; then
        log "  N=$N, P=$P:"
        python -c "import json; d=json.load(open('$RESULTS_DIR/table1_N${N}_P${P}.json')); print('    ' + '\\n    '.join([f\"{r['strategy']}: {r['accuracy_percent']:.2f}%\" for r in d]))"
    fi
done
