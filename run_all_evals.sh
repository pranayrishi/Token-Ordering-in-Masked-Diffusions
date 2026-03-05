#!/bin/bash
# Run all evaluations for trained models

set -e

HIDDEN_DIM=384
NUM_LAYERS=4
NUM_HEADS=6

echo "Running evaluations for all trained models..."

for CONFIG in "30,270" "40,260" "50,250"; do
    N=$(echo $CONFIG | cut -d',' -f1)
    P=$(echo $CONFIG | cut -d',' -f2)
    
    OUTPUT_FILE="results/table1_N${N}_P${P}.json"
    
    if [ -f "$OUTPUT_FILE" ]; then
        echo "Results for N=$N, P=$P already exist, skipping..."
        continue
    fi
    
    echo "Evaluating N=$N, P=$P..."
    python evaluation/evaluate_lo_nae_sat.py \
        --model_path models/lo_nae_sat/N${N}_P${P}_model/model_final.pt \
        --data_dir data/lo_nae_sat/N${N}_P${P} \
        --N $N --P $P \
        --strategies vanilla top_prob_margin \
        --num_steps 50 \
        --num_samples 500 \
        --output_file $OUTPUT_FILE \
        --device mps \
        --hidden_dim $HIDDEN_DIM \
        --num_layers $NUM_LAYERS \
        --num_heads $NUM_HEADS \
        --max_seq_len 512 \
        --vocab_size 4
    
    echo "Completed N=$N, P=$P"
    cat $OUTPUT_FILE
done

echo ""
echo "All evaluations complete!"
echo "Results:"
cat results/table1_*.json 2>/dev/null || echo "No results found"
