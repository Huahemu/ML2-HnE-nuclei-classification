#!/bin/bash
cd /root/autodl-tmp/ML_2_final/fake_label && source ENV.sh
set -e
echo "[s7] Optimized Qwen3-VL training starting at $(date)"

# Seed 0 - full 5 folds - fold0 OOF was lost, retrain all
echo "[s7] Seed 0: 5 folds optimized"
/root/miniconda3/bin/python experiments/mllm_07_encoder_finetune.py \
    --encoder qwen3_vl_8b --first-blocks 2 --last-blocks 4 --unfreeze-embed \
    --vlm-micro-bs 8 --batch-size 8 --infer-batch-size 128 --enc-lr 3e-5 --head-lr 1e-3 --vlm-chunk-size 32 \
    --epochs 30 --folds all --write-oof --test-dir /root/autodl-tmp/ML_2_final/datasets/test_shuffled \
    --seed 0 --run-name qwen3vl_s0_r2 --pseudo-csv pseudo_round2.csv

echo "[s7] Seed 0 done at $(date)"

# Seed 1
echo "[s7] Seed 1: 5 folds optimized"
/root/miniconda3/bin/python experiments/mllm_07_encoder_finetune.py \
    --encoder qwen3_vl_8b --first-blocks 2 --last-blocks 4 --unfreeze-embed \
    --vlm-micro-bs 8 --batch-size 8 --infer-batch-size 128 --enc-lr 3e-5 --head-lr 1e-3 --vlm-chunk-size 32 \
    --epochs 30 --folds all --write-oof --test-dir /root/autodl-tmp/ML_2_final/datasets/test_shuffled \
    --seed 1 --run-name qwen3vl_s1_r2 --pseudo-csv pseudo_round2.csv

echo "[s7] Seed 1 done at $(date)"

# Seed 2
echo "[s7] Seed 2: 5 folds optimized"
/root/miniconda3/bin/python experiments/mllm_07_encoder_finetune.py \
    --encoder qwen3_vl_8b --first-blocks 2 --last-blocks 4 --unfreeze-embed \
    --vlm-micro-bs 8 --batch-size 8 --infer-batch-size 128 --enc-lr 3e-5 --head-lr 1e-3 --vlm-chunk-size 32 \
    --epochs 30 --folds all --write-oof --test-dir /root/autodl-tmp/ML_2_final/datasets/test_shuffled \
    --seed 2 --run-name qwen3vl_s2_r2 --pseudo-csv pseudo_round2.csv

echo "[s7] All Qwen seeds done at $(date)"
