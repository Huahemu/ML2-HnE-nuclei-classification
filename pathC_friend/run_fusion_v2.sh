#!/bin/bash
# Fusion v2 experiment runner — all bug fixes and hyperparam updates applied
# Run: screen -dmS fusion_v2 bash /root/autodl-tmp/ML_2_final/friend_script_complete/run_fusion_v2.sh
set -euo pipefail

export PYTHONUNBUFFERED=1
export HF_HOME=/root/autodl-tmp/ML_2_final/models
export HF_ENDPOINT=https://hf-mirror.com

cd /root/autodl-tmp/ML_2_final/friend_script_complete

LOG_DIR=/root/autodl-tmp/ML_2_final/friend_script_complete/logs_fusion_v2
mkdir -p "$LOG_DIR"

echo "========================================"
echo "Fusion v2: Fixed EMA logic + Pure Linear head + Better hyperparams"
echo "Key changes from v1:"
echo "  - EMA vs best-val comparison (not blind apply_shadow)"
echo "  - Pure Linear head (no LayerNorm/dropout)"
echo "  - conf_thresh 0.9->0.6, per_class_min=2"
echo "  - epochs 30->100, batch 32->16"
echo "  - final_method head (Maha hurts on fine-tuned features)"
echo "  - No CenterCrop in eval"
echo "========================================"

# Phase 1: Run all 5 configs on fold 0 only
for CONFIG in A_vitb_f4l6_emb B_vitb_f2l4_emb C_vitb_lora8_f2l4_emb D_vits_f2l4_emb E_vitb_f4l6_emb_nost; do
    LOG="$LOG_DIR/${CONFIG}_fold0.log"
    echo "Starting $CONFIG fold0 at $(date)" | tee "$LOG"

    # Extract config-specific args
    case $CONFIG in
        A_vitb_f4l6_emb)
            EXTRA="--backbone vitb14_reg --first-blocks 4 --last-blocks 6 --unfreeze-embed"
            ;;
        B_vitb_f2l4_emb)
            EXTRA="--backbone vitb14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed"
            ;;
        C_vitb_lora8_f2l4_emb)
            EXTRA="--backbone vitb14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed --lora_r 8 --lora_alpha 16"
            ;;
        D_vits_f2l4_emb)
            EXTRA="--backbone vits14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed"
            ;;
        E_vitb_f4l6_emb_nost)
            EXTRA="--backbone vitb14_reg --first-blocks 4 --last-blocks 6 --unfreeze-embed --rounds 0"
            ;;
    esac

    python -u self_train_fusion.py \
        --train_dir /root/autodl-tmp/ML_2_final/cv5_fold_0/dev_few_shot \
        --test_dir /root/autodl-tmp/ML_2_final/cv5_fold_0/frozen_test \
        --gt_csv /root/autodl-tmp/ML_2_final/cv5_fold_0/frozen_test/_groundtruth.csv \
        --out_dir /root/autodl-tmp/ML_2_final/fusion_results_v2/${CONFIG}/fold_0 \
        --lr 1e-4 --lr_head 1e-3 \
        --epochs 100 --batch_size 16 \
        --ema --ema_decay 0.999 \
        --conf_thresh 0.6 --per_class_min 2 \
        --tukey_beta 0.5 --final_method head \
        --image_size 224 --seed 42 \
        --label_smoothing 0.1 \
        $EXTRA \
        2>&1 | tee -a "$LOG"

    echo "Finished $CONFIG fold0 at $(date)" | tee -a "$LOG"
    echo "---" | tee -a "$LOG"
done

echo "========================================"
echo "Phase 1 complete! Check results:"
echo "  grep 'FINAL' $LOG_DIR/*.log"
echo "  cat /root/autodl-tmp/ML_2_final/fusion_results_v2/*/fold_0/final_eval.json"
echo "========================================"
echo "DONE" >> "$LOG_DIR/phase1_complete.log"
