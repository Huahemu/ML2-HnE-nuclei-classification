"""Launch remote experiments that persist after SSH disconnect."""
import sys
sys.path.insert(0, 'F:/ML_2_final/friend_script_complete')
from ssh_helper import run_cmd, get_client
import time

# Create logs dir
run_cmd('mkdir -p /root/autodl-tmp/ML_2_final/fusion_results_v3/logs')

# Write a proper launcher script
launcher_script = r"""#!/bin/bash
# Fusion v3 Phase 1 - 5 configs on fold 0
# Started by remote_launcher.py

export PYTHONUNBUFFERED=1
export HF_HOME=/root/autodl-tmp/ML_2_final/models
export HF_ENDPOINT=https://hf-mirror.com

cd /root/autodl-tmp/ML_2_final/friend_script_fusion
LOG=/root/autodl-tmp/ML_2_final/fusion_results_v3/logs

echo "=== Fusion v3 Phase 1 starting $(date) ==="

# Config E: ViT-B f4l6+emb, rounds=0 (pure CE baseline)
echo "=== E: pure CE baseline ===" >> $LOG/progress.log
/root/miniconda3/bin/python -u self_train_fusion.py \
    --train_dir /root/autodl-tmp/ML_2_final/cv5_fold_0/dev_few_shot \
    --test_dir /root/autodl-tmp/ML_2_final/cv5_fold_0/frozen_test \
    --gt_csv /root/autodl-tmp/ML_2_final/cv5_fold_0/frozen_test/_groundtruth.csv \
    --out_dir /root/autodl-tmp/ML_2_final/fusion_results_v3/E_nost_fold0 \
    --lr 1e-4 --lr_head 1e-3 --epochs 100 --batch_size 16 \
    --ema --ema_decay 0.999 --backbone vitb14_reg \
    --first-blocks 4 --last-blocks 6 --unfreeze-embed \
    --rounds 0 --conf_thresh 0.6 --per_class_min 2 \
    --tukey_beta 0.5 --final_method head \
    --image_size 224 --seed 42 --label_smoothing 0.1 --num_workers 2 \
    > $LOG/E_nost_fold0.log 2>&1
echo "E done $(date)" >> $LOG/progress.log

# Config A: ViT-B f4l6+emb, rounds=3 (with self-training)
echo "=== A: ST rounds=3 ===" >> $LOG/progress.log
/root/miniconda3/bin/python -u self_train_fusion.py \
    --train_dir /root/autodl-tmp/ML_2_final/cv5_fold_0/dev_few_shot \
    --test_dir /root/autodl-tmp/ML_2_final/cv5_fold_0/frozen_test \
    --gt_csv /root/autodl-tmp/ML_2_final/cv5_fold_0/frozen_test/_groundtruth.csv \
    --out_dir /root/autodl-tmp/ML_2_final/fusion_results_v3/A_st3_fold0 \
    --lr 1e-4 --lr_head 1e-3 --epochs 100 --batch_size 16 \
    --ema --ema_decay 0.999 --backbone vitb14_reg \
    --first-blocks 4 --last-blocks 6 --unfreeze-embed \
    --rounds 3 --conf_thresh 0.6 --per_class_min 2 \
    --tukey_beta 0.5 --final_method head \
    --image_size 224 --seed 42 --label_smoothing 0.1 --num_workers 2 \
    > $LOG/A_st3_fold0.log 2>&1
echo "A done $(date)" >> $LOG/progress.log

# Config B: ViT-B f2l4+emb, rounds=3
echo "=== B: f2l4 ST rounds=3 ===" >> $LOG/progress.log
/root/miniconda3/bin/python -u self_train_fusion.py \
    --train_dir /root/autodl-tmp/ML_2_final/cv5_fold_0/dev_few_shot \
    --test_dir /root/autodl-tmp/ML_2_final/cv5_fold_0/frozen_test \
    --gt_csv /root/autodl-tmp/ML_2_final/cv5_fold_0/frozen_test/_groundtruth.csv \
    --out_dir /root/autodl-tmp/ML_2_final/fusion_results_v3/B_st3_fold0 \
    --lr 1e-4 --lr_head 1e-3 --epochs 100 --batch_size 16 \
    --ema --ema_decay 0.999 --backbone vitb14_reg \
    --first-blocks 2 --last-blocks 4 --unfreeze-embed \
    --rounds 3 --conf_thresh 0.6 --per_class_min 2 \
    --tukey_beta 0.5 --final_method head \
    --image_size 224 --seed 42 --label_smoothing 0.1 --num_workers 2 \
    > $LOG/B_st3_fold0.log 2>&1
echo "B done $(date)" >> $LOG/progress.log

# Config C: ViT-B LoRA8+f2l4+emb, rounds=3
echo "=== C: LoRA8+f2l4 ST rounds=3 ===" >> $LOG/progress.log
/root/miniconda3/bin/python -u self_train_fusion.py \
    --train_dir /root/autodl-tmp/ML_2_final/cv5_fold_0/dev_few_shot \
    --test_dir /root/autodl-tmp/ML_2_final/cv5_fold_0/frozen_test \
    --gt_csv /root/autodl-tmp/ML_2_final/cv5_fold_0/frozen_test/_groundtruth.csv \
    --out_dir /root/autodl-tmp/ML_2_final/fusion_results_v3/C_st3_fold0 \
    --lr 1e-4 --lr_head 1e-3 --epochs 100 --batch_size 16 \
    --ema --ema_decay 0.999 --backbone vitb14_reg \
    --first-blocks 2 --last-blocks 4 --unfreeze-embed \
    --lora_r 8 --lora_alpha 16 \
    --rounds 3 --conf_thresh 0.6 --per_class_min 2 \
    --tukey_beta 0.5 --final_method head \
    --image_size 224 --seed 42 --label_smoothing 0.1 --num_workers 2 \
    > $LOG/C_st3_fold0.log 2>&1
echo "C done $(date)" >> $LOG/progress.log

# Config D: ViT-S f2l4+emb, rounds=3
echo "=== D: ViT-S f2l4 ST rounds=3 ===" >> $LOG/progress.log
/root/miniconda3/bin/python -u self_train_fusion.py \
    --train_dir /root/autodl-tmp/ML_2_final/cv5_fold_0/dev_few_shot \
    --test_dir /root/autodl-tmp/ML_2_final/cv5_fold_0/frozen_test \
    --gt_csv /root/autodl-tmp/ML_2_final/cv5_fold_0/frozen_test/_groundtruth.csv \
    --out_dir /root/autodl-tmp/ML_2_final/fusion_results_v3/D_st3_fold0 \
    --lr 1e-4 --lr_head 1e-3 --epochs 100 --batch_size 16 \
    --ema --ema_decay 0.999 --backbone vits14_reg \
    --first-blocks 2 --last-blocks 4 --unfreeze-embed \
    --rounds 3 --conf_thresh 0.6 --per_class_min 2 \
    --tukey_beta 0.5 --final_method head \
    --image_size 224 --seed 42 --label_smoothing 0.1 --num_workers 2 \
    > $LOG/D_st3_fold0.log 2>&1
echo "D done $(date)" >> $LOG/progress.log

echo "ALL DONE $(date)" >> $LOG/progress.log
"""

# Upload the script
client = get_client()
sftp = client.open_sftp()
with sftp.open('/root/autodl-tmp/ML_2_final/friend_script_fusion/run_v3_phase1.sh', 'w') as f:
    f.write(launcher_script)
sftp.close()
client.close()

# Make executable
run_cmd('chmod +x /root/autodl-tmp/ML_2_final/friend_script_fusion/run_v3_phase1.sh')

# Start using nohup with disown to survive SSH disconnect
# The trick: use a subshell that writes PID file
start_cmd = (
    'cd /root/autodl-tmp/ML_2_final/friend_script_fusion && '
    'nohup bash run_v3_phase1.sh > /root/autodl-tmp/ML_2_final/fusion_results_v3/logs/runner.log 2>&1 & '
    'echo $! > /root/autodl-tmp/ML_2_final/fusion_results_v3/runner.pid && '
    'disown'
)
out, err, rc = run_cmd(start_cmd)
print(f'Started runner: rc={rc}')

time.sleep(8)

# Verify
out, _, _ = run_cmd('cat /root/autodl-tmp/ML_2_final/fusion_results_v3/runner.pid 2>/dev/null; ps aux | grep -E "self_train|run_v3" | grep -v grep; cat /root/autodl-tmp/ML_2_final/fusion_results_v3/logs/E_nost_fold0.log 2>/dev/null | head -10 || echo NO_LOG')
print('=== Verify ===')
print(out)
