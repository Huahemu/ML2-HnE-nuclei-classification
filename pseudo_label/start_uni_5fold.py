#!/usr/bin/env python3
"""Start UNI 5-fold training on 5 servers (nohup approach).

Run AFTER deploy_uni_5fold.py (which uploads the files).
"""
import paramiko
import time
import sys

PASSWORD = "WShFbn4HNS7E"
REMOTE_BASE = "/root/autodl-tmp/ML_2_final/fake_label"

SERVERS = [
    {"name": "s1", "host": "connect.westd.seetacloud.com", "port": 31226, "fold": 0},
    {"name": "s2", "host": "connect.westd.seetacloud.com", "port": 17868, "fold": 1},
    {"name": "s3", "host": "connect.westd.seetacloud.com", "port": 47038, "fold": 2},
    {"name": "s4", "host": "connect.westd.seetacloud.com", "port": 49300, "fold": 3},
    {"name": "s5", "host": "connect.weste.seetacloud.com", "port": 34726, "fold": 4},
]

def make_train_cmd(fold):
    return (
        f"cd {REMOTE_BASE} && "
        f"source ENV.sh 2>/dev/null; "
        f"/root/miniconda3/bin/python {REMOTE_BASE}/experiments/mllm_07_encoder_finetune.py "
        f"--encoder uni --first-blocks 2 --last-blocks 6 --unfreeze-embed "
        f"--folds {fold} --epochs 30 --enc-lr 2e-4 --head-lr 1e-3 "
        f"--batch-size 32 --seed 42 "
        f"--focus-csv {REMOTE_BASE}/c2c4_focus.csv --focus-weight 5 "
        f"--pseudo-csv {REMOTE_BASE}/pseudo_round3.csv "
        f"--write-oof --submit {REMOTE_BASE}/submissions/uni_fold{fold}.csv "
        f"--test-dir /root/autodl-tmp/ML_2_final/datasets/test_shuffled "
        f"--infer-batch-size 256 --run-name uni_f2l6_emb_focus_s42"
    )

def connect(srv):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(srv["host"], port=srv["port"], username="root", password=PASSWORD, timeout=30)
    return c

def main():
    for srv in SERVERS:
        print(f"\n--- {srv['name']} (fold {srv['fold']}) ---")
        try:
            c = connect(srv)
            fold = srv["fold"]

            # 1. Kill any existing training
            c.exec_command("pkill -f 'mllm_07_encoder_finetune.*uni' 2>/dev/null")
            time.sleep(2)

            # 2. Write a wrapper script that handles ENV properly
            wrapper_path = f"{REMOTE_BASE}/run_uni_fold{fold}.sh"
            train_cmd = make_train_cmd(fold)
            wrapper = f"""#!/bin/bash
cd {REMOTE_BASE}
export PY=/root/miniconda3/bin/python
export ML2_DATA_RAW=/root/autodl-tmp/ML_2_final/datasets/train
export ML2_TEST_DIR=/root/autodl-tmp/ML_2_final/datasets/test_shuffled
export ML2_ARTIFACTS={REMOTE_BASE}/artifacts
export ML2_MODELS=/root/autodl-tmp/ML_2_final/models
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
echo "[$(date)] Starting UNI fold {fold} training..."
{train_cmd}
echo "[$(date)] Training fold {fold} DONE (exit code: $?)"
"""
            # Upload wrapper
            sftp = c.open_sftp()
            with sftp.open(wrapper_path, 'w') as f:
                f.write(wrapper)
            sftp.close()
            c.exec_command(f"chmod +x {wrapper_path}")
            time.sleep(1)

            # 3. Start with nohup in background
            log_path = f"{REMOTE_BASE}/uni_fold{fold}.log"
            nohup_cmd = f"nohup bash {wrapper_path} > {log_path} 2>&1 &"
            c.exec_command(nohup_cmd)
            time.sleep(3)

            # 4. Verify process is running
            stdin, stdout, stderr = c.exec_command(
                "ps aux | grep 'mllm_07.*uni.*fold' | grep -v grep")
            out = stdout.read().decode("utf-8", errors="replace").strip()

            if "mllm_07" in out:
                pid = out.split()[1] if out else "?"
                print(f"  ✅ Training started! PID={pid}")
                # Show first few lines of log
                stdin2, stdout2, _ = c.exec_command(f"head -5 {log_path} 2>/dev/null")
                log_head = stdout2.read().decode("utf-8", errors="replace").strip()
                if log_head:
                    print(f"  Log: {log_head[:200]}")
            else:
                print(f"  ❌ Process NOT found!")
                # Check log for errors
                stdin2, stdout2, _ = c.exec_command(f"cat {log_path} 2>/dev/null | tail -20")
                log_tail = stdout2.read().decode("utf-8", errors="replace").strip()
                if log_tail:
                    print(f"  Log tail: {log_tail[:500]}")

            c.close()

        except Exception as e:
            print(f"  ❌ FAILED: {e}")

    print("\n" + "=" * 70)
    print("Check status:")
    for srv in SERVERS:
        fold = srv["fold"]
        print(f"  {srv['name']}: ssh -p {srv['port']} root@{srv['host']} "
              f"'tail -3 {REMOTE_BASE}/uni_fold{fold}.log'")

if __name__ == "__main__":
    main()
