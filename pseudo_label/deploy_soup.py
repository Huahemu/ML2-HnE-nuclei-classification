#!/usr/bin/env python3
"""Deploy UNI 5-seed training to 5 servers, collect soup, produce final CSV."""
import paramiko, time, os, sys

PASSWORD = "WShFbn4HNS7E"
BASE = "/root/autodl-tmp/ML_2_final/fake_label"
SCRIPT_REMOTE = f"{BASE}/experiments/mllm_07_encoder_finetune.py"
SCRIPT_LOCAL = os.path.join(os.path.dirname(__file__), "mllm_07_encoder_finetune_ORIGINAL.py")

SERVERS = [
    {"name": "s1", "host": "connect.westd.seetacloud.com", "port": 31226, "seed": 0},
    {"name": "s2", "host": "connect.westd.seetacloud.com", "port": 17868, "seed": 1},
    {"name": "s3", "host": "connect.westd.seetacloud.com", "port": 47038, "seed": 2},
    {"name": "s4", "host": "connect.westd.seetacloud.com", "port": 49300, "seed": 3},
    {"name": "s5", "host": "connect.weste.seetacloud.com", "port": 34726, "seed": 4},
]

def connect(srv):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(srv["host"], port=srv["port"], username="root", password=PASSWORD, timeout=30)
    return c

def deploy_and_start():
    print("=" * 60)
    print("STEP 1: Upload script + start training on 5 servers")
    print("=" * 60)
    
    for srv in SERVERS:
        seed = srv["seed"]
        screen_name = f"uni_s{seed}"
        log_path = f"{BASE}/uni_s{seed}.log"
        submit_path = f"{BASE}/submissions/uni_soup_s{seed}.csv"
        
        c = connect(srv)
        sftp = c.open_sftp()
        
        # Upload modified script
        sftp.put(SCRIPT_LOCAL, SCRIPT_REMOTE)
        print(f"  {srv['name']}: Uploaded script")
        sftp.close()
        
        # Build training command - EXACT same settings as R2/R3 UNI
        train_cmd = (
            f"cd {BASE} && "
            f"export ML2_DATA_RAW=/root/autodl-tmp/ML_2_final/datasets/raw && "
            f"export ML2_TEST_DIR=/root/autodl-tmp/ML_2_final/datasets/test_shuffled && "
            f"export ML2_ARTIFACTS=/root/autodl-tmp/ML_2_final/artifacts && "
            f"export ML2_MODELS=/root/autodl-tmp/ML_2_final/models && "
            f"export HF_HOME=/root/autodl-tmp/ML_2_final/models/hub && "
            f"export HF_HUB_OFFLINE=1 && "
            f"export TRANSFORMERS_OFFLINE=1 && "
            f"/root/miniconda3/bin/python {SCRIPT_REMOTE} "
            f"--encoder uni --first-blocks 2 --last-blocks 6 "
            f"--folds all "
            f"--focus-csv {BASE}/c2c4_focus.csv --focus-weight 5 "
            f"--pseudo-csv {BASE}/pseudo_round3.csv "
            f"--epochs 30 --enc-lr 2e-4 --head-lr 1e-3 "
            f"--batch-size 32 --seed {seed} "
            f"--write-oof "
            f"--submit {submit_path} "
            f"--test-dir /root/autodl-tmp/ML_2_final/datasets/test_shuffled "
            f"--infer-batch-size 256 "
            f"--run-name uni_r4_s{seed}"
        )
        
        # Kill any existing screen, start fresh
        c.exec_command(f"screen -X -S {screen_name} quit 2>/dev/null")
        time.sleep(1)
        
        # Start in screen with log
        screen_cmd = f'screen -dmS {screen_name} bash -c "{train_cmd} > {log_path} 2>&1"'
        c.exec_command(screen_cmd)
        time.sleep(2)
        
        # Verify
        _, stdout, _ = c.exec_command(f"screen -ls | grep {screen_name}")
        screen_info = stdout.read().decode().strip()
        _, stdout2, _ = c.exec_command("nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null || echo 0")
        gpu = stdout2.read().decode().strip()
        
        started = screen_name in screen_info
        print(f"  {srv['name']}(seed={seed}): {'STARTED' if started else 'FAILED'} GPU={gpu}")
        c.close()

def check_progress():
    """Check training progress on all servers."""
    for srv in SERVERS:
        seed = srv["seed"]
        try:
            c = connect(srv)
            # Check process
            _, stdout1, _ = c.exec_command('pgrep -a python | grep mllm_07')
            proc = stdout1.read().decode().strip()
            running = "RUNNING" if "mllm_07" in proc else "DONE/IDLE"
            
            # Check log tail
            log_path = f"{BASE}/uni_s{seed}.log"
            _, stdout2, _ = c.exec_command(f"tail -5 {log_path} 2>/dev/null")
            log = stdout2.read().decode().strip()
            
            # Check checkpoint
            ckpt_dir = "/root/autodl-tmp/ML_2_final/artifacts/outputs/mllm_07_finetune/checkpoints"
            _, stdout3, _ = c.exec_command(f"ls {ckpt_dir}/fold*_best.pt 2>/dev/null | wc -l")
            n_ckpt = stdout3.read().decode().strip()
            
            # Check submission
            _, stdout4, _ = c.exec_command(f"ls -la {BASE}/submissions/uni_soup_s{seed}.csv 2>/dev/null")
            sub = stdout4.read().decode().strip()
            
            print(f"--- {srv['name']}(seed={seed}): {running} ---")
            print(f"  ckpts={n_ckpt} submit={'YES' if sub else 'NO'}")
            if log:
                print(f"  log: {log[-200:]}")
            c.close()
        except Exception as e:
            print(f"--- {srv['name']}: FAILED - {e} ---")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python deploy_soup.py [deploy|check]")
        sys.exit(1)
    
    cmd = sys.argv[1]
    if cmd == "deploy":
        deploy_and_start()
    elif cmd == "check":
        check_progress()
    else:
        print(f"Unknown command: {cmd}")
