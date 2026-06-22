#!/usr/bin/env python3
"""Deploy UNI 5-fold training to 5 servers via paramiko.

Each server trains exactly ONE fold of UNI (f2l6+emb):
  s1 -> fold 0
  s2 -> fold 1
  s3 -> fold 2
  s4 -> fold 3
  s5 -> fold 4

After all 5 folds complete, gather checkpoints on s6 for Model Soup + counterexample training.
"""
import paramiko
import os
import sys
import time

# ---- Config ----
PASSWORD = "WShFbn4HNS7E"
REMOTE_BASE = "/root/autodl-tmp/ML_2_final/fake_label"
SCRIPT_LOCAL = os.path.join(os.path.dirname(__file__), "mllm_07_encoder_finetune_ORIGINAL.py")
SCRIPT_REMOTE = f"{REMOTE_BASE}/experiments/mllm_07_encoder_finetune.py"
FOCUS_CSV_LOCAL = os.path.join(os.path.dirname(__file__), "c2c4_focus.csv")
FOCUS_CSV_REMOTE = f"{REMOTE_BASE}/c2c4_focus.csv"
PSEUDO_CSV_LOCAL = os.path.join(os.path.dirname(__file__), "pseudo_round3.csv")
PSEUDO_CSV_REMOTE = f"{REMOTE_BASE}/pseudo_round3.csv"

SERVERS = [
    {"name": "s1", "host": "connect.westd.seetacloud.com", "port": 31226, "fold": 0},
    {"name": "s2", "host": "connect.westd.seetacloud.com", "port": 17868, "fold": 1},
    {"name": "s3", "host": "connect.westd.seetacloud.com", "port": 47038, "fold": 2},
    {"name": "s4", "host": "connect.westd.seetacloud.com", "port": 49300, "fold": 3},
    {"name": "s5", "host": "connect.weste.seetacloud.com", "port": 34726, "fold": 4},
]

# UNI training config
ENCODER = "uni"
FIRST_BLOCKS = 2
LAST_BLOCKS = 6
UNFREEZE_EMBED = True
EPOCHS = 30
ENC_LR = "2e-4"
HEAD_LR = "1e-3"
BATCH_SIZE = 32
SEED = 42
FOCUS_WEIGHT = 5
INFER_BS = 256


def make_train_command(fold):
    """Generate the training command for a specific fold."""
    cmd = (
        f"/root/miniconda3/bin/python {SCRIPT_REMOTE} "
        f"--encoder {ENCODER} "
        f"--first-blocks {FIRST_BLOCKS} --last-blocks {LAST_BLOCKS} "
    )
    if UNFREEZE_EMBED:
        cmd += "--unfreeze-embed "
    cmd += (
        f"--folds {fold} "
        f"--epochs {EPOCHS} --enc-lr {ENC_LR} --head-lr {HEAD_LR} "
        f"--batch-size {BATCH_SIZE} --seed {SEED} "
        f"--focus-csv {FOCUS_CSV_REMOTE} --focus-weight {FOCUS_WEIGHT} "
        f"--pseudo-csv {PSEUDO_CSV_REMOTE} "
        f"--write-oof "
        f"--submit {REMOTE_BASE}/submissions/uni_fold{fold}.csv "
        f"--test-dir /root/autodl-tmp/ML_2_final/datasets/test_shuffled "
        f"--infer-batch-size {INFER_BS} "
        f"--run-name uni_f2l6_emb_focus_s{SEED}"
    )
    return cmd


def connect_server(srv):
    """Connect to a server via paramiko."""
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    print(f"  Connecting to {srv['name']} ({srv['host']}:{srv['port']})...")
    client.connect(srv["host"], port=srv["port"], username="root", password=PASSWORD,
                   timeout=30)
    return client


def upload_file(client, local_path, remote_path):
    """Upload a file via SFTP."""
    sftp = client.open_sftp()
    try:
        sftp.put(local_path, remote_path)
        print(f"    Uploaded: {os.path.basename(local_path)} -> {remote_path}")
    finally:
        sftp.close()


def run_cmd(client, cmd, desc="", timeout=10):
    """Run a command and return stdout/stderr."""
    print(f"    [{desc}] Running: {cmd[:120]}...")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode("utf-8", errors="replace").strip()
    err = stderr.read().decode("utf-8", errors="replace").strip()
    return out, err


def kill_existing_training(client, srv_name):
    """Kill any existing mllm_07 training on this server."""
    # Kill screen sessions with our naming pattern
    out, err = run_cmd(client,
        "screen -ls | grep -E 'uni_fold|uni_r4' | cut -d. -f1 | xargs -I{} screen -X -S {} quit 2>/dev/null; "
        "pkill -f 'mllm_07_encoder_finetune.*uni' 2>/dev/null; echo DONE",
        desc=f"Kill existing training on {srv_name}", timeout=15)
    print(f"    Kill result: {out}")


def start_training(client, srv, cmd):
    """Start training in a screen session."""
    screen_name = f"uni_fold{srv['fold']}"
    # Create screen and run training
    full_cmd = (
        f'screen -dmS {screen_name} bash -c "'
        f'source /root/autodl-tmp/ML_2_final/fake_label/ENV.sh 2>/dev/null; '
        f'{cmd} 2>&1 | tee {REMOTE_BASE}/uni_fold{srv["fold"]}.log; '
        f'echo TRAINING_DONE >> {REMOTE_BASE}/uni_fold{srv["fold"]}.log"'
    )
    out, err = run_cmd(client, full_cmd, desc=f"Start fold {srv['fold']}", timeout=15)
    time.sleep(2)
    # Verify screen is running
    out2, _ = run_cmd(client, f"screen -ls | grep {screen_name}", desc="Verify screen", timeout=10)
    if screen_name in out2:
        print(f"    ✅ Screen '{screen_name}' started on {srv['name']}")
    else:
        print(f"    ❌ Screen '{screen_name}' NOT found on {srv['name']}! err={err}")


def main():
    print("=" * 70)
    print("UNI 5-Fold Training Deployment")
    print("=" * 70)

    # Verify local files exist
    for path in [SCRIPT_LOCAL, FOCUS_CSV_LOCAL, PSEUDO_CSV_LOCAL]:
        if not os.path.exists(path):
            print(f"❌ Local file not found: {path}")
            sys.exit(1)
        print(f"  ✅ {os.path.basename(path)} ({os.path.getsize(path)} bytes)")

    # Connect and deploy to each server
    for srv in SERVERS:
        print(f"\n--- {srv['name']} (fold {srv['fold']}) ---")
        try:
            client = connect_server(srv)

            # 1. Kill any existing training
            kill_existing_training(client, srv["name"])

            # 2. Upload fixed script
            upload_file(client, SCRIPT_LOCAL, SCRIPT_REMOTE)

            # 3. Upload CSV files
            upload_file(client, FOCUS_CSV_LOCAL, FOCUS_CSV_REMOTE)
            upload_file(client, PSEUDO_CSV_LOCAL, PSEUDO_CSV_REMOTE)

            # 4. Create submissions dir
            run_cmd(client, f"mkdir -p {REMOTE_BASE}/submissions", desc="mkdir submissions")

            # 5. Clean up old checkpoints from previous runs
            run_cmd(client,
                f"rm -f {REMOTE_BASE}/artifacts/outputs/mllm_07_finetune/checkpoints/fold*_best.pt 2>/dev/null; "
                f"rm -f {REMOTE_BASE}/artifacts/outputs/oof/finetune_uni_f2l6_emb_focus*.npz 2>/dev/null; "
                f"echo CLEANED",
                desc="Clean old checkpoints", timeout=10)

            # 6. Start training
            cmd = make_train_command(srv["fold"])
            print(f"    Command: {cmd}")
            start_training(client, srv, cmd)

            client.close()
            print(f"  ✅ {srv['name']} deployed successfully")

        except Exception as e:
            print(f"  ❌ {srv['name']} FAILED: {e}")

    print("\n" + "=" * 70)
    print("Deployment complete. Monitor with:")
    for srv in SERVERS:
        fold = srv["fold"]
        print(f"  {srv['name']}: ssh -p {srv['port']} root@{srv['host']} "
              f"'tail -5 {REMOTE_BASE}/uni_fold{fold}.log'")
    print("=" * 70)


if __name__ == "__main__":
    main()
