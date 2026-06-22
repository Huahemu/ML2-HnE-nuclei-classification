#!/usr/bin/env python3
"""Post-training: Collect 5 fold checkpoints -> Model Soup -> Test inference -> CSV
Runs on s6 after all 5 folds complete on s1-s5.

Usage: python soup_and_submit.py
"""
import paramiko, time, os, sys
import numpy as np

PASSWORD = "WShFbn4HNS7E"
BASE = "/root/autodl-tmp/ML_2_final/fake_label"
CKPT_DIR = "/root/autodl-tmp/ML_2_final/artifacts/outputs/mllm_07_finetune/checkpoints"

AGG = {"name": "s6", "host": "connect.westb.seetacloud.com", "port": 28298}

FOLD_SERVERS = [
    {"name": "s1", "host": "connect.westd.seetacloud.com", "port": 31226, "fold": 0},
    {"name": "s2", "host": "connect.westd.seetacloud.com", "port": 17868, "fold": 1},
    {"name": "s3", "host": "connect.westd.seetacloud.com", "port": 47038, "fold": 2},
    {"name": "s4", "host": "connect.westd.seetacloud.com", "port": 49300, "fold": 3},
    {"name": "s5", "host": "connect.weste.seetacloud.com", "port": 34726, "fold": 4},
]

def ssh(srv):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(srv["host"], port=srv["port"], username="root", password=PASSWORD, timeout=30)
    return c

def check_done():
    """Check if all 5 folds have checkpoints."""
    for srv in FOLD_SERVERS:
        fold = srv["fold"]
        try:
            c = ssh(srv)
            _, stdout, _ = c.exec_command(f"ls -la {CKPT_DIR}/fold{fold}_best.pt 2>/dev/null")
            info = stdout.read().decode().strip()
            _, stdout2, _ = c.exec_command("pgrep -a python | grep mllm_07")
            proc = stdout2.read().decode().strip()
            has_ckpt = "fold" in info
            running = "mllm_07" in proc
            print(f"  {srv['name']} fold{fold}: ckpt={'YES' if has_ckpt else 'NO'} running={'YES' if running else 'NO'}")
            c.close()
        except Exception as e:
            print(f"  {srv['name']}: FAILED - {e}")
            return False
    return True

def gather_and_soup():
    """Phase 2: Collect all fold checkpoints to s6, make soup, predict test."""
    print("="*60)
    print("PHASE 2: Gather checkpoints -> Soup -> Predict -> CSV")
    print("="*60)
    
    c6 = ssh(AGG)
    sftp6 = c6.open_sftp()
    
    # Ensure target dir exists
    c6.exec_command(f"mkdir -p {CKPT_DIR}")
    time.sleep(1)
    
    # Step 1: Collect checkpoints from each server
    print("\nStep 1: Collecting 5 fold checkpoints...")
    ckpt_paths = []
    for srv in FOLD_SERVERS:
        fold = srv["fold"]
        remote_ckpt = f"{CKPT_DIR}/fold{fold}_best.pt"
        local_tmp = f"/tmp/fold{fold}_best.pt"
        
        c_src = ssh(srv)
        sftp_src = c_src.open_sftp()
        
        try:
            sftp_src.get(remote_ckpt, local_tmp)
            file_size = os.path.getsize(local_tmp)
            print(f"  fold{fold}: {file_size/1024/1024:.0f}MB from {srv['name']}")
            sftp_src.close()
            c_src.close()
            
            sftp6.put(local_tmp, remote_ckpt)
            ckpt_paths.append(remote_ckpt)
            os.remove(local_tmp)
        except Exception as e:
            print(f"  fold{fold}: FAILED - {e}")
            sftp_src.close()
            c_src.close()
    
    if len(ckpt_paths) < 5:
        print(f"ERROR: Only {len(ckpt_paths)}/5 checkpoints collected!")
        sftp6.close()
        c6.close()
        return
    
    print(f"\n  All 5 checkpoints collected to s6!")
    
    # Step 2: Verify checkpoints on s6 and print F1
    print("\nStep 2: Verifying checkpoints and per-fold F1...")
    verify_cmd = f"""cd {BASE}
/root/miniconda3/bin/python -c "
import torch, numpy as np
from pathlib import Path
ckpt_dir = Path('{CKPT_DIR}')
ckpt_files = sorted(ckpt_dir.glob('fold*_best.pt'))
print(f'Found {{len(ckpt_files)}} checkpoints')
f1_list = []
for f in ckpt_files:
    ckpt = torch.load(str(f), map_location='cpu', weights_only=True)
    f1 = ckpt.get('f1', 'N/A')
    fold_n = ckpt.get('fold', '?')
    print(f'  {{f.name}}: fold={{fold_n}} F1={{f1}}')
    if isinstance(f1, float):
        f1_list.append(f1)
if f1_list:
    print(f'  Avg F1: {{np.mean(f1_list):.4f}} +/- {{np.std(f1_list):.4f}}')
"
"""
    _, stdout, _ = c6.exec_command(verify_cmd, timeout=120)
    print(stdout.read().decode().strip())
    
    # Step 3: Model Soup (uniform average)
    print("\nStep 3: Uniform Model Soup...")
    soup_cmd = f"""cd {BASE}
/root/miniconda3/bin/python -c "
import torch, numpy as np
from pathlib import Path
ckpt_dir = Path('{CKPT_DIR}')
ckpt_files = sorted(ckpt_dir.glob('fold*_best.pt'))
all_c = [torch.load(str(f), map_location='cpu', weights_only=True) for f in ckpt_files]

# Uniform average encoder
soup_enc = {{}}
n = len(all_c)
first_enc = all_c[0]['enc']
for key in first_enc:
    soup_enc[key] = sum(c['enc'][key].float() for c in all_c) / n

# Uniform average head
soup_head = {{}}
first_head = all_c[0]['head']
for key in first_head:
    soup_head[key] = sum(c['head'][key].float() for c in all_c) / n

soup_path = ckpt_dir / 'uni_soup.pt'
torch.save({{'enc': soup_enc, 'head': soup_head, 'n_folds': n}}, str(soup_path))
print(f'Soup saved: {{soup_path}} ({{n}} folds)')
print(f'Encoder keys: {{len(soup_enc)}}')
print(f'Head keys: {{len(soup_head)}}')
"
"""
    _, stdout2, _ = c6.exec_command(soup_cmd, timeout=120)
    print(stdout2.read().decode().strip())
    
    # Step 4: Load soup into model and predict 61k test set
    print("\nStep 4: Soup model predicting 61881 test images...")
    predict_cmd = f"""cd {BASE}
export ML2_DATA_RAW=/root/autodl-tmp/ML_2_final/datasets/raw
export ML2_TEST_DIR=/root/autodl-tmp/ML_2_final/datasets/test_shuffled
export ML2_ARTIFACTS=/root/autodl-tmp/ML_2_final/artifacts
export ML2_MODELS=/root/autodl-tmp/ML_2_final/models
export HF_HOME=/root/autodl-tmp/ML_2_final/models
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

/root/miniconda3/bin/python -c "
import torch, numpy as np, sys, argparse, os
from pathlib import Path

# Setup path
sys.path.insert(0, '{BASE}')
sys.path.insert(0, '{BASE}/src')

from histo5 import config
from histo5.data.dataset import scan_test_dir, load_image
from histo5.data.transforms import build_eval_transform
from histo5.eval.submission import write_submission

# Build encoder same way as training script
from experiments.mllm_07_encoder_finetune import build_encoder, build_head

class Args:
    pass
args = Args()
args.encoder = 'uni'
args.device = 'cuda'

# Load encoder and head
enc = build_encoder(args, 'cuda')
head = build_head(1024, 5).to('cuda')

# Load soup weights
soup = torch.load('{CKPT_DIR}/uni_soup.pt', map_location='cuda', weights_only=True)

# Load encoder state dict (handle tower attribute)
_tower = enc.tower if hasattr(enc, 'tower') else enc
_tower.load_state_dict(soup['enc'])
head.load_state_dict(soup['head'])

enc.eval()
head.eval()

# Scan test dir
test_imgs = sorted(scan_test_dir(config.ML2_TEST_DIR))
print(f'Test images: {{len(test_imgs)}}')

# Run inference
eval_transform = build_eval_transform(224)
test_probs = np.zeros((len(test_imgs), 5), dtype=np.float32)
bs = 256

with torch.no_grad():
    for i in range(0, len(test_imgs), bs):
        batch_imgs = test_imgs[i:i+bs]
        batch_tensors = []
        for p in batch_imgs:
            img = load_image(p)
            t = eval_transform(img).unsqueeze(0)
            batch_tensors.append(t)
        x = torch.cat(batch_tensors, dim=0).to('cuda')
        feats = enc(x)
        probs = torch.softmax(head(feats), dim=1)
        test_probs[i:i+len(batch_imgs)] = probs.cpu().numpy()
        if (i//bs) % 10 == 0:
            print(f'  {{i}}/{{len(test_imgs)}}')

# Get filenames
filenames = [os.path.basename(p) for p in test_imgs]

# Write CSV submission
csv_path = '{BASE}/submissions/uni_soup_final.csv'
write_submission(filenames, test_probs, csv_path)

# Print class distribution
pred_class = test_probs.argmax(1)
for c in range(5):
    count = (pred_class == c).sum()
    print(f'  Class_{{c}}: {{count}} ({{count/len(pred_class)*100:.1f}}%)')

print(f'Done! Saved to {{csv_path}}')
"
"""
    _, stdout3, _ = c6.exec_command(predict_cmd, timeout=1800)
    result = stdout3.read().decode().strip()
    print(result)
    
    # Download final CSV to local
    print("\nStep 5: Downloading final CSV...")
    try:
        sftp6.get(f"{BASE}/submissions/uni_soup_final.csv", 
                   os.path.join(os.path.dirname(__file__), "uni_soup_final.csv"))
        print("  Downloaded to local: uni_soup_final.csv")
    except Exception as e:
        print(f"  Download FAILED: {e}")
    
    sftp6.close()
    c6.close()
    print("\n" + "="*60)
    print("ALL DONE!")
    print("="*60)

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd in ["check", "status"]:
        check_done()
    elif cmd == "run":
        # Check if all done first
        print("Checking training status...")
        if not check_done():
            print("\nNot all folds have checkpoints yet. Training still in progress.")
        else:
            print("\nAll 5 folds completed! Running soup + inference...")
            gather_and_soup()
    else:
        print(f"Usage: python soup_and_submit.py [check|run]")
