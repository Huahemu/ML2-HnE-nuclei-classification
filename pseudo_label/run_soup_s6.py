#!/usr/bin/env python3
"""Run on s6: collect 5 fold checkpoints from s1-s5, soup, predict 61k, write CSV."""
import os, sys, time
import numpy as np
import torch
sys.path.insert(0, '/root/autodl-tmp/ML_2_final/fake_label')
sys.path.insert(0, '/root/autodl-tmp/ML_2_final/fake_label/src')

from histo5 import config
from histo5.data.dataset import scan_test_dir, load_image
from histo5.data.transforms import build_eval_transform
from histo5.eval.submission import write_submission
from pathlib import Path

BASE = Path('/root/autodl-tmp/ML_2_final/fake_label')
CKPT_DIR = Path('/root/autodl-tmp/ML_2_final/artifacts/outputs/mllm_07_finetune/checkpoints')
PASSWORD = 'WShFbn4HNS7E'
SERVERS = [
    ('s1', 'connect.westd.seetacloud.com', 31226, 0),
    ('s2', 'connect.westd.seetacloud.com', 17868, 1),
    ('s3', 'connect.westd.seetacloud.com', 47038, 2),
    ('s4', 'connect.westd.seetacloud.com', 49300, 3),
    ('s5', 'connect.weste.seetacloud.com', 34726, 4),
]

def collect():
    import paramiko
    print('=== Step 1: Collect checkpoints ===')
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for name, host, port, fold in SERVERS:
        remote = f'{CKPT_DIR}/fold{fold}_best.pt'
        local = f'/tmp/fold{fold}_best.pt'
        c = paramiko.SSHClient()
        c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        c.connect(host, port=port, username='root', password=PASSWORD, timeout=30)
        sftp = c.open_sftp()
        try:
            sftp.get(remote, local)
            sz = os.path.getsize(local)
            print(f'  fold{fold} from {name}: {sz/1024/1024:.0f}MB')
            sftp.close(); c.close()
            # Just keep in /tmp
        except Exception as exc:
            print(f'  fold{fold} FAILED: {exc}')
            try: sftp.close(); c.close()
            except: pass

def soup():
    print('\n=== Step 2: Uniform Model Soup ===')
    files = sorted([f'/tmp/fold{i}_best.pt' for i in range(5)])
    all_ckpt = [torch.load(f, map_location='cpu', weights_only=True) for f in files if os.path.exists(f)]
    if len(all_ckpt) < 5:
        print(f'ERROR: only {len(all_ckpt)}/5 checkpoints found!')
        sys.exit(1)
    for i, ckpt in enumerate(all_ckpt):
        print(f'  fold{i} F1={ckpt.get("f1", "N/A")}')
    
    n = len(all_ckpt)
    soup_enc = {}
    soup_head = {}
    for key in all_ckpt[0]['enc']:
        soup_enc[key] = sum(c['enc'][key].float() for c in all_ckpt) / n
    for key in all_ckpt[0]['head']:
        soup_head[key] = sum(c['head'][key].float() for c in all_ckpt) / n
    
    soup_path = CKPT_DIR / 'uni_soup.pt'
    torch.save({'enc': soup_enc, 'head': soup_head, 'n_folds': n}, str(soup_path))
    print(f'  Soup saved: {soup_path}')

def predict():
    print('\n=== Step 3: Predict 61881 test images ===')
    from experiments.mllm_07_encoder_finetune import build_encoder, build_head
    
    class Args:
        pass
    args = Args()
    args.encoder = 'uni'
    args.first_blocks = 2
    args.last_blocks = 6
    args.device = 'cuda'
    args.dino_feature = 'cls_mean'
    args.image_size = 224
    args.full_finetune = False
    args.unfreeze_embed = False
    args.lora_r = 0
    
    enc = build_encoder(args, 'cuda')
    head = build_head(1024, 5).to('cuda')
    
    soup = torch.load(str(CKPT_DIR / 'uni_soup.pt'), map_location='cuda', weights_only=True)
    _tower = enc.tower if hasattr(enc, 'tower') else enc
    _tower.load_state_dict(soup['enc'])
    head.load_state_dict(soup['head'])
    enc.eval(); head.eval()
    
    test_imgs = sorted(scan_test_dir(config.ML2_TEST_DIR))
    print(f'  Test images: {len(test_imgs)}')
    
    eval_transform = build_eval_transform(224)
    test_probs = np.zeros((len(test_imgs), 5), dtype=np.float32)
    bs = 256
    
    with torch.no_grad():
        for i in range(0, len(test_imgs), bs):
            batch = test_imgs[i:i+bs]
            tensors = [eval_transform(load_image(p)).unsqueeze(0) for p in batch]
            x = torch.cat(tensors, 0).to('cuda')
            feats = enc(x)
            probs = torch.softmax(head(feats), 1)
            test_probs[i:i+len(batch)] = probs.cpu().numpy()
            if i % 2560 == 0:
                print(f'    {i}/{len(test_imgs)}')
    
    filenames = [os.path.basename(p) for p in test_imgs]
    csv_path = str(BASE / 'submissions' / 'uni_soup_final.csv')
    write_submission(filenames, test_probs, csv_path)
    
    preds = test_probs.argmax(1)
    for c in range(5):
        n = (preds == c).sum()
        print(f'  Class_{c}: {n} ({n/len(preds)*100:.1f}%)')
    print(f'  CSV saved: {csv_path}')

if __name__ == '__main__':
    collect()
    soup()
    predict()
    print('\n=== DONE ===')
