"""Analyze R2 OOF files: CV F1, class proportions, BBSE"""
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score

oof_dir = Path(r'F:\ML_2_final\fake_label\artifacts\outputs\oof')
n_classes = 5

# Find all R2 OOF files (complete, not partial)
r2_files = sorted(oof_dir.glob('finetune_*_r2.npz'))
# Exclude partial files
r2_files = [f for f in r2_files if 'partial' not in f.stem]

print(f"Found {len(r2_files)} R2 OOF files")
for f in r2_files:
    print(f"  {f.name}")
print()

# Load labels from the first file
labels = None
for f in r2_files:
    d = np.load(f, allow_pickle=True)
    if 'labels' in d:
        labels = d['labels']
        break

if labels is None:
    print("ERROR: No labels found")
    exit(1)

train_counts = np.bincount(labels, minlength=n_classes)
train_pi = train_counts / train_counts.sum()
print(f"Labels: n={len(labels)}, distribution={train_pi} (balanced={train_pi})")
print()

def compute_bbse(oof_probs, labels, test_probs=None, n_classes=5):
    """Compute BBSE-adjusted test proportions."""
    preds = oof_probs.argmax(axis=1)
    
    # Confusion matrix: C[i][j] = P(pred=j | true=i)
    C = np.zeros((n_classes, n_classes))
    for i in range(n_classes):
        mask = (labels == i)
        if mask.sum() == 0:
            continue
        for j in range(n_classes):
            C[i][j] = (preds[mask] == j).sum() / mask.sum()
    
    if test_probs is not None:
        # Use test predictions for mu
        test_preds = test_probs.argmax(axis=1)
        mu = np.bincount(test_preds, minlength=n_classes).astype(float)
        mu = mu / mu.sum()
    else:
        mu = preds.astype(float)
        mu = np.bincount(preds, minlength=n_classes).astype(float)
        mu = mu / mu.sum()
    
    # BBSE: solve C^T @ pi_hat = mu
    try:
        C_T = C.T + 1e-6 * np.eye(n_classes)
        pi_hat = np.linalg.solve(C_T, mu)
        pi_hat = np.maximum(pi_hat, 0)
        pi_hat = pi_hat / pi_hat.sum()
    except np.linalg.LinAlgError:
        pi_hat = mu
    
    # Soft proportion
    soft = oof_probs.mean(axis=0)
    
    # Test soft proportion
    test_soft = test_probs.mean(axis=0) if test_probs is not None else soft
    
    return {
        'naive': mu,
        'soft': soft,
        'bbse': pi_hat,
        'test_soft': test_soft,
    }

# Analyze each model
results = []
for f in r2_files:
    d = np.load(f, allow_pickle=True)
    
    if 'oof_probs' in d:
        probs = d['oof_probs']
    elif 'probs' in d:
        probs = d['probs']
    else:
        keys = [k for k in d.keys() if k not in ('labels', 'filenames', 'meta', 'f1s', 'completed_folds')]
        if len(keys) == 1:
            probs = d[keys[0]]
        else:
            print(f"WARNING: unknown keys {list(d.keys())} for {f.name}")
            continue
    
    if len(probs) != len(labels):
        print(f"WARNING: size mismatch probs={len(probs)} labels={len(labels)} for {f.name}")
        continue
    
    test_probs = d.get('test_probs', None)
    
    preds = probs.argmax(axis=1)
    f1 = f1_score(labels, preds, average='macro')
    
    result = compute_bbse(probs, labels, test_probs, n_classes)
    
    # Extract model info
    name = f.stem.replace('finetune_', '').replace('_r2', '')
    has_test = test_probs is not None
    
    results.append({
        'name': name,
        'f1': f1,
        'naive': result['naive'],
        'soft': result['soft'],
        'bbse': result['bbse'],
        'test_soft': result['test_soft'],
        'has_test': has_test,
        'file': f.name,
    })

# Print detailed table
print("=" * 140)
print("R2 OOF ANALYSIS (Complete files only)")
print("=" * 140)
print(f"{'Model':<30} {'CV F1':>7} {'Test':>4} | {'Naive C0':>8} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8} | {'Soft C0':>8} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8} | {'BBSE C0':>8} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8}")
print("-" * 140)

for r in results:
    n = r['naive']
    s = r['soft']
    b = r['bbse']
    ts = 'Y' if r['has_test'] else 'N'
    print(f"{r['name']:<30} {r['f1']:>7.4f} {ts:>4} | {n[0]:>8.2%} {n[1]:>8.2%} {n[2]:>8.2%} {n[3]:>8.2%} {n[4]:>8.2%} | {s[0]:>8.2%} {s[1]:>8.2%} {s[2]:>8.2%} {s[3]:>8.2%} {s[4]:>8.2%} | {b[0]:>8.2%} {b[1]:>8.2%} {b[2]:>8.2%} {b[3]:>8.2%} {b[4]:>8.2%}")

print()

# Average by architecture
from collections import defaultdict

def arch_key(name):
    parts = name.split('_')
    arch_parts = []
    for p in parts:
        if p.startswith('s') and p[1:].isdigit():
            break
        arch_parts.append(p)
    return '_'.join(arch_parts)

print("=" * 140)
print("R2 AVERAGE BY ARCHITECTURE")
print("=" * 140)
print(f"{'Arch':<25} {'N':>3} {'Avg F1':>8} | {'Naive C0':>8} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8} | {'Soft C0':>8} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8} | {'BBSE C0':>8} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8}")
print("-" * 140)

by_arch = defaultdict(list)
for r in results:
    arch = arch_key(r['name'])
    by_arch[arch].append(r)

for arch in sorted(by_arch.keys()):
    rs = by_arch[arch]
    n = len(rs)
    avg_f1 = np.mean([r['f1'] for r in rs])
    avg_naive = np.mean([r['naive'] for r in rs], axis=0)
    avg_soft = np.mean([r['soft'] for r in rs], axis=0)
    avg_bbse = np.mean([r['bbse'] for r in rs], axis=0)
    print(f"{arch:<25} {n:>3} {avg_f1:>8.4f} | {avg_naive[0]:>8.2%} {avg_naive[1]:>8.2%} {avg_naive[2]:>8.2%} {avg_naive[3]:>8.2%} {avg_naive[4]:>8.2%} | {avg_soft[0]:>8.2%} {avg_soft[1]:>8.2%} {avg_soft[2]:>8.2%} {avg_soft[3]:>8.2%} {avg_soft[4]:>8.2%} | {avg_bbse[0]:>8.2%} {avg_bbse[1]:>8.2%} {avg_bbse[2]:>8.2%} {avg_bbse[3]:>8.2%} {avg_bbse[4]:>8.2%}")

# Grand average
all_f1 = [r['f1'] for r in results]
all_naive = np.mean([r['naive'] for r in results], axis=0)
all_soft = np.mean([r['soft'] for r in results], axis=0)
all_bbse = np.mean([r['bbse'] for r in results], axis=0)
print("-" * 140)
print(f"{'ALL':<25} {len(results):>3} {np.mean(all_f1):>8.4f} | {all_naive[0]:>8.2%} {all_naive[1]:>8.2%} {all_naive[2]:>8.2%} {all_naive[3]:>8.2%} {all_naive[4]:>8.2%} | {all_soft[0]:>8.2%} {all_soft[1]:>8.2%} {all_soft[2]:>8.2%} {all_soft[3]:>8.2%} {all_soft[4]:>8.2%} | {all_bbse[0]:>8.2%} {all_bbse[1]:>8.2%} {all_bbse[2]:>8.2%} {all_bbse[3]:>8.2%} {all_bbse[4]:>8.2%}")

print()
print(f"Train reference:                   | {train_pi[0]:>8.2%} {train_pi[1]:>8.2%} {train_pi[2]:>8.2%} {train_pi[3]:>8.2%} {train_pi[4]:>8.2%}")

# Also check the partial qwen file
partial = oof_dir / 'finetune_qwen3vl_s0_r2_partial.npz'
if partial.exists():
    d = np.load(partial, allow_pickle=True)
    print(f"\n=== Qwen3vl_s0 PARTIAL OOF ===")
    print(f"Keys: {list(d.keys())}")
    for k in d.keys():
        v = d[k]
        if hasattr(v, 'shape'):
            print(f"  {k}: shape={v.shape}")
    if 'f1s' in d:
        print(f"Completed fold F1s: {d['f1s']}")

# Also check frozen_dinov2_vitb14_reg
frozen = oof_dir / 'frozen_dinov2_vitb14_reg.npz'
if frozen.exists():
    d = np.load(frozen, allow_pickle=True)
    print(f"\n=== Frozen DINOv2 ViT-B (T8 baseline) ===")
    print(f"Keys: {list(d.keys())}")
    for k in d.keys():
        v = d[k]
        if hasattr(v, 'shape'):
            print(f"  {k}: shape={v.shape}")
    if 'oof_probs' in d or 'probs' in d:
        probs = d.get('oof_probs', d.get('probs'))
        if len(probs) == len(labels):
            preds = probs.argmax(axis=1)
            f1 = f1_score(labels, preds, average='macro')
            print(f"  CV F1: {f1:.4f}")
