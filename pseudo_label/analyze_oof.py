import numpy as np
import os
from pathlib import Path
from collections import defaultdict
from sklearn.metrics import f1_score

oof_dir = Path("/root/autodl-tmp/ML_2_final/artifacts/outputs/oof")

# Define R0 and R1 finetune models
# R0 = finetune_*_s[012].npz (no _r1 suffix, no _r2 suffix)
# R1 = finetune_*_s[012]_r1.npz

r0_files = []
r1_files = []

for f in sorted(oof_dir.glob("finetune_*_s[012].npz")):
    name = f.stem
    if "_r1" not in name and "_r2" not in name:
        r0_files.append((name, f))

for f in sorted(oof_dir.glob("finetune_*_r1.npz")):
    name = f.stem
    r1_files.append((name, f))

# Also check for UNI and Qwen R0/R1
for f in sorted(oof_dir.glob("finetune_uni*.npz")):
    name = f.stem
    if "_r1" in name and "_r2" not in name:
        r1_files.append((name, f))
    elif "_r1" not in name and "_r2" not in name:
        r0_files.append((name, f))

for f in sorted(oof_dir.glob("finetune_qwen*.npz")):
    name = f.stem
    if "partial" in name or "smoke" in name:
        continue
    if "_r1" in name and "_r2" not in name:
        r1_files.append((name, f))
    elif "_r1" not in name and "_r2" not in name:
        r0_files.append((name, f))

r0_files.sort(key=lambda x: x[0])
r1_files.sort(key=lambda x: x[0])

print("=== R0 files ===")
for name, f in r0_files:
    print(f"  {name}")
print()
print("=== R1 files ===")
for name, f in r1_files:
    print(f"  {name}")
print()

# Load labels
labels = None
for name, f in r0_files:
    try:
        d = np.load(f, allow_pickle=True)
        if "labels" in d:
            labels = d["labels"]
            break
    except:
        pass

if labels is None:
    print("ERROR: Could not find labels")
    exit(1)

n_classes = 5
train_counts = np.bincount(labels, minlength=n_classes)
train_pi = train_counts / train_counts.sum()
print(f"Labels shape: {labels.shape}, n_classes={n_classes}")
print(f"Train class distribution (pi): {train_pi}")
print(f"Train class counts: {train_counts}")
print()


def compute_bbse(oof_probs, labels, n_classes=5):
    """Compute BBSE-adjusted test proportions from OOF probabilities."""
    preds = oof_probs.argmax(axis=1)

    # Confusion matrix: C[i][j] = P(pred=j | true=i)
    C = np.zeros((n_classes, n_classes))
    for i in range(n_classes):
        mask = (labels == i)
        if mask.sum() == 0:
            continue
        for j in range(n_classes):
            C[i][j] = (preds[mask] == j).sum() / mask.sum()

    # Test predicted distribution: mu[j] = P(pred=j) in test
    test_pred_counts = np.bincount(preds, minlength=n_classes)
    mu = test_pred_counts / test_pred_counts.sum()

    # BBSE: solve C^T @ pi_hat = mu  =>  pi_hat = (C^T)^-1 @ mu
    try:
        C_T = C.T + 1e-6 * np.eye(n_classes)  # regularize
        pi_hat = np.linalg.solve(C_T, mu)
        pi_hat = np.maximum(pi_hat, 0)
        pi_hat = pi_hat / pi_hat.sum()
    except np.linalg.LinAlgError:
        pi_hat = mu  # fallback to naive

    # Also compute naive proportions (argmax)
    naive = mu

    # Soft proportion (mean of softmax probs)
    soft_prop = oof_probs.mean(axis=0)

    return {
        "naive": naive,
        "soft": soft_prop,
        "bbse": pi_hat,
        "confusion": C,
    }


def analyze_model(name, filepath, labels, n_classes=5):
    d = np.load(filepath, allow_pickle=True)

    # Get OOF probs - may be stored differently
    if "oof_probs" in d:
        probs = d["oof_probs"]
    elif "probs" in d:
        probs = d["probs"]
    else:
        keys = [k for k in d.keys() if k not in ("labels", "filenames", "meta", "f1s", "completed_folds")]
        if len(keys) == 1:
            probs = d[keys[0]]
        else:
            print(f"  WARNING: unknown keys {list(d.keys())} for {name}")
            return None

    # Match size with labels
    if len(probs) != len(labels):
        print(f"  WARNING: size mismatch probs={len(probs)} labels={len(labels)} for {name}")
        return None

    preds = probs.argmax(axis=1)
    f1 = f1_score(labels, preds, average="macro")

    result = compute_bbse(probs, labels, n_classes)

    return {
        "name": name,
        "f1": f1,
        "naive": result["naive"],
        "soft": result["soft"],
        "bbse": result["bbse"],
        "confusion": result["confusion"],
    }


# Process R0
print("=" * 130)
print("R0 MODELS (Round 0 - no pseudo labels)")
print("=" * 130)
hdr = f"{'Model':<42} {'CV F1':>7} {'Naive C0':>8} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8} | {'BBSE C0':>8} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8}"
print(hdr)
print("-" * 130)

r0_results = []
for name, f in r0_files:
    r = analyze_model(name, f, labels)
    if r is None:
        continue
    r0_results.append(r)
    n = r["naive"]
    b = r["bbse"]
    print(f'{r["name"]:<42} {r["f1"]:>7.4f} {n[0]:>8.2%} {n[1]:>8.2%} {n[2]:>8.2%} {n[3]:>8.2%} {n[4]:>8.2%} | {b[0]:>8.2%} {b[1]:>8.2%} {b[2]:>8.2%} {b[3]:>8.2%} {b[4]:>8.2%}')

print()

# Process R1
print("=" * 130)
print("R1 MODELS (Round 1 - with R0 pseudo labels)")
print("=" * 130)
print(hdr)
print("-" * 130)

r1_results = []
for name, f in r1_files:
    r = analyze_model(name, f, labels)
    if r is None:
        continue
    r1_results.append(r)
    n = r["naive"]
    b = r["bbse"]
    print(f'{r["name"]:<42} {r["f1"]:>7.4f} {n[0]:>8.2%} {n[1]:>8.2%} {n[2]:>8.2%} {n[3]:>8.2%} {n[4]:>8.2%} | {b[0]:>8.2%} {b[1]:>8.2%} {b[2]:>8.2%} {b[3]:>8.2%} {b[4]:>8.2%}')

print()

# Summary: average per architecture
print()
print("=" * 130)
print("SUMMARY: Average by Architecture")
print("=" * 130)


def arch_key(name):
    """Extract architecture from run name."""
    parts = name.replace("finetune_", "").split("_")
    arch_parts = []
    for p in parts:
        if p.startswith("s") and p[1:].isdigit():
            break
        if p == "r1":
            break
        arch_parts.append(p)
    return "_".join(arch_parts)


for round_name, results in [("R0", r0_results), ("R1", r1_results)]:
    print(f"\n--- {round_name} Average by Architecture ---")
    by_arch = defaultdict(list)
    for r in results:
        arch = arch_key(r["name"])
        by_arch[arch].append(r)

    hdr2 = f"{'Arch':<25} {'N':>3} {'Avg F1':>8} {'Naive C0':>8} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8} | {'BBSE C0':>8} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8}"
    print(hdr2)
    print("-" * 130)
    for arch in sorted(by_arch.keys()):
        rs = by_arch[arch]
        n = len(rs)
        avg_f1 = np.mean([r["f1"] for r in rs])
        avg_naive = np.mean([r["naive"] for r in rs], axis=0)
        avg_bbse = np.mean([r["bbse"] for r in rs], axis=0)
        print(f"{arch:<25} {n:>3} {avg_f1:>8.4f} {avg_naive[0]:>8.2%} {avg_naive[1]:>8.2%} {avg_naive[2]:>8.2%} {avg_naive[3]:>8.2%} {avg_naive[4]:>8.2%} | {avg_bbse[0]:>8.2%} {avg_bbse[1]:>8.2%} {avg_bbse[2]:>8.2%} {avg_bbse[3]:>8.2%} {avg_bbse[4]:>8.2%}")

    # Grand average
    if results:
        print(f"\n--- {round_name} Grand Average ---")
        all_f1 = [r["f1"] for r in results]
        all_naive = np.mean([r["naive"] for r in results], axis=0)
        all_bbse = np.mean([r["bbse"] for r in results], axis=0)
        print(f"{'ALL':<25} {len(results):>3} {np.mean(all_f1):>8.4f} {all_naive[0]:>8.2%} {all_naive[1]:>8.2%} {all_naive[2]:>8.2%} {all_naive[3]:>8.2%} {all_naive[4]:>8.2%} | {all_bbse[0]:>8.2%} {all_bbse[1]:>8.2%} {all_bbse[2]:>8.2%} {all_bbse[3]:>8.2%} {all_bbse[4]:>8.2%}")

# Train distribution reference
print(f"\nTrain reference:                   {train_pi[0]:>8.2%} {train_pi[1]:>8.2%} {train_pi[2]:>8.2%} {train_pi[3]:>8.2%} {train_pi[4]:>8.2%}")

# Also compute Soft proportions (mean of softmax probs)
print()
print("=" * 130)
print("SOFT PROPORTIONS (mean softmax probs) - for comparison")
print("=" * 130)
for round_name, results in [("R0", r0_results), ("R1", r1_results)]:
    print(f"\n--- {round_name} Soft Proportions by Architecture ---")
    by_arch = defaultdict(list)
    for r in results:
        arch = arch_key(r["name"])
        by_arch[arch].append(r)

    hdr3 = f"{'Arch':<25} {'N':>3} {'Avg F1':>8} {'Soft C0':>8} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8}"
    print(hdr3)
    print("-" * 80)
    for arch in sorted(by_arch.keys()):
        rs = by_arch[arch]
        n = len(rs)
        avg_f1 = np.mean([r["f1"] for r in rs])
        avg_soft = np.mean([r["soft"] for r in rs], axis=0)
        print(f"{arch:<25} {n:>3} {avg_f1:>8.4f} {avg_soft[0]:>8.2%} {avg_soft[1]:>8.2%} {avg_soft[2]:>8.2%} {avg_soft[3]:>8.2%} {avg_soft[4]:>8.2%}")
