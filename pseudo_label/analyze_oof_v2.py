import numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.metrics import f1_score

oof_dir = Path("/root/autodl-tmp/ML_2_final/artifacts/outputs/oof")

# Collect R0 and R1 finetune models
r0_files = []
r1_files = []

for f in sorted(oof_dir.glob("finetune_*_s[012].npz")):
    name = f.stem
    if "_r1" not in name and "_r2" not in name:
        r0_files.append((name, f))

for f in sorted(oof_dir.glob("finetune_*_r1.npz")):
    name = f.stem
    r1_files.append((name, f))

# Also UNI and Qwen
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

n_classes = 5
train_counts = np.bincount(labels, minlength=n_classes)
train_pi = train_counts / train_counts.sum()
print(f"Labels shape: {labels.shape}, train_pi = {train_pi}")
print(f"Test set size: 61881")
print()


def compute_bbse(oof_probs, labels, test_probs, n_classes=5):
    """Compute BBSE-adjusted test proportions.

    C[i][j] = P(pred=j | true=i) estimated from OOF
    mu[j] = P(pred=j) in test set
    Solve C^T @ pi_hat = mu  =>  pi_hat = estimated test class proportions
    """
    oof_preds = oof_probs.argmax(axis=1)
    test_preds = test_probs.argmax(axis=1)

    # Confusion matrix from OOF: C[i][j] = P(pred=j | true=i)
    C = np.zeros((n_classes, n_classes))
    for i in range(n_classes):
        mask = (labels == i)
        if mask.sum() == 0:
            continue
        for j in range(n_classes):
            C[i][j] = (oof_preds[mask] == j).sum() / mask.sum()

    # Test predicted distribution
    test_pred_counts = np.bincount(test_preds, minlength=n_classes)
    mu = test_pred_counts / test_pred_counts.sum()

    # Naive test proportions (just argmax)
    naive = mu

    # Soft test proportions (mean probs)
    soft = test_probs.mean(axis=0)

    # BBSE: solve C^T @ pi_hat = mu
    try:
        C_T = C.T + 1e-6 * np.eye(n_classes)
        pi_hat = np.linalg.solve(C_T, mu)
        pi_hat = np.maximum(pi_hat, 0)
        pi_hat = pi_hat / pi_hat.sum()
    except np.linalg.LinAlgError:
        pi_hat = mu

    return {
        "naive": naive,
        "soft": soft,
        "bbse": pi_hat,
        "confusion": C,
    }


def analyze_model(name, filepath, labels, n_classes=5):
    d = np.load(filepath, allow_pickle=True)

    if "oof_probs" in d:
        oof_probs = d["oof_probs"]
    elif "probs" in d:
        oof_probs = d["probs"]
    else:
        keys = [k for k in d.keys() if k not in ("labels", "filenames", "meta", "f1s", "completed_folds", "test_probs", "test_filenames")]
        if len(keys) == 1:
            oof_probs = d[keys[0]]
        else:
            print(f"  WARNING: unknown keys {list(d.keys())} for {name}")
            return None

    if len(oof_probs) != len(labels):
        print(f"  WARNING: size mismatch probs={len(oof_probs)} labels={len(labels)} for {name}")
        return None

    # Check for test_probs
    test_probs = None
    if "test_probs" in d:
        test_probs = d["test_probs"]

    oof_preds = oof_probs.argmax(axis=1)
    f1 = f1_score(labels, oof_preds, average="macro")

    result = {"name": name, "f1": f1}

    if test_probs is not None:
        bbse_result = compute_bbse(oof_probs, labels, test_probs, n_classes)
        result["naive"] = bbse_result["naive"]
        result["soft"] = bbse_result["soft"]
        result["bbse"] = bbse_result["bbse"]
        result["confusion"] = bbse_result["confusion"]
        result["has_test"] = True
    else:
        # OOF-only naive proportions
        oof_pred_counts = np.bincount(oof_preds, minlength=n_classes)
        result["naive"] = oof_pred_counts / oof_pred_counts.sum()
        result["soft"] = oof_probs.mean(axis=0)
        result["bbse"] = np.array([0.2] * n_classes)  # N/A
        result["has_test"] = False

    return result


def arch_key(name):
    parts = name.replace("finetune_", "").split("_")
    arch_parts = []
    for p in parts:
        if p.startswith("s") and p[1:].isdigit():
            break
        if p == "r1" or p == "r2":
            break
        arch_parts.append(p)
    return "_".join(arch_parts)


# Process R0
print("=" * 140)
print("R0 MODELS (Round 0 - no pseudo labels)")
print("=" * 140)
hdr = f"{'Model':<42} {'CV F1':>7} {'Naive C0':>8} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8} | {'BBSE@pi C0':>10} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8}"
print(hdr)
print("-" * 140)

r0_results = []
for name, f in r0_files:
    r = analyze_model(name, f, labels)
    if r is None:
        continue
    r0_results.append(r)
    n = r["naive"]
    b = r["bbse"]
    tag = "" if r["has_test"] else " [OOF-only]"
    print(f'{r["name"]:<42} {r["f1"]:>7.4f} {n[0]:>8.2%} {n[1]:>8.2%} {n[2]:>8.2%} {n[3]:>8.2%} {n[4]:>8.2%} | {b[0]:>10.2%} {b[1]:>8.2%} {b[2]:>8.2%} {b[3]:>8.2%} {b[4]:>8.2%}{tag}')

print()

# Process R1
print("=" * 140)
print("R1 MODELS (Round 1 - with R0 pseudo labels)")
print("=" * 140)
print(hdr)
print("-" * 140)

r1_results = []
for name, f in r1_files:
    r = analyze_model(name, f, labels)
    if r is None:
        continue
    r1_results.append(r)
    n = r["naive"]
    b = r["bbse"]
    tag = "" if r["has_test"] else " [OOF-only]"
    print(f'{r["name"]:<42} {r["f1"]:>7.4f} {n[0]:>8.2%} {n[1]:>8.2%} {n[2]:>8.2%} {n[3]:>8.2%} {n[4]:>8.2%} | {b[0]:>10.2%} {b[1]:>8.2%} {b[2]:>8.2%} {b[3]:>8.2%} {b[4]:>8.2%}{tag}')

print()

# Summary: average per architecture
print()
print("=" * 140)
print("SUMMARY: Average by Architecture (Test-set estimates)")
print("=" * 140)

for round_name, results in [("R0", r0_results), ("R1", r1_results)]:
    print(f"\n--- {round_name} Average by Architecture ---")
    by_arch = defaultdict(list)
    for r in results:
        if r["has_test"]:
            arch = arch_key(r["name"])
            by_arch[arch].append(r)

    hdr2 = f"{'Arch':<25} {'N':>3} {'Avg F1':>8} {'Naive C0':>8} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8} | {'BBSE@pi C0':>10} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8}"
    print(hdr2)
    print("-" * 140)
    for arch in sorted(by_arch.keys()):
        rs = by_arch[arch]
        n = len(rs)
        avg_f1 = np.mean([r["f1"] for r in rs])
        avg_naive = np.mean([r["naive"] for r in rs], axis=0)
        avg_bbse = np.mean([r["bbse"] for r in rs], axis=0)
        print(f"{arch:<25} {n:>3} {avg_f1:>8.4f} {avg_naive[0]:>8.2%} {avg_naive[1]:>8.2%} {avg_naive[2]:>8.2%} {avg_naive[3]:>8.2%} {avg_naive[4]:>8.2%} | {avg_bbse[0]:>10.2%} {avg_bbse[1]:>8.2%} {avg_bbse[2]:>8.2%} {avg_bbse[3]:>8.2%} {avg_bbse[4]:>8.2%}")

    # Grand average
    if results:
        valid = [r for r in results if r["has_test"]]
        if valid:
            print(f"\n--- {round_name} Grand Average ---")
            avg_f1 = np.mean([r["f1"] for r in valid])
            avg_naive = np.mean([r["naive"] for r in valid], axis=0)
            avg_bbse = np.mean([r["bbse"] for r in valid], axis=0)
            avg_soft = np.mean([r["soft"] for r in valid], axis=0)
            print(f"{'ALL':<25} {len(valid):>3} {avg_f1:>8.4f} {avg_naive[0]:>8.2%} {avg_naive[1]:>8.2%} {avg_naive[2]:>8.2%} {avg_naive[3]:>8.2%} {avg_naive[4]:>8.2%} | {avg_bbse[0]:>10.2%} {avg_bbse[1]:>8.2%} {avg_bbse[2]:>8.2%} {avg_bbse[3]:>8.2%} {avg_bbse[4]:>8.2%}")
            print(f"{'Soft avg':<25} {'':>3} {'':>8} {avg_soft[0]:>8.2%} {avg_soft[1]:>8.2%} {avg_soft[2]:>8.2%} {avg_soft[3]:>8.2%} {avg_soft[4]:>8.2%}")

print(f"\nTrain reference (balanced):            {train_pi[0]:>8.2%} {train_pi[1]:>8.2%} {train_pi[2]:>8.2%} {train_pi[3]:>8.2%} {train_pi[4]:>8.2%}")

# R0 vs R1 comparison
print()
print("=" * 140)
print("R0 vs R1 COMPARISON (Average BBSE@pi per architecture)")
print("=" * 140)
r0_by_arch = defaultdict(list)
r1_by_arch = defaultdict(list)
for r in r0_results:
    if r["has_test"]:
        r0_by_arch[arch_key(r["name"])].append(r)
for r in r1_results:
    if r["has_test"]:
        r1_by_arch[arch_key(r["name"])].append(r)

all_archs = sorted(set(list(r0_by_arch.keys()) + list(r1_by_arch.keys())))
print(f"{'Arch':<25} {'R0 F1':>8} {'R1 F1':>8} {'Delta':>7} | {'R0 BBSE C0':>10} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8} | {'R1 BBSE C0':>10} {'C1':>8} {'C2':>8} {'C3':>8} {'C4':>8}")
print("-" * 150)
for arch in all_archs:
    r0_f1 = np.mean([r["f1"] for r in r0_by_arch[arch]]) if arch in r0_by_arch else 0
    r1_f1 = np.mean([r["f1"] for r in r1_by_arch[arch]]) if arch in r1_by_arch else 0
    delta = r1_f1 - r0_f1 if arch in r0_by_arch and arch in r1_by_arch else 0
    r0_bbse = np.mean([r["bbse"] for r in r0_by_arch[arch]], axis=0) if arch in r0_by_arch else np.zeros(5)
    r1_bbse = np.mean([r["bbse"] for r in r1_by_arch[arch]], axis=0) if arch in r1_by_arch else np.zeros(5)
    r0_tag = "" if arch in r0_by_arch else "  N/A"
    r1_tag = "" if arch in r1_by_arch else "  N/A"
    print(f"{arch:<25} {r0_f1:>8.4f} {r1_f1:>8.4f} {delta:>+7.4f} | {r0_bbse[0]:>10.2%} {r0_bbse[1]:>8.2%} {r0_bbse[2]:>8.2%} {r0_bbse[3]:>8.2%} {r0_bbse[4]:>8.2%} | {r1_bbse[0]:>10.2%} {r1_bbse[1]:>8.2%} {r1_bbse[2]:>8.2%} {r1_bbse[3]:>8.2%} {r1_bbse[4]:>8.2%}")
