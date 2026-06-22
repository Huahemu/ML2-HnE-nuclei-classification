import numpy as np
import os
from sklearn.metrics import f1_score, precision_score, recall_score

oof_dir = "artifacts/outputs/oof"
r3_dir = "artifacts/outputs/oof_r3only"
pi = np.array([0.40, 0.09, 0.15, 0.19, 0.18])

def bbse_adjust(oof_probs, labels, test_probs, pi_target, reg=1e-3):
    n_classes = oof_probs.shape[1]
    preds_oof = oof_probs.argmax(axis=1)
    C = np.zeros((n_classes, n_classes))
    for i in range(len(labels)):
        C[preds_oof[i], labels[i]] += 1
    C += reg
    for j in range(n_classes):
        C[:, j] /= C[:, j].sum()
    preds_test = test_probs.argmax(axis=1)
    p_hat = np.bincount(preds_test, minlength=n_classes).astype(float)
    p_hat /= p_hat.sum()
    try:
        pi_hat = np.linalg.lstsq(C, p_hat, rcond=None)[0]
        pi_hat = np.clip(pi_hat, 1e-6, None)
        pi_hat /= pi_hat.sum()
    except:
        pi_hat = p_hat
    ratio = pi_target / pi_hat
    adjusted = test_probs * ratio[np.newaxis, :]
    return adjusted, pi_hat

def full_metrics(name, oof_probs, labels, test_probs, pi_target):
    n_classes = oof_probs.shape[1]
    preds_oof = oof_probs.argmax(axis=1)
    macro_f1 = f1_score(labels, preds_oof, average="macro")
    pc_f1 = f1_score(labels, preds_oof, average=None)
    pc_prec = precision_score(labels, preds_oof, average=None, zero_division=0)
    pc_recall = recall_score(labels, preds_oof, average=None, zero_division=0)

    # Raw test marginal
    preds_raw = test_probs.argmax(axis=1)
    raw_counts = np.bincount(preds_raw, minlength=n_classes)
    raw_marginal = raw_counts / len(preds_raw)

    # BBSE adjusted
    adj_probs, pi_hat = bbse_adjust(oof_probs, labels, test_probs, pi_target)
    preds_adj = adj_probs.argmax(axis=1)
    adj_counts = np.bincount(preds_adj, minlength=n_classes)
    adj_marginal = adj_counts / len(preds_adj)

    # Train marginal (from labels)
    train_counts = np.bincount(labels, minlength=n_classes)
    train_marginal = train_counts / len(labels)

    return {
        "name": name,
        "macro_f1": macro_f1,
        "pc_f1": pc_f1,
        "pc_prec": pc_prec,
        "pc_recall": pc_recall,
        "raw_counts": raw_counts,
        "raw_marginal": raw_marginal,
        "adj_counts": adj_counts,
        "adj_marginal": adj_marginal,
        "train_marginal": train_marginal,
        "pi_hat": pi_hat,
        "test_probs": test_probs,
        "oof_probs": oof_probs,
        "labels": labels,
    }

# ============================================================
# PART 1: FOLD 5-fold CV models
# ============================================================
print("=" * 100)
print("PART 1: 5-FOLD CV 模型 (真OOF, 可信指标)")
print("=" * 100)

fold_models = ["vitb_f2l4", "vitb_f4l6", "vits_f2l4", "biomedclip", "uni"]
fold_res = {}

for model in fold_models:
    fpath = os.path.join(oof_dir, f"finetune_FOLD_{model}.npz")
    if not os.path.exists(fpath):
        print(f"  {model}: NOT FOUND"); continue
    d = np.load(fpath, allow_pickle=True)
    fold_res[model] = full_metrics(model, d["oof_probs"], d["labels"], d["test_probs"], pi)

# Per-model detail
for model, r in fold_res.items():
    print(f"\n{'─'*60}")
    print(f"  {model}")
    print(f"{'─'*60}")
    print(f"  OOF macro-F1:  {r['macro_f1']:.4f}")
    print(f"  {'':>16} {'C0':>7} {'C1':>7} {'C2':>7} {'C3':>7} {'C4':>7}")
    print(f"  {'F1':>16} " + "  ".join([f"{r['pc_f1'][i]:>7.3f}" for i in range(5)]))
    print(f"  {'Precision':>16} " + "  ".join([f"{r['pc_prec'][i]:>7.3f}" for i in range(5)]))
    print(f"  {'Recall':>16} " + "  ".join([f"{r['pc_recall'][i]:>7.3f}" for i in range(5)]))
    print(f"  {'Train marginal':>16} " + "  ".join([f"{r['train_marginal'][i]:>7.3f}" for i in range(5)]))
    print(f"  {'Raw test %':>16} " + "  ".join([f"{r['raw_marginal'][i]:>7.3f}" for i in range(5)]))
    print(f"  {'BBSE@pi test %':>16} " + "  ".join([f"{r['adj_marginal'][i]:>7.3f}" for i in range(5)]))
    print(f"  {'Target pi':>16} " + "  ".join([f"{pi[i]:>7.3f}" for i in range(5)]))
    print(f"  {'Raw counts':>16} " + "  ".join([f"{r['raw_counts'][i]:>7d}" for i in range(5)]))
    print(f"  {'BBSE counts':>16} " + "  ".join([f"{r['adj_counts'][i]:>7d}" for i in range(5)]))

# FOLD summary table
print(f"\n{'='*100}")
print("FOLD 汇总表")
print(f"{'='*100}")
print(f"{'Model':<16} {'macroF1':>8} {'C0_F1':>6} {'C1_F1':>6} {'C2_F1':>6} {'C3_F1':>6} {'C4_F1':>6} | {'C0_P':>5} {'C1_P':>5} {'C2_P':>5} {'C3_P':>5} {'C4_P':>5} | {'C0_R':>5} {'C1_R':>5} {'C2_R':>5} {'C3_R':>5} {'C4_R':>5} | {'raw_C2%':>7} {'adj_C2%':>7}")
print("-" * 140)
for model in fold_models:
    if model not in fold_res: continue
    r = fold_res[model]
    print(f"{model:<16} {r['macro_f1']:>8.4f} " +
          "  ".join([f"{r['pc_f1'][i]:>6.3f}" for i in range(5)]) + " | " +
          " ".join([f"{r['pc_prec'][i]:>5.3f}" for i in range(5)]) + " | " +
          " ".join([f"{r['pc_recall'][i]:>5.3f}" for i in range(5)]) + " | " +
          f"{r['raw_marginal'][2]:>7.3f} {r['adj_marginal'][2]:>7.3f}")

# ============================================================
# PART 2: FINAL train-all models (test_probs only, no OOF)
# ============================================================
print(f"\n{'='*100}")
print("PART 2: FINAL train-all 模型 (test_probs有效, OOF无效)")
print(f"{'='*100}")

final_models = ["vitb_f2l4", "vitb_f4l6", "vits_f2l4", "biomedclip", "uni", "qwen3vl"]
final_res = {}

for model in final_models:
    fpath = os.path.join(oof_dir, f"finetune_FINAL_{model}.npz")
    if not os.path.exists(fpath):
        print(f"  {model}: NOT FOUND"); continue
    d = np.load(fpath, allow_pickle=True)
    tp = d["test_probs"]
    preds = tp.argmax(axis=1)
    counts = np.bincount(preds, minlength=5)
    marginal = counts / len(preds)
    max_probs = tp.max(axis=1)
    final_res[model] = {
        "test_probs": tp,
        "counts": counts,
        "marginal": marginal,
        "avg_conf": max_probs.mean(),
    }
    print(f"\n  {model}:")
    print(f"    Test samples: {len(preds)}")
    print(f"    Avg confidence: {max_probs.mean():.4f} (min={max_probs.min():.4f}, max={max_probs.max():.4f})")
    print(f"    Raw counts:     " + "  ".join([f"C{i}={counts[i]}" for i in range(5)]))
    print(f"    Raw marginal:   " + "  ".join([f"C{i}={marginal[i]:.3f}" for i in range(5)]))
    print(f"    Target pi:      " + "  ".join([f"C{i}={pi[i]:.3f}" for i in range(5)]))

# FINAL summary table
print(f"\n{'='*100}")
print("FINAL 汇总表 (test marginal only)")
print(f"{'='*100}")
print(f"{'Model':<16} {'avg_conf':>9} {'C0':>7} {'C1':>7} {'C2':>7} {'C3':>7} {'C4':>7} | {'C0_cnt':>6} {'C1_cnt':>6} {'C2_cnt':>6} {'C3_cnt':>6} {'C4_cnt':>6}")
print("-" * 120)
for model in final_models:
    if model not in final_res: continue
    r = final_res[model]
    print(f"{model:<16} {r['avg_conf']:>9.4f} " +
          "  ".join([f"{r['marginal'][i]:>7.3f}" for i in range(5)]) + " | " +
          "  ".join([f"{r['counts'][i]:>6d}" for i in range(5)]))

# ============================================================
# PART 3: R3 baseline (single seed)
# ============================================================
print(f"\n{'='*100}")
print("PART 3: R3 基线 (单种子, 5-fold OOF)")
print(f"{'='*100}")

r3_files = {
    "vitb_f2l4_s0": "finetune_vitb_f2l4_s0_r3.npz",
    "vitb_f2l4_s1": "finetune_vitb_f2l4_s1_r3.npz",
    "vitb_f2l4_s2": "finetune_vitb_f2l4_s2_r3.npz",
    "vitb_f4l6_s0": "finetune_vitb_f4l6_s0_r3.npz",
    "vitb_f4l6_s1": "finetune_vitb_f4l6_s1_r3.npz",
    "vitb_f4l6_s2": "finetune_vitb_f4l6_s2_r3.npz",
    "vits_f2l4_s0": "finetune_vits_f2l4_s0_r3.npz",
    "vits_f2l4_s1": "finetune_vits_f2l4_s1_r3.npz",
    "vits_f2l4_s2": "finetune_vits_f2l4_s2_r3.npz",
    "biomedclip_s0": "finetune_biomedclip_s0_r3.npz",
    "biomedclip_s1": "finetune_biomedclip_s1_r3.npz",
    "biomedclip_s2": "finetune_biomedclip_s2_r3.npz",
    "uni_s0": "finetune_uni_s0_r3.npz",
    "uni_s1": "finetune_uni_s1_r3.npz",
    "uni_s2": "finetune_uni_s2_r3.npz",
    "qwen3vl_s0": "finetune_qwen3vl_s0_r3.npz",
    "qwen3vl_s1": "finetune_qwen3vl_s1_r3.npz",
    "qwen3vl_s2": "finetune_qwen3vl_s2_r3.npz",
    "musk_s0": "finetune_musk_s0_r3.npz",
    "musk_s1": "finetune_musk_s1_r3.npz",
    "musk_s2": "finetune_musk_s2_r3.npz",
}

r3_res = {}
for name, fname in r3_files.items():
    fpath = os.path.join(r3_dir, fname)
    if not os.path.exists(fpath):
        continue
    d = np.load(fpath, allow_pickle=True)
    r3_res[name] = full_metrics(name, d["oof_probs"], d["labels"], d["test_probs"], pi)

# R3 summary
print(f"\n{'Model':<20} {'macroF1':>8} {'C0_F1':>6} {'C1_F1':>6} {'C2_F1':>6} {'C3_F1':>6} {'C4_F1':>6} | {'C0_P':>5} {'C1_P':>5} {'C2_P':>5} {'C3_P':>5} {'C4_P':>5} | {'C0_R':>5} {'C1_R':>5} {'C2_R':>5} {'C3_R':>5} {'C4_R':>5} | {'raw_C2%':>7} {'adj_C2%':>7}")
print("-" * 150)
for name in sorted(r3_res.keys()):
    r = r3_res[name]
    print(f"{name:<20} {r['macro_f1']:>8.4f} " +
          "  ".join([f"{r['pc_f1'][i]:>6.3f}" for i in range(5)]) + " | " +
          " ".join([f"{r['pc_prec'][i]:>5.3f}" for i in range(5)]) + " | " +
          " ".join([f"{r['pc_recall'][i]:>5.3f}" for i in range(5)]) + " | " +
          f"{r['raw_marginal'][2]:>7.3f} {r['adj_marginal'][2]:>7.3f}")

# R3 per-architecture average
print(f"\n{'='*100}")
print("R3 架构平均 (3种子)")
print(f"{'='*100}")
archs = ["vitb_f2l4", "vitb_f4l6", "vits_f2l4", "biomedclip", "uni", "qwen3vl", "musk"]
for arch in archs:
    seeds = [f"{arch}_s{i}" for i in range(3)]
    vals = [r3_res[s] for s in seeds if s in r3_res]
    if not vals:
        continue
    avg_f1 = np.mean([v["macro_f1"] for v in vals])
    avg_pc_f1 = np.mean([v["pc_f1"] for v in vals], axis=0)
    avg_pc_prec = np.mean([v["pc_prec"] for v in vals], axis=0)
    avg_pc_recall = np.mean([v["pc_recall"] for v in vals], axis=0)
    avg_raw_c2 = np.mean([v["raw_marginal"][2] for v in vals])
    avg_adj_c2 = np.mean([v["adj_marginal"][2] for v in vals])
    n_seeds = len(vals)
    print(f"  {arch} ({n_seeds} seeds):")
    print(f"    avg macro-F1: {avg_f1:.4f}")
    print(f"    avg per-class F1:     " + "  ".join([f"C{i}={avg_pc_f1[i]:.3f}" for i in range(5)]))
    print(f"    avg per-class Prec:   " + "  ".join([f"C{i}={avg_pc_prec[i]:.3f}" for i in range(5)]))
    print(f"    avg per-class Recall: " + "  ".join([f"C{i}={avg_pc_recall[i]:.3f}" for i in range(5)]))
    print(f"    avg raw C2%: {avg_raw_c2:.3f}  avg adj C2%: {avg_adj_c2:.3f}")

# ============================================================
# PART 4: FOLD vs R3 对比
# ============================================================
print(f"\n{'='*100}")
print("PART 4: FOLD (新) vs R3 基线 对比")
print(f"{'='*100}")
print(f"{'Arch':<16} {'FOLD_F1':>8} {'R3_avg_F1':>9} {'Delta':>7} | {'FOLD_C2':>7} {'R3_C2':>6} {'dC2':>5} | {'FOLD_C2P':>8} {'R3_C2P':>7} {'FOLD_C2R':>8} {'R3_C2R':>7}")
print("-" * 120)
for arch in fold_models:
    if arch not in fold_res: continue
    fr = fold_res[arch]
    seeds = [f"{arch}_s{i}" for i in range(3)]
    r3vals = [r3_res[s] for s in seeds if s in r3_res]
    if r3vals:
        r3_avg_f1 = np.mean([v["macro_f1"] for v in r3vals])
        r3_avg_c2f1 = np.mean([v["pc_f1"][2] for v in r3vals])
        r3_avg_c2p = np.mean([v["pc_prec"][2] for v in r3vals])
        r3_avg_c2r = np.mean([v["pc_recall"][2] for v in r3vals])
    else:
        r3_avg_f1 = r3_avg_c2f1 = r3_avg_c2p = r3_avg_c2r = 0
    print(f"{arch:<16} {fr['macro_f1']:>8.4f} {r3_avg_f1:>9.4f} {fr['macro_f1']-r3_avg_f1:>+7.3f} | " +
          f"{fr['pc_f1'][2]:>7.3f} {r3_avg_c2f1:>6.3f} {fr['pc_f1'][2]-r3_avg_c2f1:>+5.3f} | " +
          f"{fr['pc_prec'][2]:>8.3f} {r3_avg_c2p:>7.3f} {fr['pc_recall'][2]:>8.3f} {r3_avg_c2r:>7.3f}")

print(f"\n{'='*100}")
print("PART 5: 可用模型总览")
print(f"{'='*100}")
print(f"  FOLD 5-fold CV (真OOF): {len(fold_res)} 个 — {list(fold_res.keys())}")
print(f"  FINAL train-all (test有效): {len(final_res)} 个 — {list(final_res.keys())}")
print(f"  R3 基线 (单种子): {len(r3_res)} 个 — {list(r3_res.keys())}")
print(f"  总可用 test_probs: FOLD {len(fold_res)} + FINAL {len(final_res)} = {len(fold_res)+len(final_res)} 个")
