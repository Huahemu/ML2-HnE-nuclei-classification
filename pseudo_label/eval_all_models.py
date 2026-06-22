import numpy as np
import os
from sklearn.metrics import f1_score, precision_score, recall_score

oof_dir = "artifacts/outputs/oof"
pi = np.array([0.40, 0.09, 0.15, 0.19, 0.18])  # target prior

def bbse_adjust(oof_probs, labels, test_probs, pi_target):
    n_classes = oof_probs.shape[1]
    preds_oof = oof_probs.argmax(axis=1)
    C = np.zeros((n_classes, n_classes))
    for i in range(len(labels)):
        C[preds_oof[i], labels[i]] += 1
    for j in range(n_classes):
        if C[:, j].sum() > 0:
            C[:, j] /= C[:, j].sum()
    q = np.bincount(labels, minlength=n_classes).astype(float)
    q /= q.sum()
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
    return adjusted

def evaluate_model(name, oof_probs, labels, test_probs, pi_target):
    n_classes = oof_probs.shape[1]
    preds_oof = oof_probs.argmax(axis=1)
    macro_f1 = f1_score(labels, preds_oof, average="macro")
    per_class_f1 = f1_score(labels, preds_oof, average=None)
    adj_test = bbse_adjust(oof_probs, labels, test_probs, pi_target)
    preds_adj = adj_test.argmax(axis=1)
    preds_raw = test_probs.argmax(axis=1)
    raw_marginal = np.bincount(preds_raw, minlength=n_classes) / len(preds_raw)
    adj_marginal = np.bincount(preds_adj, minlength=n_classes) / len(preds_adj)
    per_class_prec = precision_score(labels, preds_oof, average=None, zero_division=0)
    per_class_recall = recall_score(labels, preds_oof, average=None, zero_division=0)
    return {
        "name": name,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "per_class_prec": per_class_prec,
        "per_class_recall": per_class_recall,
        "raw_marginal": raw_marginal,
        "adj_marginal": adj_marginal,
        "test_probs": test_probs,
        "adj_test_probs": adj_test,
        "oof_probs": oof_probs,
        "labels": labels,
    }

# ===== FOLD models (5-fold CV) =====
print("=" * 90)
print("5-FOLD CV 模型结果 (5折交叉验证)")
print("=" * 90)

fold_models = ["vitb_f2l4", "vitb_f4l6", "vits_f2l4", "biomedclip", "uni"]
fold_results = {}

for model in fold_models:
    fpath = os.path.join(oof_dir, f"finetune_FOLD_{model}.npz")
    if not os.path.exists(fpath):
        print(f"  {model}: FILE NOT FOUND")
        continue
    d = np.load(fpath, allow_pickle=True)
    res = evaluate_model(model, d["oof_probs"], d["labels"], d["test_probs"], pi)
    fold_results[model] = res
    print(f"\n  {model}:")
    print(f"    OOF macro-F1: {res['macro_f1']:.4f}")
    print(f"    Per-class F1:    " + "  ".join([f"C{i}={res['per_class_f1'][i]:.3f}" for i in range(5)]))
    print(f"    Per-class Prec:  " + "  ".join([f"C{i}={res['per_class_prec'][i]:.3f}" for i in range(5)]))
    print(f"    Per-class Recall:" + "  ".join([f"C{i}={res['per_class_recall'][i]:.3f}" for i in range(5)]))
    print(f"    Raw marginal:    " + "  ".join([f"C{i}={res['raw_marginal'][i]:.3f}" for i in range(5)]))
    print(f"    BBSE@pi marginal:" + "  ".join([f"C{i}={res['adj_marginal'][i]:.3f}" for i in range(5)]))

# ===== FINAL models (train-all) =====
print("\n" + "=" * 90)
print("FINAL (train-all) 模型结果")
print("=" * 90)

final_models = ["vitb_f2l4", "vitb_f4l6", "vits_f2l4", "biomedclip", "uni", "qwen3vl"]
final_results = {}

for model in final_models:
    fpath = os.path.join(oof_dir, f"finetune_FINAL_{model}.npz")
    if not os.path.exists(fpath):
        print(f"  {model}: FILE NOT FOUND")
        continue
    d = np.load(fpath, allow_pickle=True)
    res = evaluate_model(model, d["oof_probs"], d["labels"], d["test_probs"], pi)
    final_results[model] = res
    print(f"\n  {model}:")
    print(f"    OOF macro-F1: {res['macro_f1']:.4f}")
    print(f"    Per-class F1:    " + "  ".join([f"C{i}={res['per_class_f1'][i]:.3f}" for i in range(5)]))
    print(f"    Per-class Prec:  " + "  ".join([f"C{i}={res['per_class_prec'][i]:.3f}" for i in range(5)]))
    print(f"    Per-class Recall:" + "  ".join([f"C{i}={res['per_class_recall'][i]:.3f}" for i in range(5)]))
    print(f"    Raw marginal:    " + "  ".join([f"C{i}={res['raw_marginal'][i]:.3f}" for i in range(5)]))
    print(f"    BBSE@pi marginal:" + "  ".join([f"C{i}={res['adj_marginal'][i]:.3f}" for i in range(5)]))

# ===== R3 baseline =====
print("\n" + "=" * 90)
print("R3 基线 (单种子, 对比)")
print("=" * 90)

r3_dir = "artifacts/outputs/oof_r3only"
r3_results = {}
r3_models = {
    "vitb_f2l4_s0": "finetune_vitb_f2l4_s0_r3.npz",
    "vitb_f2l4_s1": "finetune_vitb_f2l4_s1_r3.npz",
    "vitb_f4l6_s0": "finetune_vitb_f4l6_s0_r3.npz",
    "vitb_f4l6_s1": "finetune_vitb_f4l6_s1_r3.npz",
    "vits_f2l4_s0": "finetune_vits_f2l4_s0_r3.npz",
    "vits_f2l4_s1": "finetune_vits_f2l4_s1_r3.npz",
    "biomedclip_s0": "finetune_biomedclip_s0_r3.npz",
    "biomedclip_s1": "finetune_biomedclip_s1_r3.npz",
    "uni_s0": "finetune_uni_s0_r3.npz",
    "qwen3vl_s0": "finetune_qwen3vl_s0_r3.npz",
}

for name, fname in r3_models.items():
    fpath = os.path.join(r3_dir, fname)
    if not os.path.exists(fpath):
        print(f"  {name}: FILE NOT FOUND")
        continue
    d = np.load(fpath, allow_pickle=True)
    res = evaluate_model(name, d["oof_probs"], d["labels"], d["test_probs"], pi)
    r3_results[name] = res
    print(f"  {name}: macro-F1={res['macro_f1']:.4f}  C2_F1={res['per_class_f1'][2]:.3f}  raw_C2%={res['raw_marginal'][2]:.3f}  adj_C2%={res['adj_marginal'][2]:.3f}")

# ===== Summary table =====
print("\n" + "=" * 90)
print("汇总对比表")
print("=" * 90)
hdr = f"{'模型':<20} {'类型':<8} {'macro-F1':>9} {'C0':>6} {'C1':>6} {'C2':>6} {'C3':>6} {'C4':>6} {'raw_C2%':>8} {'adj_C2%':>8}"
print(hdr)
print("-" * len(hdr))

for model in fold_models:
    if model in fold_results:
        r = fold_results[model]
        print(f"{model:<20} {'FOLD':<8} {r['macro_f1']:>9.4f} {r['per_class_f1'][0]:>6.3f} {r['per_class_f1'][1]:>6.3f} {r['per_class_f1'][2]:>6.3f} {r['per_class_f1'][3]:>6.3f} {r['per_class_f1'][4]:>6.3f} {r['raw_marginal'][2]:>8.3f} {r['adj_marginal'][2]:>8.3f}")

for model in final_models:
    if model in final_results:
        r = final_results[model]
        print(f"{model:<20} {'FINAL':<8} {r['macro_f1']:>9.4f} {r['per_class_f1'][0]:>6.3f} {r['per_class_f1'][1]:>6.3f} {r['per_class_f1'][2]:>6.3f} {r['per_class_f1'][3]:>6.3f} {r['per_class_f1'][4]:>6.3f} {r['raw_marginal'][2]:>8.3f} {r['adj_marginal'][2]:>8.3f}")

# ===== Ensemble: all FOLD test_probs =====
print("\n" + "=" * 90)
print("集成方案分析")
print("=" * 90)

# 1) FOLD-only ensemble (5 models)
fold_test_avg = np.zeros_like(list(fold_results.values())[0]["test_probs"])
for model, res in fold_results.items():
    fold_test_avg += res["test_probs"]
fold_test_avg /= len(fold_results)

# 2) ALL ensemble (FOLD 5 + FINAL 6 = 11 models)
all_test_avg = fold_test_avg.copy() * len(fold_results)
for model, res in final_results.items():
    all_test_avg += res["test_probs"]
all_test_avg /= (len(fold_results) + len(final_results))

# 3) FOLD+FINAL overlapping models (avg fold+final per arch, then ensemble)
# For each arch that has both FOLD and FINAL, average them first
arch_avg_test = {}
for model in fold_models:
    if model in fold_results and model in final_results:
        arch_avg_test[model] = (fold_results[model]["test_probs"] + final_results[model]["test_probs"]) / 2
    elif model in fold_results:
        arch_avg_test[model] = fold_results[model]["test_probs"]
# Add qwen3vl FINAL only
if "qwen3vl" in final_results:
    arch_avg_test["qwen3vl"] = final_results["qwen3vl"]["test_probs"]

# Smart ensemble: average per-architecture
smart_avg = np.zeros_like(list(arch_avg_test.values())[0])
for model, tp in arch_avg_test.items():
    smart_avg += tp
smart_avg /= len(arch_avg_test)

# Evaluate each ensemble
def eval_ensemble(name, test_probs_avg, pi_target):
    preds_raw = test_probs_avg.argmax(axis=1)
    raw_marginal = np.bincount(preds_raw, minlength=5) / len(preds_raw)
    # Use FOLD ensemble OOF for BBSE
    fold_oof_avg = np.zeros_like(list(fold_results.values())[0]["oof_probs"])
    for model, res in fold_results.items():
        fold_oof_avg += res["oof_probs"]
    fold_oof_avg /= len(fold_results)
    labels = list(fold_results.values())[0]["labels"]
    adj = bbse_adjust(fold_oof_avg, labels, test_probs_avg, pi_target)
    preds_adj = adj.argmax(axis=1)
    adj_marginal = np.bincount(preds_adj, minlength=5) / len(preds_adj)
    print(f"  {name}:")
    print(f"    Raw marginal:    " + "  ".join([f"C{i}={raw_marginal[i]:.4f}" for i in range(5)]))
    print(f"    BBSE@pi marginal:" + "  ".join([f"C{i}={adj_marginal[i]:.4f}" for i in range(5)]))
    print(f"    Target pi:       " + "  ".join([f"C{i}={pi_target[i]:.4f}" for i in range(5)]))
    raw_counts = np.bincount(preds_raw, minlength=5)
    adj_counts = np.bincount(preds_adj, minlength=5)
    print(f"    Raw counts:      " + "  ".join([f"C{i}={raw_counts[i]}" for i in range(5)]))
    print(f"    Adj counts:      " + "  ".join([f"C{i}={adj_counts[i]}" for i in range(5)]))
    return test_probs_avg, adj

print()
print("方案1: FOLD-only (5模型simple avg)")
e1_raw, e1_adj = eval_ensemble("FOLD_5avg", fold_test_avg, pi)

print()
print("方案2: FOLD+FINAL (11模型simple avg)")
e2_raw, e2_adj = eval_ensemble("FOLD_FINAL_11avg", all_test_avg, pi)

print()
print("方案3: 按架构平均再集成 (6架构 avg)")
e3_raw, e3_adj = eval_ensemble("Arch_6avg", smart_avg, pi)

# Also compute FOLD ensemble OOF macro-F1
fold_oof_avg = np.zeros_like(list(fold_results.values())[0]["oof_probs"])
for model, res in fold_results.items():
    fold_oof_avg += res["oof_probs"]
fold_oof_avg /= len(fold_results)
labels = list(fold_results.values())[0]["labels"]
preds_oof_ens = fold_oof_avg.argmax(axis=1)
ens_macro_f1 = f1_score(labels, preds_oof_ens, average="macro")
ens_per_class_f1 = f1_score(labels, preds_oof_ens, average=None)
print(f"\nFOLD 5-model ensemble OOF macro-F1: {ens_macro_f1:.4f}")
print(f"  Per-class F1: " + "  ".join([f"C{i}={ens_per_class_f1[i]:.3f}" for i in range(5)]))

# Save the best ensemble
# Use Arch_6avg + BBSE@pi as final
test_filenames = np.load(os.path.join(oof_dir, "finetune_FOLD_vitb_f2l4.npz"), allow_pickle=True)["test_filenames"]
print(f"\ntest_filenames count: {len(test_filenames)}")

# Save all 3 ensemble test_probs
np.savez("submissions/ensemble_all_probs.npz",
         fold_5avg_raw=e1_raw, fold_5avg_adj=e1_adj,
         all_11avg_raw=e2_raw, all_11avg_adj=e2_adj,
         arch_6avg_raw=e3_raw, arch_6avg_adj=e3_adj,
         test_filenames=test_filenames, pi=pi)
print("Saved ensemble_all_probs.npz")
