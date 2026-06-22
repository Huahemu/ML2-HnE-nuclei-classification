import numpy as np
import os
from sklearn.metrics import f1_score, precision_score, recall_score

oof_dir = "artifacts/outputs/oof"

# Load both UNI models
fold_d = np.load(os.path.join(oof_dir, "finetune_FOLD_uni.npz"), allow_pickle=True)
final_d = np.load(os.path.join(oof_dir, "finetune_FINAL_uni.npz"), allow_pickle=True)

fold_tp = fold_d["test_probs"]
fold_oof = fold_d["oof_probs"]
fold_labels = fold_d["labels"]
fold_tf = fold_d["test_filenames"]

final_tp = final_d["test_probs"]
final_oof = final_d["oof_probs"]
final_labels = final_d["labels"]
final_tf = final_d["test_filenames"]

CLASS_NAMES = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
pi = np.array([0.40, 0.09, 0.15, 0.19, 0.18])

print("=" * 90)
print("UNI 五折(FOLD) vs 单次全量(FINAL) 完整对比")
print("=" * 90)

# ===== 1. 基本信息 =====
print("\n【1. 基本信息】")
print(f"  FOLD test_probs: shape={fold_tp.shape}, dtype={fold_tp.dtype}")
print(f"  FINAL test_probs: shape={final_tp.shape}, dtype={final_tp.dtype}")
print(f"  FOLD filenames: {len(fold_tf)}, FINAL filenames: {len(final_tf)}")

# Check filenames match
if len(fold_tf) == len(final_tf):
    match = np.array(fold_tf) == np.array(final_tf)
    print(f"  filenames完全匹配: {match.all()} (不匹配数: {(~match).sum()})")
else:
    print(f"  ⚠️ filenames数量不同!")

# ===== 2. FOLD OOF 指标 (可信) =====
print("\n【2. FOLD 5-fold OOF 指标 (真交叉验证，可信)】")
preds_oof = fold_oof.argmax(axis=1)
macro_f1 = f1_score(fold_labels, preds_oof, average="macro")
pc_f1 = f1_score(fold_labels, preds_oof, average=None)
pc_prec = precision_score(fold_labels, preds_oof, average=None, zero_division=0)
pc_recall = recall_score(fold_labels, preds_oof, average=None, zero_division=0)
print(f"  macro-F1: {macro_f1:.4f}")
print(f"  {'':>12} {'C0':>7} {'C1':>7} {'C2':>7} {'C3':>7} {'C4':>7}")
print(f"  {'F1':>12} " + "  ".join([f"{pc_f1[i]:>7.3f}" for i in range(5)]))
print(f"  {'Precision':>12} " + "  ".join([f"{pc_prec[i]:>7.3f}" for i in range(5)]))
print(f"  {'Recall':>12} " + "  ".join([f"{pc_recall[i]:>7.3f}" for i in range(5)]))

# ===== 3. FINAL OOF 指标 (无效，展示) =====
print("\n【3. FINAL train-all OOF 指标 (⚠️ 无交叉验证，不可信)】")
final_preds_oof = final_oof.argmax(axis=1)
final_oof_unique = np.unique(final_preds_oof)
print(f"  OOF预测唯一值: {final_oof_unique} (全预测C0=过拟合训练集)")
print(f"  OOF probs范围: min={final_oof.min():.6f}, max={final_oof.max():.6f}")
print(f"  → OOF无效，不看这些指标")

# ===== 4. Test probs 对比 =====
print("\n【4. Test Probs 详细对比】")

# 4a. 预测一致率
fold_preds = fold_tp.argmax(axis=1)
final_preds = final_tp.argmax(axis=1)
agree = (fold_preds == final_preds).sum()
total = len(fold_preds)
print(f"\n  4a. 预测一致率: {agree}/{total} = {agree/total:.4f} ({total-agree}个不一致)")

# 4b. 不一致样本的类别分布
disagree_idx = np.where(fold_preds != final_preds)[0]
if len(disagree_idx) > 0:
    print(f"\n  4b. 不一致样本分析 ({len(disagree_idx)}个):")
    from collections import Counter
    transitions = Counter()
    for idx in disagree_idx:
        transitions[(CLASS_NAMES[fold_preds[idx]], CLASS_NAMES[final_preds[idx]])] += 1
    for (f, t), cnt in transitions.most_common(20):
        print(f"    FOLD={f} → FINAL={t}: {cnt}个")

# 4c. 各类别预测数量
print(f"\n  4c. 各类别预测数量:")
fold_counts = np.bincount(fold_preds, minlength=5)
final_counts = np.bincount(final_preds, minlength=5)
print(f"  {'':>8} {'C0':>7} {'C1':>7} {'C2':>7} {'C3':>7} {'C4':>7}")
print(f"  {'FOLD':>8} " + "  ".join([f"{fold_counts[i]:>7d}" for i in range(5)]))
print(f"  {'FINAL':>8} " + "  ".join([f"{final_counts[i]:>7d}" for i in range(5)]))
print(f"  {'Δ':>8} " + "  ".join([f"{final_counts[i]-fold_counts[i]:>+7d}" for i in range(5)]))
print(f"  {'Target':>8} " + "  ".join([f"{int(pi[i]*total):>7d}" for i in range(5)]))

# 4d. marginal
fold_marginal = fold_counts / total
final_marginal = final_counts / total
print(f"\n  4d. 各类别比例 (marginal):")
print(f"  {'':>8} {'C0':>7} {'C1':>7} {'C2':>7} {'C3':>7} {'C4':>7}")
print(f"  {'FOLD':>8} " + "  ".join([f"{fold_marginal[i]:>7.3f}" for i in range(5)]))
print(f"  {'FINAL':>8} " + "  ".join([f"{final_marginal[i]:>7.3f}" for i in range(5)]))
print(f"  {'Δ':>8} " + "  ".join([f"{final_marginal[i]-fold_marginal[i]:>+7.3f}" for i in range(5)]))
print(f"  {'Target':>8} " + "  ".join([f"{pi[i]:>7.3f}" for i in range(5)]))

# 4e. 置信度分布
fold_maxp = fold_tp.max(axis=1)
final_maxp = final_tp.max(axis=1)
print(f"\n  4e. 置信度对比:")
print(f"  {'':>12} {'mean':>7} {'std':>7} {'min':>7} {'25%':>7} {'50%':>7} {'75%':>7} {'max':>7}")
for name, mp in [("FOLD", fold_maxp), ("FINAL", final_maxp)]:
    print(f"  {name:>12} {mp.mean():>7.4f} {mp.std():>7.4f} {mp.min():>7.4f} {np.percentile(mp,25):>7.4f} {np.median(mp):>7.4f} {np.percentile(mp,75):>7.4f} {mp.max():>7.4f}")

# 4f. 逐类 probs 统计
print(f"\n  4f. 逐类平均概率 (soft prediction):")
print(f"  {'':>8} {'C0':>7} {'C1':>7} {'C2':>7} {'C3':>7} {'C4':>7}")
fold_class_avg = fold_tp.mean(axis=0)
final_class_avg = final_tp.mean(axis=0)
print(f"  {'FOLD':>8} " + "  ".join([f"{fold_class_avg[i]:>7.4f}" for i in range(5)]))
print(f"  {'FINAL':>8} " + "  ".join([f"{final_class_avg[i]:>7.4f}" for i in range(5)]))
print(f"  {'Δ':>8} " + "  ".join([f"{final_class_avg[i]-fold_class_avg[i]:>+7.4f}" for i in range(5)]))

# ===== 5. 概率相关度 =====
print("\n【5. 概率相关度分析】")
# Per-class correlation
for c in range(5):
    corr = np.corrcoef(fold_tp[:, c], final_tp[:, c])[0, 1]
    print(f"  C{c} 概率 Pearson相关: {corr:.6f}")

# Overall correlation (flatten)
corr_flat = np.corrcoef(fold_tp.flatten(), final_tp.flatten())[0, 1]
print(f"  全概率向量 Pearson相关: {corr_flat:.6f}")

# Cosine similarity
from numpy.linalg import norm
cos_sim = np.dot(fold_tp.flatten(), final_tp.flatten()) / (norm(fold_tp.flatten()) * norm(final_tp.flatten()))
print(f"  全概率向量 Cosine相似: {cos_sim:.6f}")

# KL divergence (approximate)
eps = 1e-8
fold_mean = fold_tp.mean(axis=0) + eps
final_mean = final_tp.mean(axis=0) + eps
kl_div = np.sum(fold_mean * np.log(fold_mean / final_mean))
print(f"  平均概率 KL散度: {kl_div:.6f}")

# ===== 6. 不一致样本详细分析 =====
if len(disagree_idx) > 0:
    print(f"\n【6. 不一致样本详细分析】")
    # 按FOLD预测类别分组
    for c in range(5):
        mask = fold_preds[disagree_idx] == c
        idx_c = disagree_idx[mask]
        if len(idx_c) == 0: continue
        final_c = final_preds[idx_c]
        final_dist = np.bincount(final_c, minlength=5)
        print(f"\n  FOLD预测C{c}但FINAL不同 ({len(idx_c)}个):")
        for tc in range(5):
            if tc == c: continue
            if final_dist[tc] > 0:
                print(f"    → FINAL预测C{tc}: {final_dist[tc]}个")
    
    # 不一致样本的置信度
    print(f"\n  不一致样本的置信度:")
    fold_disagree_conf = fold_maxp[disagree_idx]
    final_disagree_conf = final_maxp[disagree_idx]
    print(f"    FOLD平均置信: {fold_disagree_conf.mean():.4f}")
    print(f"    FINAL平均置信: {final_disagree_conf.mean():.4f}")
    # 哪个更自信
    fold_more_conf = (fold_maxp[disagree_idx] > final_maxp[disagree_idx]).sum()
    final_more_conf = (final_maxp[disagree_idx] < final_maxp[disagree_idx]).sum()
    equal_conf = (fold_maxp[disagree_idx] == final_maxp[disagree_idx]).sum()
    print(f"    FOLD更自信: {fold_more_conf}, FINAL更自信: {final_more_conf}, 相同: {equal_conf}")

# ===== 7. 逐样本概率差异分布 =====
print(f"\n【7. 逐样本最大概率差异】")
prob_diff = np.abs(fold_tp - final_tp).max(axis=1)
print(f"  平均最大概率差异: {prob_diff.mean():.4f}")
print(f"  中位数: {np.median(prob_diff):.4f}")
print(f"  90分位: {np.percentile(prob_diff, 90):.4f}")
print(f"  95分位: {np.percentile(prob_diff, 95):.4f}")
print(f"  99分位: {np.percentile(prob_diff, 99):.4f}")
print(f"  最大: {prob_diff.max():.4f}")
# 大差异样本
big_diff = (prob_diff > 0.3).sum()
print(f"  差异>0.3的样本: {big_diff}")
big_diff2 = (prob_diff > 0.5).sum()
print(f"  差异>0.5的样本: {big_diff2}")

# ===== 8. Top-5 最不一致样本 =====
print(f"\n【8. Top-10 最不一致样本】")
top_idx = np.argsort(prob_diff)[::-1][:10]
print(f"  {'idx':>6} {'filename':>20} {'FOLD_pred':>10} {'FINAL_pred':>10} {'FOLD_conf':>10} {'FINAL_conf':>10} {'max_diff':>10}")
for idx in top_idx:
    fn = str(fold_tf[idx])[:20]
    fp = CLASS_NAMES[fold_preds[idx]]
    fip = CLASS_NAMES[final_preds[idx]]
    fc = fold_maxp[idx]
    fic = final_maxp[idx]
    md = prob_diff[idx]
    print(f"  {idx:>6} {fn:>20} {fp:>10} {fip:>10} {fc:>10.4f} {fic:>10.4f} {md:>10.4f}")

# ===== 9. 两者平均后的集成效果 =====
print(f"\n【9. FOLD+FINAL 平均 (2模型集成)】")
avg_tp = (fold_tp + final_tp) / 2
avg_preds = avg_tp.argmax(axis=1)
avg_counts = np.bincount(avg_preds, minlength=5)
avg_marginal = avg_counts / total
print(f"  {'':>8} {'C0':>7} {'C1':>7} {'C2':>7} {'C3':>7} {'C4':>7}")
print(f"  {'FOLD':>8} " + "  ".join([f"{fold_counts[i]:>7d}" for i in range(5)]))
print(f"  {'FINAL':>8} " + "  ".join([f"{final_counts[i]:>7d}" for i in range(5)]))
print(f"  {'AVG':>8} " + "  ".join([f"{avg_counts[i]:>7d}" for i in range(5)]))
print(f"  {'Target':>8} " + "  ".join([f"{int(pi[i]*total):>7d}" for i in range(5)]))
print(f"\n  Marginal:")
print(f"  {'FOLD':>8} " + "  ".join([f"{fold_marginal[i]:>7.3f}" for i in range(5)]))
print(f"  {'FINAL':>8} " + "  ".join([f"{final_marginal[i]:>7.3f}" for i in range(5)]))
print(f"  {'AVG':>8} " + "  ".join([f"{avg_marginal[i]:>7.3f}" for i in range(5)]))
print(f"  {'Target':>8} " + "  ".join([f"{pi[i]:>7.3f}" for i in range(5)]))

# ===== 10. R3 UNI baseline comparison =====
print(f"\n【10. 与R3基线 UNI_s0 对比】")
r3_path = os.path.join("artifacts/outputs/oof_r3only", "finetune_uni_s0_r3.npz")
if os.path.exists(r3_path):
    r3_d = np.load(r3_path, allow_pickle=True)
    r3_tp = r3_d["test_probs"]
    r3_oof = r3_d["oof_probs"]
    r3_labels = r3_d["labels"]
    r3_preds = r3_tp.argmax(axis=1)
    r3_counts = np.bincount(r3_preds, minlength=5)
    r3_marginal = r3_counts / total
    
    r3_macro_f1 = f1_score(r3_labels, r3_oof.argmax(axis=1), average="macro")
    
    print(f"  R3 UNI_s0 OOF macro-F1: {r3_macro_f1:.4f}")
    print(f"  FOLD UNI OOF macro-F1:  {macro_f1:.4f} (Δ={macro_f1-r3_macro_f1:+.4f})")
    
    print(f"\n  test marginal:")
    print(f"  {'R3':>8} " + "  ".join([f"{r3_marginal[i]:>7.3f}" for i in range(5)]))
    print(f"  {'FOLD':>8} " + "  ".join([f"{fold_marginal[i]:>7.3f}" for i in range(5)]))
    print(f"  {'FINAL':>8} " + "  ".join([f"{final_marginal[i]:>7.3f}" for i in range(5)]))
    
    # R3 vs FOLD agreement
    r3_fold_agree = (r3_preds == fold_preds).sum()
    r3_final_agree = (r3_preds == final_preds).sum()
    print(f"\n  R3 vs FOLD一致率: {r3_fold_agree/total:.4f}")
    print(f"  R3 vs FINAL一致率: {r3_final_agree/total:.4f}")
    print(f"  FOLD vs FINAL一致率: {agree/total:.4f}")
else:
    print(f"  R3 UNI_s0 文件不存在")

print(f"\n{'='*90}")
print("总结")
print(f"{'='*90}")
print(f"  FOLD(5折) vs FINAL(train-all) 预测一致率: {agree/total:.4f}")
print(f"  不一致样本数: {total-agree}")
print(f"  FOLD OOF macro-F1: {macro_f1:.4f}")
print(f"  FINAL OOF: 无效(全预测C0)")
print(f"  概率相关度: {corr_flat:.6f}")
print(f"  C2 marginal: FOLD={fold_marginal[2]:.3f}, FINAL={final_marginal[2]:.3f}, Target={pi[2]:.3f}")
