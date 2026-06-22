"""
从R0/R1 OOF数据中系统性收集"确定反例"（系统性错误样本）
"""
import numpy as np
import os
import csv

# === 配置 ===
R0_DIR = r"F:\ML_2_final\fake_label\oof_local\round0_base"
R1_DIR = r"F:\ML_2_final\fake_label\oof_local\round1"
OUT_DIR = r"F:\ML_2_final\fake_label\counterexamples"
os.makedirs(OUT_DIR, exist_ok=True)

# === 1. 加载所有OOF文件 ===
print("加载R0 OOF文件...")
r0_files = sorted([f for f in os.listdir(R0_DIR) if f.startswith("finetune_") and f.endswith(".npz")])
print(f"  R0: {len(r0_files)} 个模型文件")

r0_preds = []  # list of (250,) int arrays
r0_confs = []  # list of (250,) float arrays
r0_names = []

for fname in r0_files:
    data = np.load(os.path.join(R0_DIR, fname), allow_pickle=True)
    probs = data["oof_probs"]  # (250, 5)
    pred_labels = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    r0_preds.append(pred_labels)
    r0_confs.append(confidences)
    model_name = fname.replace("finetune_", "").replace(".npz", "")
    r0_names.append(model_name)
    print(f"  {model_name}: probs shape={probs.shape}")

print("\n加载R1 OOF文件...")
r1_files = sorted([f for f in os.listdir(R1_DIR) if f.startswith("finetune_") and f.endswith(".npz")])
print(f"  R1: {len(r1_files)} 个模型文件")

r1_preds = []
r1_confs = []
r1_names = []

for fname in r1_files:
    data = np.load(os.path.join(R1_DIR, fname), allow_pickle=True)
    probs = data["oof_probs"]
    pred_labels = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    r1_preds.append(pred_labels)
    r1_confs.append(confidences)
    model_name = fname.replace("finetune_", "").replace("_r1.npz", "").replace(".npz", "")
    r1_names.append(model_name)
    print(f"  {model_name}: probs shape={probs.shape}")

# 合并所有预测
all_preds = r0_preds + r1_preds  # 29个模型
all_confs = r0_confs + r1_confs
all_names = r0_names + r1_names
n_models = len(all_preds)
print(f"\n总共 {n_models} 个模型 (R0={len(r0_preds)}, R1={len(r1_preds)})")

# === 2. 获取真实标签和文件名 ===
# 用第一个文件获取labels和filenames
ref_data = np.load(os.path.join(R0_DIR, r0_files[0]), allow_pickle=True)
true_labels = ref_data["labels"].astype(int)  # (250,)
filenames = ref_data["filenames"]  # (250,)
n_samples = len(true_labels)
print(f"样本数: {n_samples}")
print(f"类别分布: {dict(zip(*np.unique(true_labels, return_counts=True)))}")

# === 3. 对250个样本逐一分析 ===
print("\n分析每个样本...")

results = []  # 每个样本的分析结果

for i in range(n_samples):
    true_label = true_labels[i]
    fname = filenames[i]

    # 收集所有模型的预测
    preds_i = np.array([all_preds[m][i] for m in range(n_models)])
    confs_i = np.array([all_confs[m][i] for m in range(n_models)])

    # R0和R1分别
    r0_preds_i = np.array([r0_preds[m][i] for m in range(len(r0_preds))])
    r1_preds_i = np.array([r1_preds[m][i] for m in range(len(r1_preds))])
    r0_confs_i = np.array([r0_confs[m][i] for m in range(len(r0_confs))])
    r1_confs_i = np.array([r1_confs[m][i] for m in range(len(r1_confs))])

    # Majority vote (all 29 models)
    vote_counts = np.bincount(preds_i, minlength=5)
    majority_vote = np.argmax(vote_counts)
    agree_count = vote_counts[majority_vote]

    # R0 majority
    r0_vote_counts = np.bincount(r0_preds_i, minlength=5)
    r0_majority = np.argmax(r0_vote_counts)
    r0_agree = r0_vote_counts[r0_majority]

    # R1 majority
    r1_vote_counts = np.bincount(r1_preds_i, minlength=5)
    r1_majority = np.argmax(r1_vote_counts)
    r1_agree = r1_vote_counts[r1_majority]

    # Mean confidence of majority vote predictions
    majority_mask = preds_i == majority_vote
    mean_conf_of_majority = np.mean(confs_i[majority_mask]) if np.any(majority_mask) else 0.0

    # True class confidence (mean of all models' prob for true class)
    # 需要重新加载probs来获取true class prob — 简化处理用已有数据
    # 这里用所有模型对该样本预测true_label时的平均置信度近似
    true_class_confidence = np.mean(confs_i[preds_i == true_label]) if np.any(preds_i == true_label) else 0.0

    # R0/R1 pred labels (comma-sep)
    r0_pred_str = ",".join([str(p) for p in r0_preds_i])
    r1_pred_str = ",".join([str(p) for p in r1_preds_i])

    # Is systematic error
    is_sys_error = (majority_vote != true_label) and (agree_count >= 5)

    results.append({
        "sample_idx": i,
        "filename": fname,
        "true_label": true_label,
        "majority_vote": majority_vote,
        "agree_count": agree_count,
        "is_systematic_error": is_sys_error,
        "r0_agree": r0_agree,
        "r1_agree": r1_agree,
        "mean_confidence_of_majority": round(mean_conf_of_majority, 4),
        "true_class_confidence": round(true_class_confidence, 4),
        "r0_pred_labels": r0_pred_str,
        "r1_pred_labels": r1_pred_str,
    })

# === 4. 保存 all_samples_analysis.csv ===
print("\n保存 all_samples_analysis.csv ...")
all_cols = ["sample_idx", "filename", "true_label", "majority_vote", "agree_count",
            "is_systematic_error", "r0_agree", "r1_agree", "mean_confidence_of_majority",
            "true_class_confidence", "r0_pred_labels", "r1_pred_labels"]
with open(os.path.join(OUT_DIR, "all_samples_analysis.csv"), "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=all_cols)
    writer.writeheader()
    writer.writerows(results)
print(f"  已保存 {len(results)} 行")

# === 5. 筛选 systematic errors 并增强分析 ===
print("\n筛选 systematic errors ...")

# 需要重新加载probs以计算true class prob和wrong mean conf
# 先加载所有probs
print("  加载所有模型的OOF probs用于详细置信度分析...")
all_probs = []
for fname in r0_files:
    data = np.load(os.path.join(R0_DIR, fname), allow_pickle=True)
    all_probs.append(data["oof_probs"])  # (250, 5)
for fname in r1_files:
    data = np.load(os.path.join(R1_DIR, fname), allow_pickle=True)
    all_probs.append(data["oof_probs"])  # (250, 5)

sys_errors = []
for r in results:
    if not r["is_systematic_error"]:
        continue
    i = r["sample_idx"]
    true_label = r["true_label"]
    wrong_pred = r["majority_vote"]

    # 计算mean wrong confidence (投wrong_pred的模型的平均置信度)
    wrong_mask = np.array([all_preds[m][i] for m in range(n_models)]) == wrong_pred
    wrong_confs = np.array([all_confs[m][i] for m in range(n_models)])[wrong_mask]
    mean_wrong_conf = np.mean(wrong_confs)

    # true class prob from all models
    true_probs = np.array([all_probs[m][i, true_label] for m in range(n_models)])
    avg_true_class_prob = np.mean(true_probs)

    # R0/R1分别统计
    r0_wrong = np.sum(np.array([r0_preds[m][i] for m in range(len(r0_preds))]) == wrong_pred)
    r1_wrong = np.sum(np.array([r1_preds[m][i] for m in range(len(r1_preds))]) == wrong_pred)

    # R0和R1的majority是否都判错
    r0_data = np.array([r0_preds[m][i] for m in range(len(r0_preds))])
    r1_data = np.array([r1_preds[m][i] for m in range(len(r1_preds))])
    r0_maj = np.argmax(np.bincount(r0_data, minlength=5))
    r1_maj = np.argmax(np.bincount(r1_data, minlength=5))
    persistent = (r0_maj != true_label) and (r1_maj != true_label)

    confusion_type = f"C{true_label}->C{wrong_pred}"

    sys_errors.append({
        "sample_idx": i,
        "filename": r["filename"],
        "true_label": true_label,
        "wrong_pred": wrong_pred,
        "agree_count": r["agree_count"],
        "mean_wrong_conf": round(mean_wrong_conf, 4),
        "avg_true_class_prob": round(avg_true_class_prob, 4),
        "r0_agree_wrong": r0_wrong,
        "r1_agree_wrong": r1_wrong,
        "r0_agree": r["r0_agree"],
        "r1_agree": r["r1_agree"],
        "confusion_type": confusion_type,
        "persistent_error": persistent,
        "high_conf_error": mean_wrong_conf > 0.7,
    })

# 保存 systematic_errors.csv
print(f"  找到 {len(sys_errors)} 个 systematic errors")
sys_cols = ["sample_idx", "filename", "true_label", "wrong_pred", "agree_count",
            "mean_wrong_conf", "avg_true_class_prob", "r0_agree_wrong", "r1_agree_wrong",
            "r0_agree", "r1_agree", "confusion_type", "persistent_error", "high_conf_error"]
with open(os.path.join(OUT_DIR, "systematic_errors.csv"), "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=sys_cols)
    writer.writeheader()
    writer.writerows(sys_errors)

# === 6. 混淆汇总 ===
print("\n生成混淆汇总...")
from collections import defaultdict

confusion_groups = defaultdict(list)
for e in sys_errors:
    confusion_groups[e["confusion_type"]].append(e)

conf_summary_lines = []
conf_summary_lines.append("=" * 70)
conf_summary_lines.append("混淆类型汇总 (Systematic Errors, agree>=5)")
conf_summary_lines.append("=" * 70)

for conf_type in sorted(confusion_groups.keys()):
    group = confusion_groups[conf_type]
    idx_list = [str(e["sample_idx"]) for e in group]
    persistent_count = sum(1 for e in group if e["persistent_error"])
    high_conf_count = sum(1 for e in group if e["high_conf_error"])
    conf_summary_lines.append(f"\n{conf_type}: {len(group)} 个样本")
    conf_summary_lines.append(f"  Persistent errors (R0和R1都判错): {persistent_count}")
    conf_summary_lines.append(f"  High-confidence errors (mean_wrong_conf>0.7): {high_conf_count}")
    conf_summary_lines.append(f"  样本idx: {', '.join(idx_list)}")
    for e in group:
        marker = " ***PERSISTENT***" if e["persistent_error"] else ""
        hc = " [HIGH-CONF]" if e["high_conf_error"] else ""
        conf_summary_lines.append(
            f"    idx={e['sample_idx']}: "
            f"agree={e['agree_count']}/{n_models}, "
            f"mean_wrong_conf={e['mean_wrong_conf']:.4f}, "
            f"avg_true_prob={e['avg_true_class_prob']:.4f}, "
            f"R0_wrong={e['r0_agree_wrong']}/{len(r0_preds)}, "
            f"R1_wrong={e['r1_agree_wrong']}/{len(r1_preds)}"
            f"{marker}{hc}"
        )

with open(os.path.join(OUT_DIR, "confusion_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(conf_summary_lines))

# === 7. 阈值分析 ===
print("\n生成阈值分析...")
threshold_lines = []
threshold_lines.append("=" * 70)
threshold_lines.append("不同阈值下 Systematic Errors 数量")
threshold_lines.append("=" * 70)

thresholds = [5, 10, 15, 20, 25, 29]
for thresh in thresholds:
    count = sum(1 for e in sys_errors if e["agree_count"] >= thresh)
    persistent_count = sum(1 for e in sys_errors if e["agree_count"] >= thresh and e["persistent_error"])
    high_conf_count = sum(1 for e in sys_errors if e["agree_count"] >= thresh and e["high_conf_error"])
    threshold_lines.append(f"\nagree >= {thresh}: {count} 个 systematic errors")
    threshold_lines.append(f"  其中 persistent: {persistent_count}")
    threshold_lines.append(f"  其中 high-confidence: {high_conf_count}")

    # 列出具体样本
    filtered = [e for e in sys_errors if e["agree_count"] >= thresh]
    if filtered:
        for e in sorted(filtered, key=lambda x: -x["agree_count"]):
            threshold_lines.append(
                f"    idx={e['sample_idx']}: {e['confusion_type']}, "
                f"agree={e['agree_count']}, mean_wrong_conf={e['mean_wrong_conf']:.4f}"
                f"{' [PERSISTENT]' if e['persistent_error'] else ''}"
                f"{' [HIGH-CONF]' if e['high_conf_error'] else ''}"
            )

# 额外: 全票错误（最确定反例）
unanimous_errors = [e for e in sys_errors if e["agree_count"] == n_models]
threshold_lines.append(f"\n{'='*70}")
threshold_lines.append(f"全票错误 ({n_models}/{n_models} 模型一致判错) — 最确定反例")
threshold_lines.append(f"{'='*70}")
for e in unanimous_errors:
    threshold_lines.append(
        f"  idx={e['sample_idx']}: {e['confusion_type']}, "
        f"mean_wrong_conf={e['mean_wrong_conf']:.4f}, "
        f"avg_true_prob={e['avg_true_class_prob']:.4f}, "
        f"filename={e['filename']}"
    )

# R0全票 + R1全票的persistent errors
r0_unanimous_wrong = []
r1_unanimous_wrong = []
for e in sys_errors:
    i = e["sample_idx"]
    true_label = e["true_label"]
    wrong_pred = e["wrong_pred"]
    r0_all_wrong = all(r0_preds[m][i] == wrong_pred for m in range(len(r0_preds)))
    r1_all_wrong = all(r1_preds[m][i] == wrong_pred for m in range(len(r1_preds)))
    if r0_all_wrong and r1_all_wrong:
        r0_unanimous_wrong.append(e)

threshold_lines.append(f"\n{'='*70}")
threshold_lines.append(f"R0和R1分别全票判错 — 超级确定反例")
threshold_lines.append(f"{'='*70}")
for e in r0_unanimous_wrong:
    threshold_lines.append(
        f"  idx={e['sample_idx']}: {e['confusion_type']}, "
        f"R0全票({len(r0_preds)}/{len(r0_preds)})+R1全票({len(r1_preds)}/{len(r1_preds)}), "
        f"mean_wrong_conf={e['mean_wrong_conf']:.4f}, "
        f"filename={e['filename']}"
    )

with open(os.path.join(OUT_DIR, "threshold_analysis.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(threshold_lines))

# === 8. C2/C3/C4 Hard Samples ===
print("\n生成C2/C3/C4 hard samples...")
c234_hard = []

for r in results:
    if r["true_label"] not in [2, 3, 4]:
        continue
    i = r["sample_idx"]
    true_label = r["true_label"]

    # 被判错 = majority_vote != true_label
    if r["majority_vote"] == true_label:
        continue

    wrong_pred = r["majority_vote"]
    preds_i = np.array([all_preds[m][i] for m in range(n_models)])

    # 各模型投票详情
    vote_detail = {c: int(np.sum(preds_i == c)) for c in range(5)}

    # true class prob
    true_probs = np.array([all_probs[m][i, true_label] for m in range(n_models)])
    wrong_probs = np.array([all_probs[m][i, wrong_pred] for m in range(n_models)])

    c234_hard.append({
        "sample_idx": i,
        "filename": r["filename"],
        "true_label": true_label,
        "wrong_pred": wrong_pred,
        "agree_count": r["agree_count"],
        "vote_C0": vote_detail[0],
        "vote_C1": vote_detail[1],
        "vote_C2": vote_detail[2],
        "vote_C3": vote_detail[3],
        "vote_C4": vote_detail[4],
        "avg_true_class_prob": round(np.mean(true_probs), 4),
        "avg_wrong_class_prob": round(np.mean(wrong_probs), 4),
        "min_true_class_prob": round(np.min(true_probs), 4),
        "max_true_class_prob": round(np.max(true_probs), 4),
        "confusion_type": f"C{true_label}->C{wrong_pred}",
    })

# 按agree_count降序排列
c234_hard.sort(key=lambda x: -x["agree_count"])

c234_cols = ["sample_idx", "filename", "true_label", "wrong_pred", "agree_count",
             "vote_C0", "vote_C1", "vote_C2", "vote_C3", "vote_C4",
             "avg_true_class_prob", "avg_wrong_class_prob",
             "min_true_class_prob", "max_true_class_prob", "confusion_type"]
with open(os.path.join(OUT_DIR, "c234_hard_samples.csv"), "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=c234_cols)
    writer.writeheader()
    writer.writerows(c234_hard)

# === 9. 打印关键统计 ===
print("\n" + "=" * 70)
print("关键统计摘要")
print("=" * 70)
print(f"总样本数: {n_samples}")
print(f"总模型数: {n_models} (R0={len(r0_preds)}, R1={len(r1_preds)})")
print(f"Systematic errors (agree>=5): {len(sys_errors)}")
print(f"  Persistent errors: {sum(1 for e in sys_errors if e['persistent_error'])}")
print(f"  High-confidence errors: {sum(1 for e in sys_errors if e['high_conf_error'])}")
print(f"全票错误 (agree={n_models}): {len(unanimous_errors)}")
print(f"R0+R1分别全票判错: {len(r0_unanimous_wrong)}")
print(f"\nC2/C3/C4被判错样本: {len(c234_hard)}")

print("\n混淆类型统计:")
for conf_type in sorted(confusion_groups.keys()):
    group = confusion_groups[conf_type]
    print(f"  {conf_type}: {len(group)} 样本")

print("\n阈值统计:")
for thresh in thresholds:
    count = sum(1 for e in sys_errors if e["agree_count"] >= thresh)
    print(f"  agree >= {thresh}: {count} 个")

print(f"\n全票错误样本:")
for e in unanimous_errors:
    print(f"  idx={e['sample_idx']}: {e['confusion_type']}, filename={e['filename']}")

print(f"\nR0+R1分别全票判错:")
for e in r0_unanimous_wrong:
    print(f"  idx={e['sample_idx']}: {e['confusion_type']}, filename={e['filename']}")

print("\n所有文件已保存到:", OUT_DIR)
for f in os.listdir(OUT_DIR):
    print(f"  {f}")
