import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report

print("=" * 80)
print("5 BACKBONE TRAINING TEST RESULTS (seed=42, fold=0, 40 epochs)")
print("=" * 80)

results = {}
for bb in ["vitb14", "vits14", "plip", "conch", "biomedclip"]:
    data = np.load(f"oof_{bb}_s42_f0.npz")
    probs = data["oof_probs"]
    labels = data["labels"]
    preds = probs.argmax(axis=1)

    macro_f1 = f1_score(labels, preds, average="macro")
    bal_acc = balanced_accuracy_score(labels, preds)

    per_class = []
    for c in range(5):
        mask = labels == c
        if mask.sum() > 0:
            acc = (preds[mask] == c).mean()
            per_class.append("C%d=%.2f" % (c, acc))

    max_probs = probs.max(axis=1)
    results[bb] = macro_f1
    per_class_str = ", ".join(per_class)
    print("%12s: macro-F1=%.4f  bal_acc=%.4f  per_class=[%s]  conf_mean=%.3f" % (
        bb, macro_f1, bal_acc, per_class_str, max_probs.mean()))

print()
print("--- Detailed classification report for best model ---")
best_bb = max(results, key=results.get)
data = np.load(f"oof_{best_bb}_s42_f0.npz")
probs = data["oof_probs"]
labels = data["labels"]
preds = probs.argmax(axis=1)
print("Best: %s (F1=%.4f)" % (best_bb, results[best_bb]))
print(classification_report(labels, preds, target_names=["Class_%d" % i for i in range(5)]))

print()
print("--- Cross-model disagreement (decorrelation check) ---")
all_preds = {}
for bb in ["vitb14", "vits14", "plip", "conch", "biomedclip"]:
    data = np.load(f"oof_{bb}_s42_f0.npz")
    all_preds[bb] = data["oof_probs"].argmax(axis=1)

bb_list = ["vitb14", "vits14", "plip", "conch", "biomedclip"]
for i, bb1 in enumerate(bb_list):
    for bb2 in bb_list[i+1:]:
        disagree = (all_preds[bb1] != all_preds[bb2]).mean()
        print("  %s vs %s: disagreement=%.2f%%" % (bb1, bb2, disagree * 100))
