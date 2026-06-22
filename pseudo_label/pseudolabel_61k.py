"""N5: one-shot CLASS-BALANCED pseudo-label harvest from the 61k unlabeled test.

Rationale: iterative self_train collapsed on the STRONG base (confirmation bias,
R0 best). Instead, harvest ONCE from the best model (EMA+SWA soup, ~0.84 fold0)
at 61k scale with a CLASS-BALANCED quota, then retrain the winning recipe on
250 + pseudo. Quota is class-BALANCED (not the imbalanced pool prior pi) because
macro-F1 weights classes equally — harvesting by pi would flood Class_0 and
starve Class_1, hurting the metric. The pool's pi only caps how many of each
class are *available*; rare-class confidence is relaxed to still hit the quota.

Outputs (self_train-compatible format):
  * pseudo_labels.csv      columns: filename, pseudo_class, confidence
  * train_plus_pseudo.csv  columns: filepath, label   (250 real + accepted pseudo)

Relative paths. Run from friend_script_complete:
  python pseudolabel_61k.py --ckpt artifacts/<best_soup>.pt \
      --test_dir ../datasets/test_shuffled --train_dir ../dev_few_shot \
      --per_class 200 --conf 0.95 --rare_conf 0.80 --head maha
"""
from __future__ import annotations
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import list_test_samples, list_train_samples, ImagePathDataset, CLASS_NAMES
from train_lora import LoRAViTClassifier, make_eval_tf
from transductive import mahalanobis


@torch.no_grad()
def _feats_logits(model, paths, size, device, bs, nw):
    ds = ImagePathDataset(paths, None, make_eval_tf(size))
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)
    model.eval()
    feats, logits, names = [], [], []
    for x, n in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            f = model.backbone(x); z = model.head(f)
        feats.append(f.float().cpu().numpy()); logits.append(z.float().cpu().numpy())
        names.extend(list(n))
    return np.concatenate(feats), np.concatenate(logits), names


def class_balanced_select(probs, names, per_class, conf, rare_conf, C):
    """Per class c: take up to `per_class` test imgs with prob[c] highest, keeping
    those with prob>=conf; if the quota is not met, relax to >=rare_conf so rare
    classes still get coverage. A name is assigned to at most one class (its top
    class), preventing duplicates. Returns list of (name, c, confidence)."""
    top = probs.argmax(1)
    chosen, used = [], set()
    # order classes from rarest-predicted to most common so rare classes get first pick
    pred_counts = np.bincount(top, minlength=C)
    for c in np.argsort(pred_counts):
        cand = [i for i in range(len(names)) if top[i] == c and names[i] not in used]
        cand.sort(key=lambda i: -probs[i, c])
        picked = [i for i in cand if probs[i, c] >= conf][:per_class]
        if len(picked) < per_class:                       # relax for rare classes
            extra = [i for i in cand if rare_conf <= probs[i, c] < conf]
            picked += extra[:per_class - len(picked)]
        for i in picked:
            chosen.append((names[i], int(c), float(probs[i, c]))); used.add(names[i])
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test_dir", default="../datasets/test_shuffled")
    ap.add_argument("--train_dir", default="../dev_few_shot")
    ap.add_argument("--head", choices=["maha", "ce"], default="maha")
    ap.add_argument("--per_class", type=int, default=200, help="balanced quota per class")
    ap.add_argument("--conf", type=float, default=0.95)
    ap.add_argument("--rare_conf", type=float, default=0.80, help="relaxed floor for rare classes")
    ap.add_argument("--tukey", type=float, default=0.5)
    ap.add_argument("--shrink", type=float, default=0.3)
    ap.add_argument("--out_pseudo", default="pseudo_labels.csv")
    ap.add_argument("--out_manifest", default="train_plus_pseudo.csv")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["args"]
    model = LoRAViTClassifier(
        backbone_key=cfg["backbone"], image_size=cfg["image_size"],
        lora_r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        head_dropout=cfg["head_dropout"], lora_mlp=cfg.get("lora_mlp", False),
        use_dora=cfg.get("dora", False), lora_init=cfg.get("lora_init", "default")).to(device)
    model.load_state_dict(ck["state_dict"], strict=False); model.eval()
    C = len(CLASS_NAMES); size = cfg["image_size"]

    sup_paths, sup_labels = list_train_samples(args.train_dir)
    test_paths = list_test_samples(args.test_dir)
    sup_feat, _, _ = _feats_logits(model, sup_paths, size, device, args.batch_size, args.num_workers)
    qry_feat, qry_logits, names = _feats_logits(model, test_paths, size, device,
                                                args.batch_size, args.num_workers)
    if args.head == "maha":
        _, probs = mahalanobis(sup_feat, np.asarray(sup_labels), qry_feat, num_classes=C,
                               tukey_beta=args.tukey, use_combined_mean=True,
                               shrink=args.shrink, return_probs=True)
    else:
        z = qry_logits - qry_logits.max(1, keepdims=True)
        probs = np.exp(z); probs /= probs.sum(1, keepdims=True)

    chosen = class_balanced_select(probs, names, args.per_class, args.conf, args.rare_conf, C)
    counts = np.bincount([c for _, c, _ in chosen], minlength=C).tolist()
    print(f"[info] harvested {len(chosen)} pseudo-labels  per-class={counts}  "
          f"(quota {args.per_class}/class, conf>={args.conf}, rare>={args.rare_conf})")

    name2path = {os.path.basename(p): p for p in test_paths}
    with open(args.out_pseudo, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["filename", "pseudo_class", "confidence"])
        for n, c, conf in chosen:
            w.writerow([os.path.basename(n), c, f"{conf:.4f}"])
    with open(args.out_manifest, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["filepath", "label"])
        for p, y in zip(sup_paths, sup_labels):
            w.writerow([p, int(y)])
        for n, c, _ in chosen:
            w.writerow([name2path.get(os.path.basename(n), n), c])
    print(f"[ok] wrote {args.out_pseudo} and {args.out_manifest} "
          f"({len(sup_paths)} real + {len(chosen)} pseudo)")


if __name__ == "__main__":
    main()
