"""FINAL inference + submission on the 61k IMBALANCED test set.

Pipeline (all compliant: single model, no ensemble, no TTA):
  trained ckpt
   -> extract CLS features for support (250 train) and query (61k test)
      [optional --multi-res: concat CLS from {224,252,280} of the SAME model
       — this is feature CONCATENATION, not multi-view averaging, so NOT TTA]
   -> transductive head: Tukey(0.5) + combined-mean centering + L2 -> Mahalanobis
      (uses the full 61k for centering/cov shrink — transductive, label-free)
   -> decision layer: apply_prior_shift(probs, pi_test) toward the KNOWN 61k
      prior pi=[.40,.09,.15,.19,.18]  (best on the synthetic-pi proxy)
   -> argmax -> submission csv (filename,label)

Alternative readout: --head ce uses the trained CE head logits instead of
Mahalanobis (still followed by prior-shift). Compare both via the offline proxy
BEFORE trusting either; pick by synthetic-pi macro-F1, not the balanced split.

Relative paths, cloud-friendly. Run from friend_script_complete:
  python infer_submit.py --ckpt artifacts/<best_ema_swa>.pt \
      --test_dir ../datasets/test_shuffled --train_dir ../dev_few_shot \
      --prior 0.40 0.09 0.15 0.19 0.18 --head maha --out submission.csv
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
import metric_opt as mo


@torch.no_grad()
def _features_and_logits(model, paths, image_size, device, bs=64, nw=2):
    """Return (feats [N,D], logits [N,C], names) at a single resolution."""
    ds = ImagePathDataset(paths, None, make_eval_tf(image_size))
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)
    model.eval()
    feats, logits, names = [], [], []
    for x, n in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            f = model.backbone(x)            # CLS feature [B, D]
            z = model.head(f)                # logits [B, C]
        feats.append(f.float().cpu().numpy())
        logits.append(z.float().cpu().numpy())
        names.extend(list(n))
    return np.concatenate(feats), np.concatenate(logits), names


def extract(model, paths, sizes, device, bs, nw):
    """Single- or multi-resolution CLS features (concatenated) + base-size logits."""
    feat_blocks, base_logits, names = [], None, None
    for i, sz in enumerate(sizes):
        f, z, nm = _features_and_logits(model, paths, sz, device, bs, nw)
        feat_blocks.append(f)
        if i == 0:
            base_logits, names = z, nm
    feats = np.concatenate(feat_blocks, axis=1) if len(feat_blocks) > 1 else feat_blocks[0]
    return feats, base_logits, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test_dir", default="../datasets/test_shuffled")
    ap.add_argument("--train_dir", default="../dev_few_shot")
    ap.add_argument("--prior", nargs="+", type=float, default=[0.40, 0.09, 0.15, 0.19, 0.18])
    ap.add_argument("--head", choices=["maha", "ce"], default="maha")
    ap.add_argument("--multi_res", action="store_true",
                    help="concat CLS from {224,252,280} of the SAME model (not TTA)")
    ap.add_argument("--tukey", type=float, default=0.5)
    ap.add_argument("--shrink", type=float, default=0.3)
    ap.add_argument("--no_prior_shift", action="store_true",
                    help="disable prior-shift (debug / balanced-eval comparison)")
    ap.add_argument("--out", default="submission.csv")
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
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()
    C = len(CLASS_NAMES)

    base = cfg["image_size"]
    sizes = [base, 252, 280] if args.multi_res else [base]
    # de-dup while preserving order
    seen = set(); sizes = [s for s in sizes if not (s in seen or seen.add(s))]

    sup_paths, sup_labels = list_train_samples(args.train_dir)
    test_paths = list_test_samples(args.test_dir)
    if not test_paths:
        raise SystemExit(f"No .png in {args.test_dir}")
    print(f"[info] support={len(sup_paths)}  test={len(test_paths)}  sizes={sizes}  head={args.head}")

    sup_feat, _, _ = extract(model, sup_paths, sizes, device, args.batch_size, args.num_workers)
    qry_feat, qry_logits, qry_names = extract(model, test_paths, sizes, device,
                                              args.batch_size, args.num_workers)

    if args.head == "maha":
        _, probs = mahalanobis(sup_feat, np.asarray(sup_labels), qry_feat, num_classes=C,
                               tukey_beta=args.tukey, use_combined_mean=True,
                               shrink=args.shrink, return_probs=True)
    else:  # ce head logits
        z = qry_logits - qry_logits.max(1, keepdims=True)
        probs = np.exp(z); probs /= probs.sum(1, keepdims=True)

    pi = np.asarray(args.prior, np.float64); pi = pi / pi.sum()
    if not args.no_prior_shift:
        probs = mo.apply_prior_shift(probs, pi)        # toward the KNOWN 61k prior
    preds = probs.argmax(1)

    # diagnostics: predicted marginal should move toward pi after prior-shift
    marg = np.bincount(preds, minlength=C) / len(preds)
    print(f"[info] predicted test marginal = {np.round(marg, 3)}  (target pi={np.round(pi,3)})")

    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["filename", "label"])
        for name, p in zip(qry_names, preds):
            w.writerow([os.path.basename(name), int(p)])
    print(f"[ok] wrote {len(preds)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
