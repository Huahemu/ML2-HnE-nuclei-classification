"""Estimate the TEST-SET class prior (5 proportions) from a trained checkpoint +
the unlabeled test set, via several label-shift estimators -> a consensus + a
BALANCED-vs-IMBALANCED verdict. This is the missing fact that unlocks the ~0.08
macro-F1 headroom (per-class thresholds / prior-shift).

Run from the friend_script_complete folder (relative paths, cloud-friendly):
  python estimate_test_prior.py --ckpt artifacts/selftrain/round_0/ckpt.pt \
      --test_dir ../datasets/test_shuffled --train_dir ../dev_few_shot --out test_prior.json
  # unbiased confusion (recommended): pass a 5-fold OOF .npz (keys: oof_probs, labels)
  python estimate_test_prior.py --ckpt ... --oof_npz ../artifacts/outputs/oof/<m>.npz

Estimators:
  * raw predicted marginal  — mean softmax over the test set (biased by the model)
  * Saerens-EM              — fixed-point on the soft outputs (amplifies skew)
  * RLLS                    — ridge label-shift via a soft confusion matrix (robust)
  * consensus              — element-wise median of the three, renormalized
VERDICT: if total-variation(predicted marginal, uniform) < 0.10 -> ~balanced ->
do NOT push the marginal, use the plug-in macro-F1 threshold optimizer; else use
the consensus prior for prior-shift + per-class thresholds.
"""
from __future__ import annotations
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import list_test_samples, list_train_samples, ImagePathDataset, CLASS_NAMES
from train_lora import LoRAViTClassifier, make_eval_tf
import metric_opt as mo


@torch.no_grad()
def predict_probs(model, paths, image_size, device, bs=64, nw=2):
    ds = ImagePathDataset(paths, None, make_eval_tf(image_size))
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)
    model.eval()
    probs, names = [], []
    for x, n in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(x)
        probs.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
        names.extend(list(n))
    return np.concatenate(probs, axis=0), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="trained LoRA checkpoint .pt")
    ap.add_argument("--test_dir", default="../datasets/test_shuffled")
    ap.add_argument("--train_dir", default="../dev_few_shot")
    ap.add_argument("--oof_npz", default=None,
                    help="optional OOF .npz (keys oof_probs,labels) for an UNBIASED confusion matrix")
    ap.add_argument("--out", default="test_prior.json")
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
    size = cfg["image_size"]

    test_paths = list_test_samples(args.test_dir)
    if not test_paths:
        raise SystemExit(f"No .png in {args.test_dir}")
    test_probs, _ = predict_probs(model, test_paths, size, device, args.batch_size, args.num_workers)
    print(f"[info] {len(test_paths)} test images, backbone={cfg['backbone']}")

    if args.oof_npz:
        d = np.load(args.oof_npz, allow_pickle=True)
        oof_probs, oof_labels = d["oof_probs"], d["labels"]
        print(f"[info] confusion from OOF {args.oof_npz} ({len(oof_labels)} samples)")
    else:
        tr_paths, tr_labels = list_train_samples(args.train_dir)
        oof_probs, _ = predict_probs(model, tr_paths, size, device, args.batch_size, args.num_workers)
        oof_labels = tr_labels
        print("[warn] using IN-SAMPLE train confusion (optimistic) — pass --oof_npz for unbiased RLLS")

    raw, tv = mo.marginal_diagnostic(test_probs)
    sae = mo.estimate_test_prior_em(test_probs)
    rlls = mo.estimate_prior_rlls(oof_probs, oof_labels, test_probs, C)
    consensus = np.median(np.stack([raw, sae, rlls], 0), axis=0)
    consensus = consensus / consensus.sum()

    print("\n=== test class-prior estimates ===")
    print(f"{'class':<10}{'raw':>8}{'saerens':>9}{'rlls':>8}{'consensus':>11}")
    for c in range(C):
        print(f"{CLASS_NAMES[c]:<10}{raw[c]:>8.3f}{sae[c]:>9.3f}{rlls[c]:>8.3f}{consensus[c]:>11.3f}")
    print(f"\nTotal-variation(predicted marginal, uniform) = {tv:.3f}")
    balanced = tv < 0.10
    verdict = ("~BALANCED (TV<0.10) -> do NOT push the marginal; use plug-in macro-F1 "
               "thresholds (optimize_macro_f1_thresholds)") if balanced else \
              ("IMBALANCED -> use the consensus prior for apply_prior_shift + per-class "
               "thresholds (tune toward consensus)")
    print(f"VERDICT: {verdict}")

    json.dump({"class_names": CLASS_NAMES, "raw_marginal": raw.tolist(),
               "saerens": sae.tolist(), "rlls": rlls.tolist(),
               "consensus": consensus.tolist(), "tv_from_uniform": float(tv),
               "balanced": bool(balanced), "verdict": verdict,
               "ckpt": args.ckpt}, open(args.out, "w"), indent=2)
    print(f"[ok] wrote {args.out}")


if __name__ == "__main__":
    main()
