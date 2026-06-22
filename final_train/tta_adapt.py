"""D3: PRIOR-AWARE test-time adaptation (SHOT/TENT) on the 61k unlabeled test.
Adapts ONE model's LayerNorm affine params (no new weights, no ensemble, no
augmentation-averaging => not the banned TTA) by minimizing prediction entropy
PLUS a KL-to-known-prior diversity term. The KL-to-pi term replaces the usual
uniform diversity regularizer so the marginal is pulled toward the KNOWN
imbalanced pi=[.40,.09,.15,.19,.18] instead of collapsing to the majority class
(the classic failure of plain entropy-min on imbalanced data).

  loss = mean_i H(p_i)  +  lambda * KL( mean_i p_i || pi )

Run from friend_script_complete:
  python tta_adapt.py --ckpt artifacts/<best>.pt --test_dir ../datasets/test_shuffled \
      --prior 0.40 0.09 0.15 0.19 0.18 --steps 1 --lr 1e-3 --lam 1.0 --out tta_submission.csv
"""
from __future__ import annotations
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import list_test_samples, ImagePathDataset
from train_lora import LoRAViTClassifier, make_eval_tf


def collect_norm_params(model):
    """TENT/SHOT adapt only normalization affine params (LayerNorm weight+bias)."""
    params = []
    for n, p in model.named_parameters():
        p.requires_grad = False
        if "norm" in n.lower() and p.ndim == 1:
            p.requires_grad = True
            params.append(p)
    return params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test_dir", default="../datasets/test_shuffled")
    ap.add_argument("--prior", nargs="+", type=float, default=[0.40, 0.09, 0.15, 0.19, 0.18])
    ap.add_argument("--steps", type=int, default=1, help="adaptation epochs over the 61k")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=1.0, help="weight of KL-to-pi diversity term")
    ap.add_argument("--prior_shift", action="store_true", help="also prior-shift the final probs")
    ap.add_argument("--out", default="tta_submission.csv")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=4)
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
    size = cfg["image_size"]
    pi = torch.tensor(np.asarray(args.prior, np.float64) / np.sum(args.prior),
                      dtype=torch.float32, device=device)

    paths = list_test_samples(args.test_dir)
    ds = ImagePathDataset(paths, None, make_eval_tf(size))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True)

    params = collect_norm_params(model)
    opt = torch.optim.Adam(params, lr=args.lr)
    model.train()                                   # LN in train mode for adaptation
    for step in range(args.steps):
        tot = 0.0
        for x, _ in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(x)
                p = F.softmax(logits.float(), dim=-1)
                ent = -(p * torch.log(p + 1e-12)).sum(1).mean()
                mean_p = p.mean(0)
                kl = (mean_p * (torch.log(mean_p + 1e-12) - torch.log(pi + 1e-12))).sum()
                loss = ent + args.lam * kl
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        print(f"[adapt step {step+1}/{args.steps}] loss={tot/len(loader):.4f}")

    # final prediction (deterministic order)
    model.eval()
    eval_loader = DataLoader(ImagePathDataset(paths, None, make_eval_tf(size)),
                             batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)
    probs, names = [], []
    with torch.no_grad():
        for x, n in eval_loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(x)
            probs.append(F.softmax(logits.float(), -1).cpu().numpy()); names.extend(list(n))
    probs = np.concatenate(probs)
    if args.prior_shift:
        import metric_opt as mo
        probs = mo.apply_prior_shift(probs, pi.cpu().numpy())
    preds = probs.argmax(1)
    C = probs.shape[1]
    print(f"[TTA] predicted marginal = {np.round(np.bincount(preds,minlength=C)/len(preds),3)}"
          f"  (target pi={np.round(pi.cpu().numpy(),3)})")
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["filename", "label"])
        for n, p in zip(names, preds):
            w.writerow([os.path.basename(str(n)), int(p)])
    print(f"[ok] wrote {args.out} ({len(preds)} preds)")


if __name__ == "__main__":
    main()
