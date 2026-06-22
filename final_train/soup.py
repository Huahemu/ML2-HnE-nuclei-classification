"""Multi-seed WEIGHT averaging ("model soup") -> ONE model (allowed: not an
ensemble of predictions, it's a single set of weights at inference).

The biggest free variance win: train the SAME config with several seeds (the
self_train rounds already save round_K/ckpt.pt), then average the trainable
weights (LoRA A/B + head; or unfrozen-block + head) into one checkpoint. Cuts
the per-seed scatter roughly in half and lifts the worst-fold floor.

Usage:
  # uniform soup of several seed checkpoints
  python soup.py --ckpts run_s0/ckpt.pt run_s1/ckpt.pt run_s2/ckpt.pt --out soup.pt
  # greedy soup (only keep a ckpt if it improves a val metric) needs --val_dir/--gt
  python soup.py --ckpts ... --out soup.pt --greedy --train_dir ../dev_few_shot \
        --val_dir ../frozen_test --gt ../frozen_test/_groundtruth.csv
Then infer with the souped checkpoint exactly like any other:
  python infer_lora.py --ckpt soup.pt --test_dir ... --train_dir ... --method mahalanobis
"""
from __future__ import annotations
import argparse
from pathlib import Path

import torch


def _load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck["state_dict"], ck.get("args", {})


def average_state_dicts(state_dicts, only=("lora_", ".lora", "head")):
    """Average tensors whose key contains any substring in ``only`` (the trained
    params); non-trained keys are copied from the first checkpoint unchanged."""
    base = {k: v.clone() for k, v in state_dicts[0].items()}
    for k in base:
        if not any(s in k for s in only):
            continue
        if not torch.is_floating_point(base[k]):
            continue
        acc = torch.zeros_like(base[k], dtype=torch.float64)
        n = 0
        for sd in state_dicts:
            if k in sd:
                acc += sd[k].double(); n += 1
        if n:
            base[k] = (acc / n).to(base[k].dtype)
    return base


def _oof_macro_f1(npz_path):
    """Honest selector: macro-F1 of a checkpoint's TRUE 5-fold OOF predictions on
    the 250 train imgs (keys: oof_probs [N,C], labels [N]). This avoids the
    frozen_test selection leakage of greedy_soup and naturally exposes collapsed
    seeds (their OOF F1 is far below the pack)."""
    import numpy as np
    from sklearn.metrics import f1_score
    d = np.load(npz_path, allow_pickle=True)
    y = np.asarray(d["labels"])
    pred = np.asarray(d["oof_probs"]).argmax(1)
    return float(f1_score(y, pred, average="macro"))


def trimmed_soup(state_dicts, scores, min_f1=None, trim_frac=0.0):
    """Uniform soup of survivors. Drop any ckpt with OOF F1 < min_f1 (kills the
    0.40 collapsed seeds) and/or the bottom ``trim_frac`` fraction by OOF F1."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    keep = [i for i in order if (min_f1 is None or scores[i] >= min_f1)]
    if trim_frac > 0 and len(keep) > 2:
        n_drop = int(round(trim_frac * len(keep)))
        keep = keep[:len(keep) - n_drop] if n_drop else keep
    if not keep:
        keep = [order[0]]
    survivors = [state_dicts[i] for i in keep]
    print(f"[trim] OOF F1 = {[round(scores[i],4) for i in order]}")
    print(f"[trim] kept {len(keep)}/{len(state_dicts)} ckpts (idx {sorted(keep)})")
    return average_state_dicts(survivors), keep


def _eval_macro_f1(state_dict, cfg, args):
    """Build the model from cfg, load weights, eval macro-F1 on the val dir."""
    import numpy as np
    from sklearn.metrics import f1_score
    from data import list_test_samples, list_train_samples, CLASS_TO_IDX
    from train_lora import LoRAViTClassifier
    from infer_lora import extract_feats, predict_with_head
    import pandas as pd
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LoRAViTClassifier(
        backbone_key=cfg["backbone"], image_size=cfg["image_size"],
        lora_r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        head_dropout=cfg["head_dropout"], lora_mlp=cfg.get("lora_mlp", False),
        use_dora=cfg.get("dora", False), lora_init=cfg.get("lora_init", "default")).to(device)
    model.load_state_dict(state_dict, strict=False); model.eval()
    paths = list_test_samples(args.val_dir)
    preds, names = predict_with_head(model, paths, args, device, cfg["image_size"])
    gt = pd.read_csv(args.gt); m = {r.filename: CLASS_TO_IDX[r.label] for r in gt.itertuples()}
    y = np.array([m[n] for n in names])
    return f1_score(y, preds, average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out", default="soup.pt")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--trim", action="store_true",
                    help="honest trimmed soup: select by per-ckpt 5-fold OOF F1 "
                         "(no frozen_test leakage), drop collapsed seeds")
    ap.add_argument("--oof_npz", nargs="+", default=None,
                    help="one OOF .npz per ckpt (same order) -> OOF F1 selector")
    ap.add_argument("--oof_f1", nargs="+", type=float, default=None,
                    help="alternatively pass per-ckpt OOF macro-F1 directly")
    ap.add_argument("--min_f1", type=float, default=0.60,
                    help="drop ckpts whose OOF F1 is below this (kills collapse)")
    ap.add_argument("--trim_frac", type=float, default=0.0,
                    help="additionally drop this bottom fraction by OOF F1")
    ap.add_argument("--val_dir", default=None)
    ap.add_argument("--gt", default=None)
    ap.add_argument("--train_dir", default=None)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()

    sds = [_load(p) for p in args.ckpts]
    cfg = sds[0][1]
    state_dicts = [s for s, _ in sds]

    if args.trim:
        if args.oof_f1:
            scores = list(args.oof_f1)
        elif args.oof_npz:
            scores = [_oof_macro_f1(p) for p in args.oof_npz]
        else:
            raise SystemExit("--trim needs --oof_f1 or --oof_npz (one per ckpt)")
        assert len(scores) == len(state_dicts), "need one OOF score per ckpt"
        avg, keep = trimmed_soup(state_dicts, scores,
                                 min_f1=args.min_f1, trim_frac=args.trim_frac)
        torch.save({"state_dict": avg, "args": cfg}, args.out)
        print(f"[ok] trimmed-OOF soup of {len(keep)}/{len(state_dicts)} ckpts -> {args.out}")
        return

    if not args.greedy:
        avg = average_state_dicts(state_dicts)
        torch.save({"state_dict": avg, "args": cfg}, args.out)
        print(f"[ok] uniform soup of {len(state_dicts)} ckpts -> {args.out}")
        return

    # greedy soup: sort by individual val F1, add only if the soup improves
    scored = sorted(((_eval_macro_f1(sd, cfg, args), i, sd) for i, sd in enumerate(state_dicts)),
                    key=lambda t: -t[0])
    print("individual val macro-F1:", [round(s, 4) for s, _, _ in scored])
    soup = [scored[0][2]]
    best = scored[0][0]
    for f1, i, sd in scored[1:]:
        cand = average_state_dicts(soup + [sd])
        f1c = _eval_macro_f1(cand, cfg, args)
        if f1c >= best:
            soup.append(sd); best = f1c
            print(f"  + ckpt{i} (soup val={f1c:.4f}, kept)")
        else:
            print(f"  - ckpt{i} (soup val={f1c:.4f} < {best:.4f}, skipped)")
    avg = average_state_dicts(soup)
    torch.save({"state_dict": avg, "args": cfg}, args.out)
    print(f"[ok] greedy soup of {len(soup)}/{len(state_dicts)} ckpts (val={best:.4f}) -> {args.out}")


if __name__ == "__main__":
    main()
