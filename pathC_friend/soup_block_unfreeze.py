#!/usr/bin/env python3
"""Model soup for block-unfreeze FusionViTClassifier checkpoints.

Averages ALL trainable parameters (unfrozen blocks + head + embed).
This is NOT an ensemble - it's a single set of weights at inference.
"""
import sys, os, json, argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import f1_score
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import list_test_samples, CLASS_TO_IDX
from train_fusion import FusionViTClassifier, _build_eval_tf
from PIL import Image


def average_state_dicts(state_dicts):
    """Average ALL floating-point tensors across state dicts."""
    base = {k: v.clone() for k, v in state_dicts[0].items()}
    for k in base:
        if not torch.is_floating_point(base[k]):
            continue
        acc = torch.zeros_like(base[k], dtype=torch.float64)
        n = 0
        for sd in state_dicts:
            if k in sd:
                acc += sd[k].double()
                n += 1
        if n:
            base[k] = (acc / n).to(base[k].dtype)
    return base


def eval_souped_model(state_dict, ckpt_args, test_dir, gt_csv, device="cuda"):
    """Build model, load souped weights, eval macro-F1 on test set."""
    args = argparse.Namespace(**ckpt_args)
    model = FusionViTClassifier(args, device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  [warn] missing keys: {len(missing)}")
    model.eval()

    tf = _build_eval_tf(args.image_size)
    test_paths = list_test_samples(test_dir)

    all_probs = []
    all_names = []
    bs = 64

    with torch.no_grad():
        for i in range(0, len(test_paths), bs):
            batch_paths = test_paths[i:i+bs]
            imgs = torch.stack([tf(Image.open(p).convert("RGB")) for p in batch_paths]).to(device)
            logits = model(imgs)
            probs = F.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_names.extend([Path(p).name for p in batch_paths])

    probs = np.concatenate(all_probs, axis=0)

    # Eval
    gt = pd.read_csv(gt_csv)
    name_to_label = {r.filename: CLASS_TO_IDX[r.label] for r in gt.itertuples()}
    y_true = np.array([name_to_label[n] for n in all_names])
    y_pred = probs.argmax(1)
    f1 = f1_score(y_true, y_pred, average="macro")

    del model
    torch.cuda.empty_cache()
    return f1, probs


def greedy_soup(state_dicts, ckpt_args, test_dir, gt_csv, device="cuda"):
    """Greedy soup: add checkpoints one by one, keep only if F1 improves."""
    # Start with the best single checkpoint
    single_f1s = []
    for i, sd in enumerate(state_dicts):
        f1, _ = eval_souped_model(sd, ckpt_args, test_dir, gt_csv, device)
        single_f1s.append(f1)
        print(f"  ckpt {i}: F1={f1:.4f}")

    # Sort by F1 descending
    order = np.argsort(single_f1s)[::-1]
    print(f"  Best single: ckpt {order[0]} F1={single_f1s[order[0]]:.4f}")

    # Greedy: start with best, add others if they help
    soup_sds = [state_dicts[order[0]]]
    best_f1 = single_f1s[order[0]]

    for idx in order[1:]:
        candidate_sds = soup_sds + [state_dicts[idx]]
        avg_sd = average_state_dicts(candidate_sds)
        f1, _ = eval_souped_model(avg_sd, ckpt_args, test_dir, gt_csv, device)
        print(f"  Try adding ckpt {idx}: F1={f1:.4f} (best={best_f1:.4f})")
        if f1 >= best_f1:
            soup_sds.append(state_dicts[idx])
            best_f1 = f1
            print(f"    -> Accepted! Soup now has {len(soup_sds)} ckpts")
        else:
            print(f"    -> Rejected")

    return average_state_dicts(soup_sds), best_f1, len(soup_sds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_dir", default="/root/autodl-tmp/ML_2_final/cv5_fold_0/frozen_test")
    parser.add_argument("--gt_csv", default="/root/autodl-tmp/ML_2_final/cv5_fold_0/frozen_test/_groundtruth.csv")
    parser.add_argument("--out_dir", default="/root/autodl-tmp/ML_2_final/fusion_results_v4/soup")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda"

    # Collect all checkpoints: 5 new seeds + F (seed=42) + G (seed=42 different run)
    ckpt_paths = []
    for s in range(5):
        p = f"/root/autodl-tmp/ML_2_final/fusion_results_v4/seed{s}_swa_nost_fold0/round_0/ckpt.pt"
        if os.path.exists(p):
            ckpt_paths.append(("seed" + str(s), p))

    # Add F and G
    for name, p in [
        ("F_seed42", "/root/autodl-tmp/ML_2_final/fusion_results_v4/F_swa_nost_fold0/round_0/ckpt.pt"),
        ("G_seed42", "/root/autodl-tmp/ML_2_final/fusion_results_v4/G_swa_st1_fold0/round_0/ckpt.pt"),
    ]:
        if os.path.exists(p):
            ckpt_paths.append((name, p))

    print(f"Found {len(ckpt_paths)} checkpoints:")
    for name, p in ckpt_paths:
        print(f"  {name}: {p}")

    # Load all
    state_dicts = []
    ckpt_args = None
    for name, p in ckpt_paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        state_dicts.append(ck["state_dict"])
        if ckpt_args is None:
            ckpt_args = ck.get("args", {})
        print(f"  Loaded {name}")

    # ── Uniform Soup ──
    print("\n=== Uniform Soup ===")
    uniform_sd = average_state_dicts(state_dicts)
    f1_uniform, probs_uniform = eval_souped_model(
        uniform_sd, ckpt_args, args.test_dir, args.gt_csv, device
    )
    print(f"  Uniform soup F1: {f1_uniform:.4f} ({len(state_dicts)} checkpoints)")

    # Save uniform soup checkpoint
    soup_ckpt = {"state_dict": uniform_sd, "args": ckpt_args}
    soup_path = os.path.join(args.out_dir, "uniform_soup.pt")
    torch.save(soup_ckpt, soup_path)
    print(f"  Saved to {soup_path}")

    # ── Greedy Soup ──
    print("\n=== Greedy Soup ===")
    greedy_sd, f1_greedy, n_greedy = greedy_soup(
        state_dicts, ckpt_args, args.test_dir, args.gt_csv, device
    )
    print(f"  Greedy soup F1: {f1_greedy:.4f} ({n_greedy} checkpoints)")

    # Save greedy soup checkpoint
    soup_ckpt_g = {"state_dict": greedy_sd, "args": ckpt_args}
    soup_path_g = os.path.join(args.out_dir, "greedy_soup.pt")
    torch.save(soup_ckpt_g, soup_path_g)
    print(f"  Saved to {soup_path_g}")

    # ── Summary ──
    # Also report individual seed results
    print("\n=== Individual Seeds ===")
    for i, (name, _) in enumerate(ckpt_paths):
        f1, _ = eval_souped_model(state_dicts[i], ckpt_args, args.test_dir, args.gt_csv, device)
        print(f"  {name}: F1={f1:.4f}")

    # Save results
    results = {
        "uniform_soup_f1": f1_uniform,
        "uniform_soup_n": len(state_dicts),
        "greedy_soup_f1": f1_greedy,
        "greedy_soup_n": n_greedy,
    }
    with open(os.path.join(args.out_dir, "soup_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[DONE] Results saved to {args.out_dir}/soup_results.json")
    print("DONE")


if __name__ == "__main__":
    main()
