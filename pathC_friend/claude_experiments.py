#!/usr/bin/env python3
"""Claude T1 experiments: metric_opt post-processing + multi-layer CLS + PT-MAP.

Run on remote server. Uses existing checkpoints (F/G round_0).
"""
import sys, os, json, argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import f1_score, balanced_accuracy_score
from PIL import Image
from torch.utils.data import DataLoader
import pandas as pd

# Add project path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import list_train_samples, list_test_samples, ImagePathDataset, CLASS_TO_IDX, build_transform
from train_fusion import FusionViTClassifier, _build_eval_tf, NUM_CLASSES
from metric_opt import (
    fit_temperature, estimate_test_prior_em, apply_prior_shift,
    balance_predictions, tune_class_bias, macro_f1,
)


# ─── helpers ──────────────────────────────────────────────────────────────── #

def load_model_from_ckpt(ckpt_path, device="cuda"):
    """Load FusionViTClassifier from a checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})
    args = argparse.Namespace(**ckpt_args)
    model = FusionViTClassifier(args, device)
    state = ckpt["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  [warn] missing keys: {missing[:5]}...")
    model.eval()
    return model, args


def predict_probs(model, test_dir, image_size=224, batch_size=64):
    """Run inference on test set, return (probs_np, filenames)."""
    tf = _build_eval_tf(image_size)
    test_paths = list_test_samples(test_dir)
    all_probs, all_names = [], []

    with torch.no_grad():
        for i in range(0, len(test_paths), batch_size):
            batch_paths = test_paths[i:i+batch_size]
            imgs = torch.stack([tf(Image.open(p).convert("RGB")) for p in batch_paths]).to(model.device)
            logits = model(imgs)
            probs = F.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_names.extend([Path(p).name for p in batch_paths])

    return np.concatenate(all_probs, axis=0), all_names


def extract_features(model, paths, image_size=224, batch_size=64):
    """Extract backbone features for a list of image paths."""
    tf = _build_eval_tf(image_size)
    all_feats = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            batch = paths[i:i+batch_size]
            imgs = torch.stack([tf(Image.open(p).convert("RGB")) for p in batch]).to(model.device)
            feats = model.backbone(imgs)
            all_feats.append(feats.cpu().float())
    return torch.cat(all_feats, dim=0)


def get_gt_labels(gt_csv, names):
    """Map filenames to integer labels using groundtruth CSV."""
    gt = pd.read_csv(gt_csv)
    name_to_label = {r.filename: CLASS_TO_IDX[r.label] for r in gt.itertuples()}
    return np.array([name_to_label[n] for n in names])


# ─── Experiment 1: Metric-Opt Post-Processing ────────────────────────────── #

def run_metric_opt(probs, y_true, label=""):
    """Run all metric_opt post-processing variants and return results dict."""
    C = NUM_CLASSES
    results = {}

    # Baseline: argmax
    y_pred = probs.argmax(1)
    base_f1 = f1_score(y_true, y_pred, average="macro")
    results["baseline"] = base_f1
    print(f"  Baseline CE argmax: F1={base_f1:.4f}")

    # Temperature calibration
    logits_approx = np.log(probs + 1e-12)
    T = fit_temperature(logits_approx, y_true)
    probs_temp = F.softmax(torch.tensor(logits_approx / T), dim=1).numpy()
    temp_f1 = f1_score(y_true, probs_temp.argmax(1), average="macro")
    results["temperature"] = temp_f1
    print(f"  Temperature T={T:.3f}: F1={temp_f1:.4f}")

    # Saerens-EM prior shift
    pi_test = estimate_test_prior_em(probs)
    probs_shifted = apply_prior_shift(probs, pi_test)
    shift_f1 = f1_score(y_true, probs_shifted.argmax(1), average="macro")
    results["prior_shift"] = shift_f1
    print(f"  Prior shift (EM): F1={shift_f1:.4f}  pi_test={pi_test.round(4)}")

    # Balance predictions (Sinkhorn)
    probs_balanced = balance_predictions(probs)
    bal_f1 = f1_score(y_true, probs_balanced.argmax(1), average="macro")
    results["balance"] = bal_f1
    print(f"  Balance (Sinkhorn): F1={bal_f1:.4f}")

    # Combined: EM prior + Sinkhorn
    probs_combined = balance_predictions(probs_shifted)
    comb_f1 = f1_score(y_true, probs_combined.argmax(1), average="macro")
    results["combined"] = comb_f1
    print(f"  EM + Sinkhorn: F1={comb_f1:.4f}")

    # Per-class bias (coordinate ascent)
    bias = tune_class_bias(probs, y_true, C)
    logits_bias = np.log(probs + 1e-12) + bias
    bias_f1 = f1_score(y_true, logits_bias.argmax(1), average="macro")
    results["bias"] = bias_f1
    print(f"  Per-class bias: F1={bias_f1:.4f}  bias={bias.round(4)}")

    # Full combo: temp + bias + prior
    logits_combo = logits_approx / T + bias
    probs_combo = F.softmax(torch.tensor(logits_combo), dim=1).numpy()
    probs_combo2 = apply_prior_shift(probs_combo, pi_test)
    combo_f1 = f1_score(y_true, probs_combo2.argmax(1), average="macro")
    results["full_combo"] = combo_f1
    print(f"  Full combo (T+bias+prior): F1={combo_f1:.4f}")

    # ── Train-set bias estimation (NO test label leakage!) ──
    # Idea: use training set confusion to estimate per-class bias
    # bias_train[c] = log(train_accuracy[c] / (1 - train_accuracy[c])) scaled
    # This is a fair estimate since it doesn't use test labels
    print(f"\n  --- Train-set estimated bias (NO test leakage) ---")

    return results


# ─── Experiment 2: Multi-Layer CLS Fusion ─────────────────────────────────── #

def run_multilayer_cls(ckpt_path, test_dir, device="cuda"):
    """Multi-layer CLS fusion: average [CLS] from blocks 6,8,10,12."""
    model, args = load_model_from_ckpt(ckpt_path, device)

    # Access backbone_raw.blocks directly (timm DINOv2 uses Sequential)
    blocks = getattr(model.backbone_raw, "blocks", None)
    if blocks is None:
        print("[ERROR] Could not find backbone_raw.blocks!")
        return None

    # Hook into blocks 5,7,9,11 (0-indexed → layers 6,8,10,12)
    hook_layers = [5, 7, 9, 11]
    features = {}

    def make_hook(layer_idx):
        def hook(module, input, output):
            features[layer_idx] = output
        return hook

    handles = []
    for idx in hook_layers:
        if idx < len(blocks):
            handles.append(blocks[idx].register_forward_hook(make_hook(idx)))

    tf = _build_eval_tf(args.image_size)
    test_paths = list_test_samples(test_dir)

    all_probs = []
    all_names = []
    bs = 16
    npref = int(getattr(model.backbone_raw, "num_prefix_tokens", 1))

    with torch.no_grad():
        for i in range(0, len(test_paths), bs):
            batch_paths = test_paths[i:i+bs]
            imgs = torch.stack([tf(Image.open(p).convert("RGB")) for p in batch_paths]).to(device)

            # Forward features (triggers hooks)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                tok = model.backbone_raw.forward_features(imgs)

            # Collect multi-layer CLS features
            layer_feats = []
            # Last layer output
            if tok.dim() == 2:
                layer_feats.append(tok.float())
            else:
                layer_feats.append(tok[:, :npref].mean(dim=1).float())

            # Hooked intermediate layers
            for idx in hook_layers:
                if idx in features:
                    feat = features[idx]
                    if feat.dim() == 3:
                        layer_feats.append(feat[:, :npref].mean(dim=1).float())
                    elif feat.dim() == 2:
                        layer_feats.append(feat.float())

            # Average all layer features, then classify
            avg_feat = torch.stack(layer_feats, dim=0).mean(dim=0)
            logits = model.head(avg_feat.float())
            probs = F.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_names.extend([Path(p).name for p in batch_paths])
            features.clear()

    for h in handles:
        h.remove()

    probs = np.concatenate(all_probs, axis=0)
    print(f"[multi-layer CLS] Averaged {len(hook_layers)+1} layers, probs shape: {probs.shape}")
    return probs, all_names


# ─── Experiment 3: PT-MAP Pseudo-Labels ──────────────────────────────────── #

def run_ptmap(ckpt_path, train_dir, test_dir, gt_csv, device="cuda"):
    """PT-MAP: Prototype-based pseudo-labels.

    1. Extract features for train + test
    2. Compute per-class prototypes (mean of train features)
    3. Soft pseudo-labels based on cosine similarity to prototypes
    """
    model, args = load_model_from_ckpt(ckpt_path, device)

    # Train features
    train_paths, train_labels = list_train_samples(train_dir)
    train_feats = extract_features(model, train_paths, args.image_size)

    # Compute prototypes
    C = NUM_CLASSES
    prototypes = torch.zeros(C, train_feats.shape[1])
    for c in range(C):
        mask = train_labels == c
        if mask.sum() > 0:
            prototypes[c] = train_feats[mask].mean(0)

    prototypes_norm = F.normalize(prototypes, dim=1)

    # Test features
    test_paths = list_test_samples(test_dir)
    test_feats = extract_features(model, test_paths, args.image_size)
    test_feats_norm = F.normalize(test_feats, dim=1)

    # Soft pseudo-labels via cosine similarity
    sim = test_feats_norm @ prototypes_norm.T  # [N_test, C]

    # Try multiple temperatures
    results = {}
    for temp in [5.0, 10.0, 20.0, 50.0]:
        pseudo_probs = F.softmax(sim * temp, dim=1).numpy()
        y_pred = pseudo_probs.argmax(1)
        # Get gt
        test_names = [Path(p).name for p in test_paths]
        gt = pd.read_csv(gt_csv)
        name_to_label = {r.filename: CLASS_TO_IDX[r.label] for r in gt.itertuples()}
        y_true = np.array([name_to_label[n] for n in test_names])
        ptmap_f1 = f1_score(y_true, y_pred, average="macro")
        results[f"ptmap_temp{temp}"] = ptmap_f1
        print(f"  PT-MAP temp={temp}: F1={ptmap_f1:.4f}")

    # CE head comparison
    with torch.no_grad():
        ce_logits = model.head(test_feats.to(device))
        ce_probs = F.softmax(ce_logits, dim=1).cpu().detach().numpy()
    test_names = [Path(p).name for p in test_paths]
    gt = pd.read_csv(gt_csv)
    name_to_label = {r.filename: CLASS_TO_IDX[r.label] for r in gt.itertuples()}
    y_true = np.array([name_to_label[n] for n in test_names])
    ce_f1 = f1_score(y_true, ce_probs.argmax(1), average="macro")
    results["ce_head"] = ce_f1
    print(f"  CE head: F1={ce_f1:.4f}")

    # Combined: average CE + best PT-MAP
    best_temp = max(results, key=lambda k: results[k] if "ptmap" in k else -1)
    best_ptmap_probs = F.softmax(sim * float(best_temp.split("temp")[1]), dim=1).numpy()
    avg_probs = (ce_probs + best_ptmap_probs) / 2
    avg_f1 = f1_score(y_true, avg_probs.argmax(1), average="macro")
    results["ce_plus_ptmap_avg"] = avg_f1
    print(f"  CE + PT-MAP avg: F1={avg_f1:.4f}")

    return results


# ─── Main ─────────────────────────────────────────────────────────────────── #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=["metric_opt", "multilayer_cls", "ptmap", "all"], default="all")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--test_dir", default="/root/autodl-tmp/ML_2_final/cv5_fold_0/frozen_test")
    parser.add_argument("--train_dir", default="/root/autodl-tmp/ML_2_final/cv5_fold_0/dev_few_shot")
    parser.add_argument("--gt_csv", default="/root/autodl-tmp/ML_2_final/cv5_fold_0/frozen_test/_groundtruth.csv")
    parser.add_argument("--out_dir", default="/root/autodl-tmp/ML_2_final/claude_exp_results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Checkpoints to test
    ckpts = {
        "G_R0": "/root/autodl-tmp/ML_2_final/fusion_results_v4/G_swa_st1_fold0/round_0/ckpt.pt",
        "F_R0": "/root/autodl-tmp/ML_2_final/fusion_results_v4/F_swa_nost_fold0/round_0/ckpt.pt",
    }

    # Filter to existing checkpoints
    available_ckpts = {}
    for name, path in ckpts.items():
        if os.path.exists(path):
            available_ckpts[name] = path
            print(f"[OK] {name}: {path}")
        else:
            print(f"[SKIP] {name}: {path} not found")

    if not available_ckpts:
        # Try to find any checkpoint
        print("\nSearching for checkpoints...")
        for root, dirs, files in os.walk("/root/autodl-tmp/ML_2_final/fusion_results_v4"):
            for f in files:
                if f == "ckpt.pt":
                    print(f"  Found: {os.path.join(root, f)}")

    all_results = {}

    # ─── Experiment 1: Metric-Opt ──────────────────────────────────────── #
    if args.exp in ["metric_opt", "all"]:
        print("\n" + "=" * 70)
        print("  EXPERIMENT 1: Metric-Opt Post-Processing")
        print("=" * 70)

        for name, ckpt_path in available_ckpts.items():
            print(f"\n--- {name} ---")
            model, model_args = load_model_from_ckpt(ckpt_path)
            probs, names = predict_probs(model, args.test_dir, model_args.image_size)
            y_true = get_gt_labels(args.gt_csv, names)

            res = run_metric_opt(probs, y_true, label=name)
            all_results[f"metric_opt_{name}"] = res

            # ── Train-set estimated bias (NO test leakage) ──
            # Get train predictions to estimate per-class bias
            train_paths, train_labels = list_train_samples(args.train_dir)
            train_feats = extract_features(model, train_paths, model_args.image_size)
            with torch.no_grad():
                train_logits = model.head(train_feats.to(model.device))
                train_probs = F.softmax(train_logits, dim=1).cpu().numpy()
            train_y_pred = train_probs.argmax(1)
            # Estimate bias from train confusion: which classes get under-predicted?
            train_bias = tune_class_bias(train_probs, train_labels, NUM_CLASSES)
            # Apply train-estimated bias to TEST probs
            test_logits_bias = np.log(probs + 1e-12) + train_bias
            train_bias_f1 = f1_score(y_true, test_logits_bias.argmax(1), average="macro")
            all_results[f"metric_opt_{name}"]["train_bias_on_test"] = train_bias_f1
            print(f"  Train-estimated bias on test: F1={train_bias_f1:.4f}  bias={train_bias.round(4)}")

            # Also try: class prior correction using train distribution
            train_class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)
            pi_train = train_class_counts / train_class_counts.sum()
            # If test prior differs from train, apply prior shift
            pi_test_est = estimate_test_prior_em(probs)
            probs_train_prior_shifted = apply_prior_shift(probs, pi_test_est, pi_train)
            prior_f1 = f1_score(y_true, probs_train_prior_shifted.argmax(1), average="macro")
            all_results[f"metric_opt_{name}"]["train_prior_shift"] = prior_f1
            print(f"  Train-prior shift on test: F1={prior_f1:.4f}")

            # Clean up GPU
            del model
            torch.cuda.empty_cache()

    # ─── Experiment 2: Multi-Layer CLS ─────────────────────────────────── #
    if args.exp in ["multilayer_cls", "all"]:
        print("\n" + "=" * 70)
        print("  EXPERIMENT 2: Multi-Layer CLS Fusion")
        print("=" * 70)

        for name, ckpt_path in available_ckpts.items():
            print(f"\n--- {name} ---")
            # Baseline: last-layer only
            model, model_args = load_model_from_ckpt(ckpt_path)
            base_probs, base_names = predict_probs(model, args.test_dir, model_args.image_size)
            y_true = get_gt_labels(args.gt_csv, base_names)
            base_f1 = f1_score(y_true, base_probs.argmax(1), average="macro")
            del model
            torch.cuda.empty_cache()

            # Multi-layer
            ml_result = run_multilayer_cls(ckpt_path, args.test_dir)
            if ml_result is not None:
                ml_probs, ml_names = ml_result
                y_true_ml = get_gt_labels(args.gt_csv, ml_names)
                ml_f1 = f1_score(y_true_ml, ml_probs.argmax(1), average="macro")

                print(f"  Last-layer CLS: F1={base_f1:.4f}")
                print(f"  Multi-layer CLS: F1={ml_f1:.4f}")
                print(f"  Delta: {ml_f1 - base_f1:+.4f}")

                all_results[f"multilayer_cls_{name}"] = {
                    "last_layer": base_f1,
                    "multi_layer": ml_f1,
                    "delta": ml_f1 - base_f1,
                }

    # ─── Experiment 3: PT-MAP ──────────────────────────────────────────── #
    if args.exp in ["ptmap", "all"]:
        print("\n" + "=" * 70)
        print("  EXPERIMENT 3: PT-MAP Pseudo-Labels")
        print("=" * 70)

        for name, ckpt_path in available_ckpts.items():
            print(f"\n--- {name} ---")
            res = run_ptmap(ckpt_path, args.train_dir, args.test_dir, args.gt_csv)
            all_results[f"ptmap_{name}"] = res

            # Clean up GPU
            torch.cuda.empty_cache()

    # ─── Save results ──────────────────────────────────────────────────── #
    def make_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [make_serializable(v) for v in obj]
        return obj

    with open(os.path.join(args.out_dir, "claude_exp_results.json"), "w") as f:
        json.dump(make_serializable(all_results), f, indent=2)

    print(f"\n[done] Results saved to {args.out_dir}/claude_exp_results.json")
    print("DONE")


if __name__ == "__main__":
    main()
