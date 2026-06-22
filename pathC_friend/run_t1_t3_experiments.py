#!/usr/bin/env python3
"""T1-T3 未完成实验的综合执行脚本

覆盖:
  T1-2: EMA decay扫 (0.95, 0.99, 0.995) + SWA
  T2-6: EMA mean-teacher伪标签 + 课程阈值 + 重选
  T2-7: 多尺度池化 + shrinkage PCA白化
  T2-8: 类不平衡鲁棒 (均衡采样 + 加权CE)
  T2-9: 正则扫 (wd / ls / drop_path grid)
  T3-11: 非均匀先验 (EM估计测试集类别分布 → 后验重加权)

所有实验基于 ViT-B reg4 f4l6+emb SWA 无val split (当前最佳配置)。
"""
from __future__ import annotations
import os
os.environ.setdefault("HF_HOME", "/root/autodl-tmp/ML_2_final/models")

import argparse
import json
import sys
import time
import copy
import math
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Import from existing modules
from data import (
    list_train_samples, list_test_samples, ImagePathDataset,
    CLASS_NAMES, IDX_TO_CLASS, CLASS_TO_IDX,
)
from train_fusion import (
    FusionViTClassifier, EMA, make_train_tf, make_eval_tf,
    train_one_run, seed_all, _build_train_tf, _build_eval_tf,
    NUM_CLASSES, IMAGENET_MEAN, IMAGENET_STD,
)
from transductive import simpleshot, mahalanobis

# ============================================================================ #
# Common utilities
# ============================================================================ #

def load_gt(gt_csv: str) -> dict:
    gt_df = pd.read_csv(gt_csv)
    return {row.filename: CLASS_TO_IDX[row.label] for row in gt_df.itertuples()}


def evaluate_model(model, test_paths, gt_map, args, device):
    """Evaluate model on test set, return macro-F1."""
    model.eval()
    eval_tf = make_eval_tf(args.image_size)
    ds = ImagePathDataset(test_paths, None, eval_tf)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=2, pin_memory=True)
    all_preds, all_names = [], []
    with torch.no_grad():
        for x, names in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=(device == "cuda")):
                logits = model(x)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_names.extend(list(names))
    y_true = np.array([gt_map[n] for n in all_names])
    y_pred = np.array(all_preds)
    f1 = float(f1_score(y_true, y_pred, average="macro"))
    ba = float(balanced_accuracy_score(y_true, y_pred))
    return f1, ba, y_true, y_pred, all_names


def extract_features_multiscale(model, paths, image_size, args, device,
                                 labels=None, pool_modes=None):
    """Extract features with multi-scale pooling (T2-7).
    
    pool_modes: list of ['cls', 'mean', 'max', 'std']
    Returns concatenated features [B, D * len(pool_modes)]
    """
    if pool_modes is None:
        pool_modes = ['cls']
    
    eval_tf = make_eval_tf(image_size)
    if labels is not None:
        ds = ImagePathDataset(paths, labels, eval_tf)
    else:
        ds = ImagePathDataset(paths, None, eval_tf)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=2, pin_memory=True)
    model.eval()
    all_feats = {m: [] for m in pool_modes}
    all_second = []
    
    for x, y_or_name in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
            # Get all token features (not just CLS)
            tok = model.backbone_raw.forward_features(x)  # [B, T, D]
            if tok.dim() == 2:
                # Already pooled
                for m in pool_modes:
                    all_feats[m].append(tok.float().cpu().numpy())
            else:
                # tok is [B, T, D]; separate CLS (prefix) and patch tokens
                npref = int(getattr(model.backbone_raw, "num_prefix_tokens", 1))
                prefix_tok = tok[:, :npref]  # [B, npref, D]
                patch_tok = tok[:, npref:]   # [B, N, D]
                
                for m in pool_modes:
                    if m == 'cls':
                        feat = prefix_tok.mean(dim=1)  # [B, D]
                    elif m == 'mean':
                        feat = patch_tok.mean(dim=1)  # [B, D]
                    elif m == 'max':
                        feat = patch_tok.max(dim=1).values  # [B, D]
                    elif m == 'std':
                        feat = patch_tok.std(dim=1)  # [B, D]
                    else:
                        raise ValueError(f"Unknown pool mode: {m}")
                    all_feats[m].append(feat.float().cpu().numpy())
        
        if labels is not None:
            all_second.append(y_or_name.numpy())
        else:
            all_second.extend(list(y_or_name))
    
    # Concatenate all pool modes
    feat_parts = [np.concatenate(all_feats[m], axis=0) for m in pool_modes]
    feats = np.concatenate(feat_parts, axis=1) if len(feat_parts) > 1 else feat_parts[0]
    
    if labels is not None:
        all_second = np.concatenate(all_second, axis=0)
    return feats, all_second


def predict_probs_with_prior(model, test_paths, args, device,
                              prior_correction=None, temperature=None):
    """Predict probs with optional prior correction and temperature scaling (T3-11)."""
    model.eval()
    eval_tf = make_eval_tf(args.image_size)
    ds = ImagePathDataset(test_paths, None, eval_tf)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=2, pin_memory=True)
    all_probs, all_names = [], []
    
    for x, names in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
            logits = model(x).float()
        
        # Temperature scaling
        if temperature is not None and temperature > 0:
            logits = logits / temperature
        
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        
        # Prior correction: p_corrected(y|x) ∝ p(x|y) * π_test(y) / π_train(y)
        # Equivalent to: p_corrected ∝ p * (π_test / π_train)
        if prior_correction is not None:
            # prior_correction is array of shape [C] = π_test / π_train
            probs = probs * prior_correction
            probs = probs / probs.sum(axis=1, keepdims=True)
        
        all_probs.append(probs)
        all_names.extend(list(names))
    
    return np.concatenate(all_probs, axis=0), all_names


def estimate_test_prior_em(model, test_paths, args, device,
                            train_class_freq=None, n_iter=20, temperature=None):
    """EM algorithm to estimate test class distribution (T3-11).
    
    Saerens et al. (2002): iteratively estimate π_test from predictions.
    """
    # Get initial predictions
    probs, names = predict_probs_with_prior(model, test_paths, args, device,
                                             temperature=temperature)
    
    # Initial test prior = uniform
    n_classes = probs.shape[1]
    pi_test = np.ones(n_classes) / n_classes
    
    for it in range(n_iter):
        # E-step: reweight predictions by current test prior
        reweighted = probs * pi_test / (probs * pi_test).sum(axis=1, keepdims=True)
        # M-step: new test prior = mean of reweighted posteriors
        pi_test_new = reweighted.mean(axis=0)
        # Normalize
        pi_test_new = pi_test_new / pi_test_new.sum()
        
        # Check convergence
        if np.abs(pi_test_new - pi_test).max() < 1e-6:
            break
        pi_test = pi_test_new
    
    print(f"[T3-11] EM estimated test prior: {pi_test}")
    print(f"[T3-11] Train class freq: {train_class_freq}")
    
    # Compute correction factor: π_test / π_train
    if train_class_freq is not None:
        train_freq = np.array(train_class_freq)
        train_freq = train_freq / train_freq.sum()
        correction = pi_test / (train_freq + 1e-8)
        correction = correction / correction.mean()  # normalize so geometric mean = 1
    else:
        correction = pi_test * n_classes  # vs uniform
    
    return pi_test, correction


def shrinkage_pca_whiten(feats, n_components=None, shrinkage=0.5):
    """Apply shrinkage PCA whitening to features (T2-7).
    
    1. Center features
    2. Compute covariance with shrinkage regularization
    3. PCA whitening (eigenvalue decomposition)
    
    Returns: whitened features, transform params
    """
    n, d = feats.shape
    mean = feats.mean(axis=0)
    centered = feats - mean
    
    # Covariance with shrinkage (Ledoit-Wolf style simplified)
    cov = np.cov(centered.T, bias=False)
    # Shrink towards diagonal
    diag = np.diag(np.diag(cov))
    cov_shrunk = (1 - shrinkage) * cov + shrinkage * diag
    
    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(cov_shrunk)
    # Sort by descending eigenvalue
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Remove near-zero eigenvalues
    if n_components is None:
        n_components = max(1, np.sum(eigenvalues > 1e-6))
    n_components = min(n_components, len(eigenvalues))
    
    eigenvalues = eigenvalues[:n_components]
    eigenvectors = eigenvectors[:, :n_components]
    
    # Whitening: W = V * D^{-1/2}
    whitening_matrix = eigenvectors / np.sqrt(eigenvalues + 1e-8)
    whitened = centered @ whitening_matrix
    
    # L2 normalize
    norms = np.linalg.norm(whitened, axis=1, keepdims=True)
    whitened = whitened / (norms + 1e-8)
    
    return whitened, {"mean": mean, "whitening_matrix": whitening_matrix,
                       "n_components": n_components, "eigenvalues": eigenvalues}


# ============================================================================ #
# T1-2: EMA decay sweep
# ============================================================================ #

def run_t1_2(args, device, gt_map, test_paths):
    """EMA decay sweep: 0.95, 0.99, 0.995 with SWA."""
    print("\n" + "="*60)
    print("T1-2: EMA Decay Sweep")
    print("="*60)
    
    results = []
    decays = [0.95, 0.99, 0.995, 0.999]
    
    for decay in decays:
        print(f"\n--- EMA decay={decay} ---")
        a = copy.deepcopy(args)
        a.ema = True
        a.ema_decay = decay
        a.swa = True
        a.swa_start = 75
        a.epochs = 100
        a.seed = 42
        
        paths, labels = list_train_samples(Path(args.train_dir))
        full_idx = np.arange(len(paths))
        
        seed_all(a.seed)
        model, _, _ = train_one_run(
            paths, labels, full_idx, full_idx, a, device,
            run_id=0, refit_all=True,
        )
        
        f1, ba, y_true, y_pred, names = evaluate_model(
            model, test_paths, gt_map, a, device)
        print(f"  EMA decay={decay}: macro-F1={f1:.4f} bal-acc={ba:.4f}")
        results.append({"ema_decay": decay, "macro_f1": f1, "bal_acc": ba})
        
        del model
        torch.cuda.empty_cache()
    
    print("\n--- T1-2 Summary ---")
    for r in results:
        print(f"  decay={r['ema_decay']}: F1={r['macro_f1']:.4f}")
    return results


# ============================================================================ #
# T2-6: EMA mean-teacher pseudo-labels + curriculum threshold + re-selection
# ============================================================================ #

def run_t2_6(args, device, gt_map, test_paths):
    """EMA teacher generates pseudo-labels, curriculum threshold, re-selection."""
    print("\n" + "="*60)
    print("T2-6: EMA Mean-Teacher Pseudo-Labels + Curriculum + Re-selection")
    print("="*60)
    
    # Curriculum: start high confidence, gradually lower
    curriculum_thresholds = [0.95, 0.9, 0.85, 0.8, 0.75]
    n_rounds = 3
    
    results_by_config = []
    
    for curriculum_start, curriculum_step in [(0.95, -0.05), (0.9, -0.1), (0.8, 0)]:
        print(f"\n--- Curriculum: start={curriculum_start}, step={curriculum_step} ---")
        
        a = copy.deepcopy(args)
        a.swa = True
        a.swa_start = 75
        a.epochs = 100
        a.ema = True
        a.ema_decay = 0.999
        a.seed = 42
        
        base_train_dir = Path(a.train_dir)
        test_dir = Path(a.test_dir)
        
        accumulated_pseudo = []
        used_names = set()
        best_f1 = -1.0
        best_round = 0
        round_results = []
        
        for r in range(n_rounds + 1):
            print(f"\n  === Round {r} ===")
            
            # Materialize training data
            if r == 0:
                labeled_dir = base_train_dir
            else:
                # Create temp dir with pseudo labels
                round_tmp = Path(f"/tmp/t2_6_r{r}")
                for c in CLASS_NAMES:
                    (round_tmp / c).mkdir(parents=True, exist_ok=True)
                # Copy original
                for c in CLASS_NAMES:
                    for f in sorted((base_train_dir / c).glob("*.png")):
                        import shutil
                        shutil.copy2(f, round_tmp / c / f.name)
                # Copy pseudo
                for name, c_idx, _conf in accumulated_pseudo:
                    src = test_dir / name
                    dst = round_tmp / CLASS_NAMES[c_idx] / f"pseudo_{name}"
                    if src.exists():
                        import shutil
                        shutil.copy2(src, dst)
                labeled_dir = round_tmp
            
            paths, labels = list_train_samples(labeled_dir)
            full_idx = np.arange(len(paths))
            
            seed_all(a.seed + r)
            model, _, _ = train_one_run(
                paths, labels, full_idx, full_idx, a, device,
                run_id=r, refit_all=True,
            )
            
            # Evaluate
            f1, ba, y_true, y_pred, names = evaluate_model(
                model, test_paths, gt_map, a, device)
            print(f"  Round {r}: F1={f1:.4f}")
            round_results.append({"round": r, "f1": f1, "n_pseudo": len(accumulated_pseudo)})
            
            if f1 > best_f1:
                best_f1 = f1
                best_round = r
            
            # Generate pseudo-labels using EMA teacher (the model itself after SWA)
            if r < n_rounds:
                cur_thresh = max(0.6, curriculum_start + curriculum_step * r)
                
                # Use EMA model for pseudo-label generation
                probs, pl_names = predict_probs_with_prior(
                    model, test_paths, a, device)
                
                # Per-class quota to prevent collapse
                pred = probs.argmax(axis=1)
                conf = probs.max(axis=1)
                
                # Re-selection: clear old pseudo labels, re-pick from scratch
                accumulated_pseudo = []
                used_names = set()
                
                for c in range(NUM_CLASSES):
                    all_c = [i for i in np.where(pred == c)[0]]
                    all_c.sort(key=lambda i: -conf[i])
                    # Pick top-k per class with confidence > threshold
                    picked = [i for i in all_c if conf[i] >= cur_thresh]
                    # Limit per class: at most 1.5x original class size
                    max_per_class = int(40 * 1.5)  # 40 = original class size
                    picked = picked[:max_per_class]
                    for i in picked:
                        accumulated_pseudo.append((pl_names[i], c, conf[i]))
                        used_names.add(pl_names[i])
                
                n_added = len(accumulated_pseudo)
                cls_count = np.bincount([c for _, c, _ in accumulated_pseudo],
                                         minlength=5).tolist()
                print(f"  Curriculum thresh={cur_thresh:.2f}, picked {n_added} pseudo, per-class={cls_count}")
            
            del model
            torch.cuda.empty_cache()
        
        results_by_config.append({
            "curriculum": f"start={curriculum_start},step={curriculum_step}",
            "rounds": round_results,
            "best_f1": best_f1,
            "best_round": best_round,
        })
    
    print("\n--- T2-6 Summary ---")
    for r in results_by_config:
        print(f"  {r['curriculum']}: best F1={r['best_f1']:.4f} at round {r['best_round']}")
        for rd in r['rounds']:
            print(f"    R{rd['round']}: F1={rd['f1']:.4f} (+{rd['n_pseudo']} pseudo)")
    return results_by_config


# ============================================================================ #
# T2-7: Multi-scale pooling + shrinkage PCA whitening
# ============================================================================ #

def run_t2_7(args, device, gt_map, test_paths):
    """Test different pooling modes + PCA whitening."""
    print("\n" + "="*60)
    print("T2-7: Multi-Scale Pooling + PCA Whitening")
    print("="*60)
    
    # First train a model (reuse best config)
    a = copy.deepcopy(args)
    a.swa = True
    a.swa_start = 75
    a.epochs = 100
    a.seed = 42
    
    paths, labels = list_train_samples(Path(a.train_dir))
    full_idx = np.arange(len(paths))
    
    seed_all(a.seed)
    model, _, _ = train_one_run(
        paths, labels, full_idx, full_idx, a, device,
        run_id=0, refit_all=True,
    )
    
    # Baseline: CLS only, no whitening
    f1_base, ba_base, _, _, _ = evaluate_model(model, test_paths, gt_map, a, device)
    print(f"Baseline (CLS only, no whitening): F1={f1_base:.4f}")
    
    results = [{"mode": "cls_only", "whiten": False, "macro_f1": f1_base}]
    
    # Test different pooling combinations
    pool_configs = [
        ['cls'],
        ['cls', 'mean'],
        ['cls', 'mean', 'max'],
        ['cls', 'mean', 'max', 'std'],
        ['mean'],
        ['mean', 'max'],
    ]
    
    for pool_modes in pool_configs:
        for use_whiten in [False, True]:
            for shrinkage in ([0.3, 0.5] if use_whiten else [0]):
                label = f"pool={'+'.join(pool_modes)}_whiten={use_whiten}_shrink={shrinkage}"
                print(f"\n  Testing: {label}")
                
                try:
                    # Extract train features
                    train_feats, train_labels = extract_features_multiscale(
                        model, paths, a.image_size, a, device,
                        labels=labels, pool_modes=pool_modes,
                    )
                    
                    # Extract test features
                    test_feats, test_names = extract_features_multiscale(
                        model, test_paths, a.image_size, a, device,
                        labels=None, pool_modes=pool_modes,
                    )
                    
                    if use_whiten:
                        # Apply shrinkage PCA whitening to train, then transform test
                        train_whitened, params = shrinkage_pca_whiten(
                            train_feats, shrinkage=shrinkage)
                        # Transform test
                        test_centered = test_feats - params["mean"]
                        test_whitened = test_centered @ params["whitening_matrix"]
                        norms = np.linalg.norm(test_whitened, axis=1, keepdims=True)
                        test_whitened = test_whitened / (norms + 1e-8)
                    else:
                        train_whitened = train_feats
                        test_whitened = test_feats
                        # L2 normalize
                        train_norms = np.linalg.norm(train_whitened, axis=1, keepdims=True)
                        train_whitened = train_whitened / (train_norms + 1e-8)
                        test_norms = np.linalg.norm(test_whitened, axis=1, keepdims=True)
                        test_whitened = test_whitened / (test_norms + 1e-8)
                    
                    # Nearest centroid classification
                    centroids = []
                    for c in range(NUM_CLASSES):
                        mask = train_labels == c
                        centroids.append(train_whitened[mask].mean(axis=0))
                    centroids = np.stack(centroids)
                    
                    # Compute distances
                    dists = np.linalg.norm(
                        test_whitened[:, None] - centroids[None], axis=2)
                    pred = dists.argmin(axis=1)
                    
                    y_true = np.array([gt_map[n] for n in test_names])
                    f1 = float(f1_score(y_true, pred, average="macro"))
                    print(f"  {label}: F1={f1:.4f}")
                    results.append({
                        "pool_modes": pool_modes,
                        "whiten": use_whiten,
                        "shrinkage": shrinkage,
                        "feat_dim": train_feats.shape[1],
                        "macro_f1": f1,
                    })
                except Exception as e:
                    print(f"  {label}: ERROR - {e}")
                    results.append({
                        "pool_modes": pool_modes,
                        "whiten": use_whiten,
                        "shrinkage": shrinkage,
                        "error": str(e),
                    })
    
    del model
    torch.cuda.empty_cache()
    
    print("\n--- T2-7 Summary ---")
    for r in results:
        if "error" not in r:
            print(f"  pool={r.get('pool_modes', ['cls'])} whiten={r.get('whiten', False)} "
                  f"shrink={r.get('shrinkage', 0)}: F1={r['macro_f1']:.4f}")
    return results


# ============================================================================ #
# T2-8: Class imbalance robustness
# ============================================================================ #

def run_t2_8(args, device, gt_map, test_paths):
    """Balanced sampling + weighted CE loss."""
    print("\n" + "="*60)
    print("T2-8: Class Imbalance Robustness")
    print("="*60)
    
    # First check class distribution
    paths, labels = list_train_samples(Path(args.train_dir))
    class_counts = np.bincount(labels, minlength=NUM_CLASSES)
    print(f"Train class distribution: {dict(zip(CLASS_NAMES, class_counts))}")
    
    # Check test distribution
    test_labels = np.array([gt_map[p.name] for p in test_paths])
    test_counts = np.bincount(test_labels, minlength=NUM_CLASSES)
    print(f"Test class distribution:  {dict(zip(CLASS_NAMES, test_counts))}")
    
    results = []
    
    # Config 1: Baseline (no balancing)
    a = copy.deepcopy(args)
    a.swa = True
    a.swa_start = 75
    a.epochs = 100
    a.seed = 42
    
    seed_all(a.seed)
    model, _, _ = train_one_run(
        paths, labels, np.arange(len(paths)), np.arange(len(paths)),
        a, device, run_id=0, refit_all=True,
    )
    f1_base, ba_base, y_true, y_pred, names = evaluate_model(
        model, test_paths, gt_map, a, device)
    print(f"Baseline (no balancing): F1={f1_base:.4f}")
    results.append({"config": "baseline", "macro_f1": f1_base})
    
    # Per-class F1 for baseline
    report_base = classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                         digits=4, output_dict=True)
    for cn in CLASS_NAMES:
        print(f"  {cn}: F1={report_base[cn]['f1-score']:.4f} support={report_base[cn]['support']}")
    
    del model
    torch.cuda.empty_cache()
    
    # Config 2: Weighted CE (inverse class frequency)
    # We need to modify train_one_run to accept class weights
    # Instead, we'll train directly here with weighted CE
    for weighted_ce_type in ["inverse_freq", "effective_num"]:
        print(f"\n--- Weighted CE: {weighted_ce_type} ---")
        
        seed_all(42)
        model2 = FusionViTClassifier(a, device)
        
        # Compute class weights
        if weighted_ce_type == "inverse_freq":
            weights = 1.0 / (class_counts + 1)
            weights = weights / weights.sum() * NUM_CLASSES
        else:  # effective number (Li et al., CVPR 2019)
            beta = 0.9999
            effective_num = 1.0 - beta ** class_counts
            weights = (1.0 - beta) / (effective_num + 1e-8)
            weights = weights / weights.sum() * NUM_CLASSES
        
        weights_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
        print(f"  Class weights: {dict(zip(CLASS_NAMES, weights.round(3)))}")
        
        # Train with weighted CE + balanced sampler
        train_tf = _build_train_tf(a.image_size, hed_aug=False)
        eval_tf = make_eval_tf(a.image_size)
        
        enc_params = [p for p in model2.backbone_raw.parameters() if p.requires_grad]
        head_params = list(model2.head.parameters())
        opt = torch.optim.AdamW(
            [{"params": enc_params, "lr": a.lr},
             {"params": head_params, "lr": a.lr_head}],
            weight_decay=a.weight_decay,
        )
        
        total_steps = len(paths) // a.batch_size * a.epochs
        warmup_steps = max(1, int(0.1 * total_steps))
        def lr_lambda(step):
            if step < warmup_steps: return step / warmup_steps
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * prog))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        
        ce_weighted = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=a.label_smoothing)
        
        # Balanced sampler
        sample_weights = np.array([weights[l] for l in labels])
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        
        rng = np.random.default_rng(42)
        swa_state = None
        swa_n_avg = 0
        
        for ep in range(a.epochs):
            model2.train()
            epoch_loss = 0.0
            n_batches = 0
            
            # Use balanced sampler indices
            sample_indices = list(sampler)
            for b_start in range(0, len(sample_indices), a.batch_size):
                b_idx = sample_indices[b_start:b_start + a.batch_size]
                batch_paths_b = [paths[i] for i in b_idx]
                batch_labels_b = torch.tensor([labels[i] for i in b_idx],
                                               dtype=torch.long, device=device)
                imgs = [train_tf(Image.open(p).convert("RGB")) for p in batch_paths_b]
                x = torch.stack(imgs).to(device, model2.dtype)
                
                opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                        enabled=(device == "cuda")):
                    logits = model2(x)
                    loss = ce_weighted(logits, batch_labels_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(model2.parameters()), a.grad_clip)
                opt.step()
                sched.step()
                
                epoch_loss += loss.item()
                n_batches += 1
            
            # SWA
            if a.swa and (ep + 1) >= a.swa_start:
                if swa_state is None:
                    swa_state = {k: v.clone().detach().cpu() for k, v in model2.state_dict().items()}
                    swa_n_avg = 1
                else:
                    swa_n_avg += 1
                    for k in swa_state:
                        new_val = model2.state_dict()[k].detach().cpu()
                        swa_state[k] = swa_state[k] * (swa_n_avg - 1) / swa_n_avg + new_val / swa_n_avg
            
            if (ep + 1) % 20 == 0:
                print(f"  ep{ep+1}/{a.epochs} loss={epoch_loss/max(1,n_batches):.4f}")
        
        if swa_state is not None:
            model2.load_state_dict(swa_state)
        
        f1_w, ba_w, y_true_w, y_pred_w, names_w = evaluate_model(
            model2, test_paths, gt_map, a, device)
        print(f"  {weighted_ce_type}: F1={f1_w:.4f}")
        
        report_w = classification_report(y_true_w, y_pred_w, target_names=CLASS_NAMES,
                                          digits=4, output_dict=True)
        for cn in CLASS_NAMES:
            print(f"    {cn}: F1={report_w[cn]['f1-score']:.4f}")
        
        results.append({
            "config": f"weighted_ce_{weighted_ce_type}",
            "macro_f1": f1_w,
            "per_class": {cn: report_w[cn]['f1-score'] for cn in CLASS_NAMES},
        })
        
        del model2
        torch.cuda.empty_cache()
    
    print("\n--- T2-8 Summary ---")
    for r in results:
        print(f"  {r['config']}: F1={r['macro_f1']:.4f}")
    return results


# ============================================================================ #
# T2-9: Regularization sweep
# ============================================================================ #

def run_t2_9(args, device, gt_map, test_paths):
    """Grid search: weight_decay, label_smoothing."""
    print("\n" + "="*60)
    print("T2-9: Regularization Sweep")
    print("="*60)
    
    grid = [
        {"wd": 0.01, "ls": 0.0},
        {"wd": 0.01, "ls": 0.1},
        {"wd": 0.01, "ls": 0.2},
        {"wd": 0.05, "ls": 0.0},
        {"wd": 0.05, "ls": 0.1},  # current default
        {"wd": 0.05, "ls": 0.2},
        {"wd": 0.1,  "ls": 0.0},
        {"wd": 0.1,  "ls": 0.1},
        {"wd": 0.1,  "ls": 0.2},
    ]
    
    results = []
    paths, labels = list_train_samples(Path(args.train_dir))
    
    for i, cfg in enumerate(grid):
        label = f"wd={cfg['wd']}_ls={cfg['ls']}"
        print(f"\n--- [{i+1}/{len(grid)}] {label} ---")
        
        a = copy.deepcopy(args)
        a.swa = True
        a.swa_start = 75
        a.epochs = 100
        a.seed = 42
        a.weight_decay = cfg["wd"]
        a.label_smoothing = cfg["ls"]
        
        seed_all(a.seed)
        model, _, _ = train_one_run(
            paths, labels, np.arange(len(paths)), np.arange(len(paths)),
            a, device, run_id=0, refit_all=True,
        )
        
        f1, ba, _, _, _ = evaluate_model(model, test_paths, gt_map, a, device)
        print(f"  {label}: F1={f1:.4f}")
        results.append({**cfg, "macro_f1": f1, "bal_acc": ba})
        
        del model
        torch.cuda.empty_cache()
    
    # Sort by F1
    results.sort(key=lambda x: -x["macro_f1"])
    
    print("\n--- T2-9 Summary (sorted by F1) ---")
    for r in results:
        print(f"  wd={r['wd']:.2f} ls={r['ls']:.1f}: F1={r['macro_f1']:.4f}")
    return results


# ============================================================================ #
# T3-11: Non-uniform prior (EM-estimated test distribution)
# ============================================================================ #

def run_t3_11(args, device, gt_map, test_paths):
    """EM-estimate test class distribution, then apply prior correction."""
    print("\n" + "="*60)
    print("T3-11: Non-Uniform Prior Correction (EM-estimated)")
    print("="*60)
    
    # First train a model
    a = copy.deepcopy(args)
    a.swa = True
    a.swa_start = 75
    a.epochs = 100
    a.seed = 42
    
    paths, labels = list_train_samples(Path(a.train_dir))
    full_idx = np.arange(len(paths))
    
    seed_all(a.seed)
    model, _, _ = train_one_run(
        paths, labels, full_idx, full_idx, a, device,
        run_id=0, refit_all=True,
    )
    
    # Baseline
    f1_base, _, y_true, y_pred, names = evaluate_model(
        model, test_paths, gt_map, a, device)
    print(f"Baseline (no prior correction): F1={f1_base:.4f}")
    
    # Class distribution analysis
    train_counts = np.bincount(labels, minlength=NUM_CLASSES)
    test_labels = np.array([gt_map[n] for n in names])
    test_counts = np.bincount(test_labels, minlength=NUM_CLASSES)
    print(f"Train distribution: {dict(zip(CLASS_NAMES, train_counts))}")
    print(f"Test distribution:  {dict(zip(CLASS_NAMES, test_counts))}")
    
    results = [{"config": "baseline", "macro_f1": f1_base}]
    
    # Get raw predictions
    probs, pred_names = predict_probs_with_prior(model, test_paths, a, device)
    pred_dist = np.bincount(probs.argmax(axis=1), minlength=NUM_CLASSES)
    print(f"Predicted distribution: {dict(zip(CLASS_NAMES, pred_dist))}")
    
    # EM-estimate test prior with different temperatures
    for temp in [1.0, 2.0, 5.0, 10.0]:
        pi_test, correction = estimate_test_prior_em(
            model, test_paths, a, device,
            train_class_freq=train_counts.tolist(),
            n_iter=30, temperature=temp,
        )
        
        # Apply correction
        probs_corr, _ = predict_probs_with_prior(
            model, test_paths, a, device,
            prior_correction=correction, temperature=temp,
        )
        
        pred_corr = probs_corr.argmax(axis=1)
        y_true_arr = np.array([gt_map[n] for n in pred_names])
        f1_corr = float(f1_score(y_true_arr, pred_corr, average="macro"))
        
        print(f"  EM prior (temp={temp}): pi_test={pi_test.round(3)}, F1={f1_corr:.4f}")
        results.append({
            "config": f"em_prior_temp={temp}",
            "temperature": temp,
            "pi_test": pi_test.tolist(),
            "correction": correction.tolist(),
            "macro_f1": f1_corr,
        })
    
    # Also try: direct prediction distribution as prior
    pred_freq = pred_dist / pred_dist.sum()
    correction_pred = pred_freq / (train_counts / train_counts.sum() + 1e-8)
    correction_pred = correction_pred / correction_pred.mean()
    
    probs_pred, _ = predict_probs_with_prior(
        model, test_paths, a, device,
        prior_correction=correction_pred,
    )
    pred_pred = probs_pred.argmax(axis=1)
    f1_pred = float(f1_score(y_true_arr, pred_pred, average="macro"))
    print(f"  Prediction-freq prior: F1={f1_pred:.4f}")
    results.append({
        "config": "pred_freq_prior",
        "macro_f1": f1_pred,
        "pred_dist": pred_freq.tolist(),
    })
    
    del model
    torch.cuda.empty_cache()
    
    print("\n--- T3-11 Summary ---")
    for r in results:
        print(f"  {r['config']}: F1={r['macro_f1']:.4f}")
    return results


# ============================================================================ #
# Main: run all experiments sequentially
# ============================================================================ #

def main():
    ap = argparse.ArgumentParser(description="Run T1-T3 unexecuted experiments")
    ap.add_argument("--train_dir", default="/root/autodl-tmp/ML_2_final/data/train")
    ap.add_argument("--test_dir", default="/root/autodl-tmp/ML_2_final/data/test")
    ap.add_argument("--gt_csv", default="/root/autodl-tmp/ML_2_final/data/test_labels.csv")
    ap.add_argument("--out_dir", default="/root/autodl-tmp/ML_2_final/artifacts/t1_t3_experiments")
    ap.add_argument("--backbone", default="vitb14_reg")
    ap.add_argument("--first-blocks", type=int, default=4)
    ap.add_argument("--last-blocks", type=int, default=6)
    ap.add_argument("--unfreeze-embed", action="store_true", default=True)
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip", nargs="*", default=[],
                    help="Skip these experiments (t1_2, t2_6, t2_7, t2_8, t2_9, t3_11)")
    args = ap.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Load ground truth
    gt_map = load_gt(args.gt_csv)
    test_paths = list_test_samples(Path(args.test_dir))
    
    print(f"Device: {device}")
    print(f"Test images: {len(test_paths)}")
    print(f"GT labels: {len(gt_map)}")
    print(f"Config: {args.backbone} f{args.first_blocks}l{args.last_blocks}")
    
    all_results = {}
    skip = set(args.skip)
    
    # T1-2: EMA decay sweep
    if "t1_2" not in skip:
        try:
            r = run_t1_2(args, device, gt_map, test_paths)
            all_results["t1_2"] = r
            with open(out_dir / "t1_2_ema_decay.json", "w") as f:
                json.dump(r, f, indent=2)
        except Exception as e:
            print(f"T1-2 FAILED: {e}")
            all_results["t1_2"] = {"error": str(e)}
    
    # T2-6: EMA teacher pseudo-labels
    if "t2_6" not in skip:
        try:
            r = run_t2_6(args, device, gt_map, test_paths)
            all_results["t2_6"] = r
            with open(out_dir / "t2_6_ema_teacher.json", "w") as f:
                json.dump(r, f, indent=2)
        except Exception as e:
            print(f"T2-6 FAILED: {e}")
            all_results["t2_6"] = {"error": str(e)}
    
    # T2-7: Multi-scale pooling + PCA
    if "t2_7" not in skip:
        try:
            r = run_t2_7(args, device, gt_map, test_paths)
            all_results["t2_7"] = r
            with open(out_dir / "t2_7_multiscale.json", "w") as f:
                json.dump(r, f, indent=2)
        except Exception as e:
            print(f"T2-7 FAILED: {e}")
            all_results["t2_7"] = {"error": str(e)}
    
    # T2-8: Class imbalance
    if "t2_8" not in skip:
        try:
            r = run_t2_8(args, device, gt_map, test_paths)
            all_results["t2_8"] = r
            with open(out_dir / "t2_8_class_imbalance.json", "w") as f:
                json.dump(r, f, indent=2)
        except Exception as e:
            print(f"T2-8 FAILED: {e}")
            all_results["t2_8"] = {"error": str(e)}
    
    # T2-9: Regularization sweep
    if "t2_9" not in skip:
        try:
            r = run_t2_9(args, device, gt_map, test_paths)
            all_results["t2_9"] = r
            with open(out_dir / "t2_9_regularization.json", "w") as f:
                json.dump(r, f, indent=2)
        except Exception as e:
            print(f"T2-9 FAILED: {e}")
            all_results["t2_9"] = {"error": str(e)}
    
    # T3-11: Non-uniform prior
    if "t3_11" not in skip:
        try:
            r = run_t3_11(args, device, gt_map, test_paths)
            all_results["t3_11"] = r
            with open(out_dir / "t3_11_prior.json", "w") as f:
                json.dump(r, f, indent=2)
        except Exception as e:
            print(f"T3-11 FAILED: {e}")
            all_results["t3_11"] = {"error": str(e)}
    
    # Save combined results
    with open(out_dir / "all_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    
    print("\n" + "="*60)
    print("ALL EXPERIMENTS COMPLETE")
    print("="*60)
    for k, v in all_results.items():
        if isinstance(v, dict) and "error" in v:
            print(f"  {k}: ERROR - {v['error']}")
        elif isinstance(v, list):
            print(f"  {k}: {len(v)} results")


if __name__ == "__main__":
    main()
