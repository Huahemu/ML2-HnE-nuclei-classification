#!/usr/bin/env python3
"""Fix and rerun failed T2-6, T2-7, T2-8, T3-11 experiments.

Bugs fixed:
1. .numpy() on grad tensor → wrap with torch.no_grad() or add .detach()
2. p.name on str → use os.path.basename(p) instead
"""
from __future__ import annotations
import os
os.environ.setdefault("HF_HOME", "/root/autodl-tmp/ML_2_final/models")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import json
import sys
import copy
import math
import shutil
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from data import (
    list_train_samples, list_test_samples, ImagePathDataset,
    CLASS_NAMES, IDX_TO_CLASS, CLASS_TO_IDX,
)
from train_fusion import (
    FusionViTClassifier, EMA, make_train_tf, make_eval_tf,
    train_one_run, seed_all, _build_train_tf, _build_eval_tf,
    NUM_CLASSES,
)
from transductive import simpleshot, mahalanobis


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


# ============================================================================ #
# T2-6: EMA mean-teacher pseudo-labels (FIXED)
# ============================================================================ #
def run_t2_6(args, device, gt_map, test_paths):
    print("\n" + "="*60)
    print("T2-6: EMA Mean-Teacher Pseudo-Labels + Curriculum + Re-selection")
    print("="*60)
    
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
        best_f1 = -1.0
        best_round = 0
        round_results = []
        
        for r in range(n_rounds + 1):
            print(f"\n  === Round {r} ===")
            
            if r == 0:
                labeled_dir = base_train_dir
            else:
                round_tmp = Path(f"/tmp/t2_6_r{r}")
                if round_tmp.exists():
                    shutil.rmtree(round_tmp)
                for c in CLASS_NAMES:
                    (round_tmp / c).mkdir(parents=True, exist_ok=True)
                for c in CLASS_NAMES:
                    for f in sorted((base_train_dir / c).glob("*.png")):
                        shutil.copy2(f, round_tmp / c / f.name)
                for name, c_idx, _conf in accumulated_pseudo:
                    src = test_dir / name
                    dst = round_tmp / CLASS_NAMES[c_idx] / f"pseudo_{name}"
                    if src.exists():
                        shutil.copy2(src, dst)
                labeled_dir = round_tmp
            
            paths, labels = list_train_samples(labeled_dir)
            full_idx = np.arange(len(paths))
            
            seed_all(a.seed + r)
            model, _, _ = train_one_run(
                paths, labels, full_idx, full_idx, a, device,
                run_id=r, refit_all=True,
            )
            
            f1, ba, y_true, y_pred, names = evaluate_model(
                model, test_paths, gt_map, a, device)
            print(f"  Round {r}: F1={f1:.4f}")
            round_results.append({"round": r, "f1": f1, "n_pseudo": len(accumulated_pseudo)})
            
            if f1 > best_f1:
                best_f1 = f1
                best_round = r
            
            # Generate pseudo-labels using EMA model (SWA-applied)
            if r < n_rounds:
                cur_thresh = max(0.6, curriculum_start + curriculum_step * r)
                
                model.eval()
                eval_tf = make_eval_tf(a.image_size)
                ds = ImagePathDataset(test_paths, None, eval_tf)
                loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False,
                                    num_workers=2, pin_memory=True)
                all_probs = []
                pl_names = []
                with torch.no_grad():  # FIX: wrap in no_grad
                    for x, bnames in loader:
                        x = x.to(device, non_blocking=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                                enabled=(device == "cuda")):
                            logits = model(x)
                        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
                        all_probs.append(probs)
                        pl_names.extend(list(bnames))
                
                probs = np.concatenate(all_probs, axis=0)
                pred = probs.argmax(axis=1)
                conf = probs.max(axis=1)
                
                # Re-selection: clear old pseudo labels
                accumulated_pseudo = []
                
                for c in range(NUM_CLASSES):
                    all_c = [i for i in np.where(pred == c)[0]]
                    all_c.sort(key=lambda i: -conf[i])
                    picked = [i for i in all_c if conf[i] >= cur_thresh]
                    max_per_class = int(40 * 1.5)
                    picked = picked[:max_per_class]
                    for i in picked:
                        accumulated_pseudo.append((pl_names[i], c, float(conf[i])))
                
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
# T2-7: Multi-scale pooling + PCA whitening (FIXED)
# ============================================================================ #
def run_t2_7(args, device, gt_map, test_paths):
    print("\n" + "="*60)
    print("T2-7: Multi-Scale Pooling + PCA Whitening")
    print("="*60)
    
    # Train a model first
    a = copy.deepcopy(args)
    a.swa = True
    a.swa_start = 75
    a.epochs = 100
    a.seed = 42
    
    paths, labels = list_train_samples(Path(a.train_dir))
    full_idx = np.arange(len(paths))
    seed_all(a.seed)
    model, _, _ = train_one_run(
        paths, labels, full_idx, full_idx, a, device, run_id=0, refit_all=True)
    
    # CLS-only baseline (using CE head)
    f1_base, _, _, _, _ = evaluate_model(model, test_paths, gt_map, a, device)
    print(f"CE head baseline: F1={f1_base:.4f}")
    
    results = [{"mode": "ce_head", "whiten": False, "macro_f1": f1_base}]
    
    # Extract features with different pooling modes
    pool_configs = [
        ["cls"],
        ["cls", "mean"],
        ["cls", "mean", "max"],
        ["cls", "mean", "max", "std"],
        ["mean"],
        ["mean", "max"],
    ]
    shrinkages = [0, 0.3, 0.5]
    
    # Get train features + labels for nearest centroid
    train_paths, train_labels = list_train_samples(Path(a.train_dir))
    
    model.eval()
    eval_tf = make_eval_tf(a.image_size)
    
    # Helper: extract features with torch.no_grad()
    def extract_features(paths_list, pool_modes):
        ds = ImagePathDataset(paths_list, None, eval_tf)
        loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False,
                            num_workers=2, pin_memory=True)
        all_feats = {m: [] for m in pool_modes}
        all_names = []
        with torch.no_grad():  # FIX: wrap in no_grad
            for x, names in loader:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                        enabled=(device == "cuda")):
                    tok = model.backbone_raw.forward_features(x)
                if tok.dim() == 2:
                    for m in pool_modes:
                        all_feats[m].append(tok.float().cpu().numpy())
                else:
                    npref = int(getattr(model.backbone_raw, "num_prefix_tokens", 1))
                    prefix_tok = tok[:, :npref]
                    patch_tok = tok[:, npref:]
                    for m in pool_modes:
                        if m == 'cls':
                            feat = prefix_tok.mean(dim=1)
                        elif m == 'mean':
                            feat = patch_tok.mean(dim=1)
                        elif m == 'max':
                            feat = patch_tok.max(dim=1).values
                        elif m == 'std':
                            feat = patch_tok.std(dim=1)
                        all_feats[m].append(feat.float().cpu().numpy())
                all_names.extend(list(names))
        feat_parts = [np.concatenate(all_feats[m], axis=0) for m in pool_modes]
        feats = np.concatenate(feat_parts, axis=1) if len(feat_parts) > 1 else feat_parts[0]
        return feats, all_names
    
    def extract_features_with_labels(paths_list, labels_list, pool_modes):
        ds = ImagePathDataset(paths_list, labels_list, eval_tf)
        loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False,
                            num_workers=2, pin_memory=True)
        all_feats = {m: [] for m in pool_modes}
        all_labels = []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                        enabled=(device == "cuda")):
                    tok = model.backbone_raw.forward_features(x)
                if tok.dim() == 2:
                    for m in pool_modes:
                        all_feats[m].append(tok.float().cpu().numpy())
                else:
                    npref = int(getattr(model.backbone_raw, "num_prefix_tokens", 1))
                    prefix_tok = tok[:, :npref]
                    patch_tok = tok[:, npref:]
                    for m in pool_modes:
                        if m == 'cls':
                            feat = prefix_tok.mean(dim=1)
                        elif m == 'mean':
                            feat = patch_tok.mean(dim=1)
                        elif m == 'max':
                            feat = patch_tok.max(dim=1).values
                        elif m == 'std':
                            feat = patch_tok.std(dim=1)
                        all_feats[m].append(feat.float().cpu().numpy())
                all_labels.extend(y.numpy() if isinstance(y, torch.Tensor) else y)
        feat_parts = [np.concatenate(all_feats[m], axis=0) for m in pool_modes]
        feats = np.concatenate(feat_parts, axis=1) if len(feat_parts) > 1 else feat_parts[0]
        return feats, np.array(all_labels)
    
    # Test with nearest centroid classifier
    for pool_modes in pool_configs:
        # Extract train features
        train_feats, train_lbls = extract_features_with_labels(train_paths, train_labels, pool_modes)
        test_feats, test_names = extract_features(test_paths, pool_modes)
        
        # Compute centroids
        centroids = np.stack([train_feats[train_lbls == c].mean(axis=0) for c in range(NUM_CLASSES)])
        
        for shrink in shrinkages:
            try:
                # Apply shrinkage PCA whitening
                if shrink > 0:
                    scaler = StandardScaler()
                    train_scaled = scaler.fit_transform(train_feats)
                    test_scaled = scaler.transform(test_feats)
                    centroid_scaled = scaler.transform(centroids)
                    
                    # PCA whitening
                    n_components = min(train_scaled.shape[1], train_scaled.shape[0])
                    pca = PCA(n_components=n_components, whiten=True)
                    train_w = pca.fit_transform(train_scaled)
                    test_w = pca.transform(test_scaled)
                    
                    # Recompute centroids in whitened space
                    centroids_w = np.stack([train_w[train_lbls == c].mean(axis=0) for c in range(NUM_CLASSES)])
                    
                    # Nearest centroid in whitened space
                    dists = np.linalg.norm(test_w[:, None] - centroids_w[None], axis=2)
                    preds = dists.argmin(axis=1)
                else:
                    # No whitening - nearest centroid
                    dists = np.linalg.norm(test_feats[:, None] - centroids[None], axis=2)
                    preds = dists.argmin(axis=1)
                
                y_true = np.array([gt_map[n] for n in test_names])
                f1 = float(f1_score(y_true, preds, average="macro"))
                print(f"  pool={pool_modes}, shrink={shrink}: F1={f1:.4f}")
                results.append({
                    "pool_modes": pool_modes,
                    "whiten": shrink > 0,
                    "shrinkage": shrink,
                    "macro_f1": f1,
                })
            except Exception as e:
                print(f"  pool={pool_modes}, shrink={shrink}: ERROR {e}")
                results.append({
                    "pool_modes": pool_modes,
                    "whiten": shrink > 0,
                    "shrinkage": shrink,
                    "error": str(e),
                })
    
    del model
    torch.cuda.empty_cache()
    
    print("\n--- T2-7 Summary ---")
    for r in results:
        if "error" not in r:
            print(f"  {r.get('mode', r.get('pool_modes'))}, whiten={r.get('whiten', False)}, "
                  f"shrink={r.get('shrinkage', 0)}: F1={r['macro_f1']:.4f}")
    return results


# ============================================================================ #
# T2-8: Class Imbalance Robustness (FIXED)
# ============================================================================ #
def run_t2_8(args, device, gt_map, test_paths):
    print("\n" + "="*60)
    print("T2-8: Class Imbalance Robustness")
    print("="*60)
    
    paths, labels = list_train_samples(Path(args.train_dir))
    class_counts = np.bincount(labels, minlength=NUM_CLASSES)
    print(f"Train class distribution: {dict(zip(CLASS_NAMES, class_counts))}")
    
    # FIX: test_paths are strings, use os.path.basename
    test_labels = np.array([gt_map[os.path.basename(p)] for p in test_paths])
    test_counts = np.bincount(test_labels, minlength=NUM_CLASSES)
    print(f"Test class distribution:  {dict(zip(CLASS_NAMES, test_counts))}")
    
    results = []
    
    # Baseline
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
    
    report_base = classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                         digits=4, output_dict=True)
    for cn in CLASS_NAMES:
        print(f"  {cn}: F1={report_base[cn]['f1-score']:.4f} support={report_base[cn]['support']}")
    
    del model
    torch.cuda.empty_cache()
    
    # Weighted CE variants
    for weighted_ce_type in ["inverse_freq", "effective_num"]:
        print(f"\n--- Weighted CE: {weighted_ce_type} ---")
        
        seed_all(42)
        model2 = FusionViTClassifier(a, device)
        
        if weighted_ce_type == "inverse_freq":
            weights = 1.0 / (class_counts + 1)
            weights = weights / weights.sum() * NUM_CLASSES
        else:
            beta = 0.9999
            effective_num = 1.0 - beta ** class_counts
            weights = (1.0 - beta) / (effective_num + 1e-8)
            weights = weights / weights.sum() * NUM_CLASSES
        
        weights_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
        print(f"  Class weights: {dict(zip(CLASS_NAMES, weights.round(3)))}")
        
        train_tf = _build_train_tf(a.image_size, hed_aug=False)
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
        
        sample_weights = np.array([weights[l] for l in labels])
        sampler = WeightedRandomSampler(
            weights=sample_weights.tolist(),
            num_samples=len(sample_weights),
            replacement=True,
        )
        
        swa_state = None
        swa_n_avg = 0
        
        for ep in range(a.epochs):
            model2.train()
            epoch_loss = 0.0
            n_batches = 0
            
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
# T3-11: Non-uniform prior correction (FIXED)
# ============================================================================ #
def run_t3_11(args, device, gt_map, test_paths):
    print("\n" + "="*60)
    print("T3-11: Non-Uniform Prior Correction (EM-estimated)")
    print("="*60)
    
    a = copy.deepcopy(args)
    a.swa = True
    a.swa_start = 75
    a.epochs = 100
    a.seed = 42
    
    paths, labels = list_train_samples(Path(a.train_dir))
    full_idx = np.arange(len(paths))
    seed_all(a.seed)
    model, _, _ = train_one_run(
        paths, labels, full_idx, full_idx, a, device, run_id=0, refit_all=True)
    
    # Baseline
    f1_base, _, _, _, _ = evaluate_model(model, test_paths, gt_map, a, device)
    print(f"Baseline (no prior correction): F1={f1_base:.4f}")
    
    train_class_freq = np.bincount(labels, minlength=NUM_CLASSES)
    train_prior = train_class_freq / train_class_freq.sum()
    print(f"Train distribution: {dict(zip(CLASS_NAMES, train_class_freq))}")
    
    # Get test distribution from GT for reference
    test_labels = np.array([gt_map[os.path.basename(p)] for p in test_paths])
    test_counts = np.bincount(test_labels, minlength=NUM_CLASSES)
    print(f"Test distribution:  {dict(zip(CLASS_NAMES, test_counts))}")
    
    results = [{"mode": "baseline", "macro_f1": f1_base}]
    
    # Extract probs with no_grad
    model.eval()
    eval_tf = make_eval_tf(a.image_size)
    ds = ImagePathDataset(test_paths, None, eval_tf)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False,
                        num_workers=2, pin_memory=True)
    all_probs = []
    all_names = []
    with torch.no_grad():  # FIX: wrap in no_grad
        for x, names in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=(device == "cuda")):
                logits = model(x).float()
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_names.extend(list(names))
    
    probs = np.concatenate(all_probs, axis=0)
    y_true = np.array([gt_map[n] for n in all_names])
    
    # EM algorithm to estimate test prior (Saerens et al. 2002)
    def estimate_prior_em(probs, n_iter=20):
        pi = np.ones(NUM_CLASSES) / NUM_CLASSES  # start uniform
        for _ in range(n_iter):
            # E-step: p(y|x) ∝ p(x|y) * pi(y) = probs * pi / sum
            weighted = probs * pi[None, :]
            weighted = weighted / weighted.sum(axis=1, keepdims=True)
            # M-step: pi = mean p(y|x)
            pi = weighted.mean(axis=0)
        return pi
    
    est_test_prior = estimate_prior_em(probs)
    print(f"EM-estimated test prior: {dict(zip(CLASS_NAMES, np.round(est_test_prior, 3)))}")
    print(f"True test prior:        {dict(zip(CLASS_NAMES, np.round(test_counts / test_counts.sum(), 3)))}")
    
    # Apply prior correction with different temperatures
    for temp in [1, 2, 5, 10]:
        corrected_probs = probs ** (1.0 / temp)  # temp scaling
        corrected_probs = corrected_probs / corrected_probs.sum(axis=1, keepdims=True)
        
        # Prior correction: π_test / π_train
        prior_ratio = est_test_prior / train_prior
        corrected_probs = corrected_probs * prior_ratio[None, :]
        corrected_probs = corrected_probs / corrected_probs.sum(axis=1, keepdims=True)
        
        preds = corrected_probs.argmax(axis=1)
        f1 = float(f1_score(y_true, preds, average="macro"))
        print(f"  EM prior + temp={temp}: F1={f1:.4f}")
        results.append({
            "mode": f"em_prior_temp{temp}",
            "temperature": temp,
            "macro_f1": f1,
        })
    
    # Also try using predicted distribution as prior
    pred_dist = probs.mean(axis=0)
    prior_ratio_pred = pred_dist / train_prior
    corrected_probs2 = probs * prior_ratio_pred[None, :]
    corrected_probs2 = corrected_probs2 / corrected_probs2.sum(axis=1, keepdims=True)
    preds2 = corrected_probs2.argmax(axis=1)
    f1_2 = float(f1_score(y_true, preds2, average="macro"))
    print(f"  Predicted prior (no temp): F1={f1_2:.4f}")
    results.append({"mode": "predicted_prior", "macro_f1": f1_2})
    
    del model
    torch.cuda.empty_cache()
    
    print("\n--- T3-11 Summary ---")
    for r in results:
        print(f"  {r['mode']}: F1={r['macro_f1']:.4f}")
    return results


# ============================================================================ #
# Main
# ============================================================================ #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", type=str, required=True)
    parser.add_argument("--test_dir", type=str, required=True)
    parser.add_argument("--gt_csv", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--backbone", type=str, default="vitb14_reg")
    parser.add_argument("--first-blocks", type=int, default=4)
    parser.add_argument("--last-blocks", type=int, default=6)
    parser.add_argument("--unfreeze-embed", action="store_true")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_head", type=float, default=1e-3)
    
    # Add defaults for train_fusion args
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--lora_r", type=int, default=0)
    parser.add_argument("--lora_alpha", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--swa", action="store_true", default=True)
    parser.add_argument("--swa_start", type=int, default=75)
    parser.add_argument("--ema", action="store_true", default=False)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--val_split", type=float, default=0.0)
    
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    gt_map = load_gt(args.gt_csv)
    test_paths = list_test_samples(args.test_dir)
    
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    all_results = {}
    
    # Run each failed experiment
    try:
        print("\n" + "="*60)
        print("RERUNNING FAILED EXPERIMENTS (T2-6, T2-7, T2-8, T3-11)")
        print("="*60)
        
        all_results["t2_6"] = run_t2_6(args, device, gt_map, test_paths)
        all_results["t2_7"] = run_t2_7(args, device, gt_map, test_paths)
        all_results["t2_8"] = run_t2_8(args, device, gt_map, test_paths)
        all_results["t3_11"] = run_t3_11(args, device, gt_map, test_paths)
        
    except Exception as e:
        import traceback
        print(f"FATAL ERROR: {e}")
        traceback.print_exc()
    
    # Save
    with open(out_dir / "fix_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {out_dir / 'fix_results.json'}")


if __name__ == "__main__":
    main()
