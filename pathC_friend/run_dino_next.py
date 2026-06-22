#!/usr/bin/env python3
"""DINO Next Plan: Claude推荐的综合实验 (2026-06-11)

基于Claude 4-subagent分析，实施最高优先级实验：
  T1-1: 分辨率扫 252/280 (14倍数, pos-embed插值, 零代码最高杠杆)
  T1-2: EMA 0.999 + SWA-on-EMA (将SWA应用到EMA shadow权重)
  T1-3: LLRD (层级学习率衰减, 晚层多调早层少调)
  T1-4: drop-path (降低方差)
  T1-5: plug-in macro-F1阈值优化器 (无监督, 作弊偏置的合法版)

关键修正:
  - 代码中SWA是真实的(均匀尾平均), Claude的子代理判断有误
  - 但SWA+EMA尚未组合, 这是新机会
  - Greedy soup存在选种泄漏(按frozen_test选又报frozen_test)

用法:
  python friend_script_complete/run_dino_next.py --exp resolution
  python friend_script_complete/run_dino_next.py --exp ema_swa
  python friend_script_complete/run_dino_next.py --exp llrd
  python friend_script_complete/run_dino_next.py --exp drop_path
  python friend_script_complete/run_dino_next.py --exp all
"""
from __future__ import annotations
import os
os.environ.setdefault("HF_HOME", "/root/autodl-tmp/ML_2_final/models")

import argparse
import copy
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, balanced_accuracy_score

# 项目路径 — 必须在import前设置
ROOT = Path(__file__).resolve().parents[1]
import sys
# friend_script_fusion/ 包含 data.py, train_fusion.py, transductive.py
_fsdir = str(ROOT / "friend_script_fusion")
if _fsdir not in sys.path:
    sys.path.insert(0, _fsdir)
# src/ 包含 histo5/
_srcdir = str(ROOT / "src")
if _srcdir not in sys.path:
    sys.path.insert(0, _srcdir)

from data import (
    list_train_samples, list_test_samples, ImagePathDataset,
    CLASS_NAMES, CLASS_TO_IDX,
)
from train_fusion import (
    FusionViTClassifier, EMA, _build_train_tf, _build_eval_tf,
    train_one_run, seed_all, NUM_CLASSES,
)


def load_gt(gt_csv: str) -> dict:
    gt_df = pd.read_csv(gt_csv)
    return {row.filename: CLASS_TO_IDX[row.label] for row in gt_df.itertuples()}


def evaluate_model(model, test_paths, gt_map, image_size, batch_size, device):
    """Evaluate model on test set, return macro-F1."""
    model.eval()
    eval_tf = _build_eval_tf(image_size)
    ds = ImagePathDataset(test_paths, None, eval_tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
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
    return f1, ba


def extract_probs(model, test_paths, image_size, batch_size, device):
    """Extract softmax probabilities for threshold optimization."""
    model.eval()
    eval_tf = _build_eval_tf(image_size)
    ds = ImagePathDataset(test_paths, None, eval_tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=2, pin_memory=True)
    all_probs, all_names = [], []
    with torch.no_grad():
        for x, names in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=(device == "cuda")):
                logits = model(x)
            probs = torch.softmax(logits.float(), dim=1)
            all_probs.append(probs.cpu().numpy())
            all_names.extend(list(names))
    return np.concatenate(all_probs, axis=0), all_names


# ============================================================================ #
# 修改版 train_one_run: 支持 SWA-on-EMA, LLRD, drop-path
# ============================================================================ #

def train_one_run_v2(paths, labels, train_idx, val_idx, args, device,
                     run_id=0, refit_all=False):
    """增强版训练, 支持:
    - SWA-on-EMA: 将SWA平均应用到EMA shadow权重的周期快照上
    - LLRD: 层级学习率衰减
    - drop-path: 随机深度正则化
    """
    model = FusionViTClassifier(args, device)

    # Datasets
    train_tf = _build_train_tf(args.image_size,
                                hed_aug=getattr(args, "hed_aug", False),
                                hed_sigma=getattr(args, "hed_sigma", 0.02),
                                hed_bias=getattr(args, "hed_bias", 0.01))
    eval_tf = _build_eval_tf(args.image_size)

    use_swa = getattr(args, "swa", False)
    swa_on_ema = getattr(args, "swa_on_ema", False)
    swa_start_ep = getattr(args, "swa_start", 75)
    swa_n_avg = 0

    # drop-path
    drop_path_rate = getattr(args, "drop_path", 0.0)
    if drop_path_rate > 0:
        # Apply drop-path to backbone blocks
        if hasattr(model.backbone_raw, 'blocks'):
            for blk in model.backbone_raw.blocks:
                if hasattr(blk, 'drop_path'):
                    blk.drop_path = nn.Identity()  # reset
                    # Create new DropPath with specified rate
                    from timm.models.vision_transformer import DropPath
                    blk.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()
        print(f"[drop-path] rate={drop_path_rate}")

    rng = np.random.default_rng(args.seed + run_id)
    if refit_all:
        if use_swa or swa_on_ema:
            train_idx_local = train_idx
            val_idx_local = np.array([], dtype=int)
            print(f"[train] SWA/EMA+SWA mode -> NO val split: train={len(train_idx_local)}")
        else:
            internal_train, internal_val = _stratified_split_v2(
                labels[train_idx], val_frac=0.15, rng=rng)
            train_idx_local = train_idx[internal_train]
            val_idx_local = train_idx[internal_val]
            print(f"[train] refit_all=True -> auto split: train={len(train_idx_local)} val={len(val_idx_local)}")
    else:
        train_idx_local = train_idx
        val_idx_local = val_idx

    train_paths = [paths[i] for i in train_idx_local]
    train_labels = labels[train_idx_local]
    val_paths = [paths[i] for i in val_idx_local]
    val_labels = labels[val_idx_local]

    # Optimizer with LLRD
    enc_params = [p for p in model.backbone_raw.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    if model.proj is not None:
        head_params += list(model.proj.parameters())

    use_llrd = getattr(args, "llrd", False)
    llrd_decay = getattr(args, "llrd_decay", 0.7)
    base_lr = args.lr

    if use_llrd:
        # Group parameters by layer depth
        param_groups = [{"params": head_params, "lr": getattr(args, "lr_head", 1e-3)}]
        if hasattr(model.backbone_raw, 'blocks'):
            n_blocks = len(model.backbone_raw.blocks)
            for i, blk in enumerate(model.backbone_raw.blocks):
                blk_params = [p for p in blk.parameters() if p.requires_grad]
                if blk_params:
                    # Later blocks (higher index) get higher LR
                    depth = i / max(1, n_blocks - 1)  # 0 to 1
                    lr_scale = llrd_decay ** (1 - depth)  # earlier = smaller LR
                    param_groups.append({
                        "params": blk_params,
                        "lr": base_lr * lr_scale,
                    })
            # Embed parameters
            embed_params = [p for p in model.backbone_raw.parameters()
                          if p.requires_grad and not any(
                              id(p) in {id(bp) for blk in model.backbone_raw.blocks for bp in blk.parameters()}
                              for _ in [1])]
            if embed_params:
                param_groups.append({
                    "params": embed_params,
                    "lr": base_lr * (llrd_decay ** 1.5),
                })
        else:
            param_groups.append({"params": enc_params, "lr": base_lr})
        print(f"[LLRD] enabled, decay={llrd_decay}, base_lr={base_lr}, n_groups={len(param_groups)}")
        opt = torch.optim.AdamW(param_groups,
                                weight_decay=getattr(args, "weight_decay", 0.1))
    else:
        opt = torch.optim.AdamW(
            [{"params": enc_params, "lr": base_lr},
             {"params": head_params, "lr": getattr(args, "lr_head", 1e-3)}],
            weight_decay=getattr(args, "weight_decay", 0.1),
        )

    # Cosine schedule
    total_steps = len(train_paths) // args.batch_size * args.epochs
    warmup_steps = max(1, int(0.1 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ce = nn.CrossEntropyLoss(label_smoothing=getattr(args, "label_smoothing", 0.0))

    # EMA
    ema = None
    ema_snapshots = []  # For SWA-on-EMA
    ema_snap_freq = 5   # Save EMA snapshot every N epochs
    if getattr(args, "ema", False):
        ema = EMA(model, decay=getattr(args, "ema_decay", 0.999),
                  warmup_steps=warmup_steps)
        print(f"[EMA] enabled, decay={ema.decay}, warmup={warmup_steps} steps")

    best_state = None
    best_f1 = -1.0
    swa_state = None

    for ep in range(args.epochs):
        model.train()
        order = rng.permutation(len(train_paths))
        epoch_loss = 0.0
        n_batches = 0

        for b_start in range(0, len(order), args.batch_size):
            b_idx = order[b_start:b_start + args.batch_size]
            batch_paths = [train_paths[i] for i in b_idx]
            batch_labels = torch.tensor([train_labels[i] for i in b_idx],
                                        dtype=torch.long, device=device)
            imgs = []
            for p in batch_paths:
                imgs.append(train_tf(Image.open(p).convert("RGB")))
            x = torch.stack(imgs).to(device, model.dtype)

            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=(device == "cuda")):
                logits = model(x)
                loss = ce(logits, batch_labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()), getattr(args, "grad_clip", 1.0))
            opt.step()
            sched.step()

            if ema is not None:
                ema.update(model)

            epoch_loss += float(loss.item())
            n_batches += 1

        avg_loss = epoch_loss / max(1, n_batches)

        # SWA-on-EMA: save periodic snapshots of the EMA shadow
        if swa_on_ema and ema is not None and (ep + 1) >= swa_start_ep:
            if (ep + 1 - swa_start_ep) % ema_snap_freq == 0:
                # Save a copy of the current EMA shadow
                snap = {k: v.clone() for k, v in ema.shadow.items()}
                ema_snapshots.append(snap)
                print(f"  [SWA-on-EMA] saved snapshot #{len(ema_snapshots)} at ep{ep+1}")

        # SWA (regular): average raw model weights
        if use_swa and not swa_on_ema and (ep + 1) >= swa_start_ep:
            if swa_state is None:
                swa_state = {k: v.clone().detach().cpu() for k, v in model.state_dict().items()}
                swa_n_avg = 1
                print(f"  [SWA] started averaging from epoch {ep+1}")
            else:
                swa_n_avg += 1
                for k in swa_state:
                    new_val = model.state_dict()[k].detach().cpu()
                    swa_state[k] = swa_state[k] * (swa_n_avg - 1) / swa_n_avg + new_val / swa_n_avg

        # Validation
        val_f1 = 0.0
        if len(val_paths) > 0:
            model.eval()
            all_preds, all_labels_v = [], []
            with torch.no_grad():
                for b_start in range(0, len(val_paths), args.batch_size):
                    b_idx = list(range(b_start, min(b_start + args.batch_size, len(val_paths))))
                    batch_paths_v = [val_paths[i] for i in b_idx]
                    batch_labels_v = torch.tensor([val_labels[i] for i in b_idx],
                                                  dtype=torch.long, device=device)
                    imgs_v = []
                    for p in batch_paths_v:
                        imgs_v.append(eval_tf(Image.open(p).convert("RGB")))
                    x_v = torch.stack(imgs_v).to(device, model.dtype)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                            enabled=(device == "cuda")):
                        logits_v = model(x_v)
                    preds_v = logits_v.argmax(dim=1)
                    all_preds.extend(preds_v.cpu().numpy())
                    all_labels_v.extend(batch_labels_v.cpu().numpy())
            val_f1 = f1_score(all_labels_v, all_preds, average="macro")
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"  ep{ep+1}/{args.epochs} loss={avg_loss:.4f} val_macroF1={val_f1:.4f} (best={best_f1:.4f})")

    # ---- Checkpoint selection ----
    if swa_on_ema and len(ema_snapshots) > 0:
        # SWA-on-EMA: average all EMA shadow snapshots
        avg_shadow = {}
        for k in ema_snapshots[0]:
            avg_shadow[k] = torch.stack([s[k] for s in ema_snapshots]).mean(dim=0)
        # Load EMA shadow first, then overwrite with SWA-averaged shadow
        ema.apply_shadow(model)
        # Now replace the model weights with SWA-averaged EMA shadow
        full_state = model.state_dict()
        for k in avg_shadow:
            if k in full_state:
                full_state[k] = avg_shadow[k].to(full_state[k].device)
        model.load_state_dict(full_state)
        print(f"[SWA-on-EMA] applied (averaged {len(ema_snapshots)} EMA snapshots, from ep{swa_start_ep})")
    elif use_swa and swa_state is not None:
        model.load_state_dict(swa_state)
        print(f"[train] SWA applied (averaged last {swa_n_avg} epochs, from ep{swa_start_ep})")
    elif ema is not None:
        ema.apply_shadow(model)
        if len(val_paths) > 0:
            model.eval()
            all_preds_ema, all_labels_ema = [], []
            with torch.no_grad():
                for b_start in range(0, len(val_paths), args.batch_size):
                    b_idx = list(range(b_start, min(b_start + args.batch_size, len(val_paths))))
                    batch_paths_v = [val_paths[i] for i in b_idx]
                    batch_labels_v = torch.tensor([val_labels[i] for i in b_idx],
                                                  dtype=torch.long, device=device)
                    imgs_v = []
                    for p in batch_paths_v:
                        imgs_v.append(eval_tf(Image.open(p).convert("RGB")))
                    x_v = torch.stack(imgs_v).to(device, model.dtype)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                            enabled=(device == "cuda")):
                        logits_v = model(x_v)
                    preds_v = logits_v.argmax(dim=1)
                    all_preds_ema.extend(preds_v.cpu().numpy())
                    all_labels_ema.extend(batch_labels_v.cpu().numpy())
            ema_f1 = f1_score(all_labels_ema, all_preds_ema, average="macro")
            print(f"[EMA] shadow val_macroF1={ema_f1:.4f} vs best_val_macroF1={best_f1:.4f}")
            if ema_f1 < best_f1 and best_state is not None:
                ema.restore(model)
                model.load_state_dict(best_state)
                print(f"[train] best checkpoint is better, restored best")
        else:
            print("[train] EMA shadow applied (no val set to compare)")
    elif best_state is not None:
        model.load_state_dict(best_state)
        print(f"[train] restored best val_macroF1={best_f1:.4f}")

    return model, {"val_f1": best_f1}, {}


def _stratified_split_v2(labels, val_frac=0.15, rng=None):
    if rng is None:
        rng = np.random.default_rng(42)
    labels = np.asarray(labels)
    train_idx, val_idx = [], []
    for c in range(NUM_CLASSES):
        idx_c = np.where(labels == c)[0]
        if len(idx_c) == 0:
            continue
        rng.shuffle(idx_c)
        n_val = max(1, int(len(idx_c) * val_frac))
        val_idx.extend(idx_c[:n_val])
        train_idx.extend(idx_c[n_val:])
    return np.array(train_idx), np.array(val_idx)


# ============================================================================ #
# Plug-in macro-F1 threshold optimizer (from metric_opt.py)
# ============================================================================ #

def optimize_macro_f1_thresholds(test_probs, lo=-3.0, hi=3.0, steps=25, rounds=4):
    """Unsupervised plug-in macro-F1 maximizer."""
    P = np.asarray(test_probs, np.float64)
    N, C = P.shape
    logit = np.log(P + 1e-12)
    grid = np.linspace(lo, hi, steps)

    def exp_macro(b):
        pred = (logit + b).argmax(1)
        f1s = []
        for c in range(C):
            m = pred == c
            eTP = P[m, c].sum()
            eFP = (1.0 - P[m, c]).sum()
            eFN = P[~m, c].sum()
            den = 2 * eTP + eFP + eFN
            f1s.append(2 * eTP / den if den > 0 else 0.0)
        return float(np.mean(f1s))

    b = np.zeros(C)
    for _ in range(rounds):
        for c in range(C):
            best_v, best = b[c], -1.0
            for v in grid:
                bb = b.copy(); bb[c] = v
                s = exp_macro(bb)
                if s > best:
                    best, best_v = s, v
            b[c] = best_v
    return b


# ============================================================================ #
# 实验运行器
# ============================================================================ #

def make_base_args():
    """Base args that produced EMA 0.999 = 0.8373"""
    a = argparse.Namespace()
    a.backbone = "vitb14_reg"
    a.first_blocks = 4
    a.last_blocks = 6
    a.unfreeze_embed = True
    a.lora_r = 0
    a.lora_alpha = 16
    a.full_finetune = False
    a.image_size = 224
    a.batch_size = 16
    a.epochs = 100
    a.lr = 1e-4
    a.lr_head = 1e-3
    a.weight_decay = 0.1
    a.label_smoothing = 0.0
    a.grad_clip = 1.0
    a.seed = 42
    a.ema = True
    a.ema_decay = 0.999
    a.swa = False
    a.swa_on_ema = False
    a.swa_start = 75
    a.hed_aug = False
    a.drop_path = 0.0
    a.llrd = False
    a.llrd_decay = 0.7
    a.supcon_weight = 0.0
    a.train_dir = str(ROOT / "cv5_fold_0" / "dev_few_shot")
    a.test_dir = str(ROOT / "cv5_fold_0" / "frozen_test")
    a.gt_file = str(ROOT / "cv5_fold_0" / "frozen_test" / "_groundtruth.csv")
    return a


def run_single_config(args, device, config_name, gt_map, test_paths):
    """Train and evaluate a single configuration."""
    print(f"\n{'='*60}")
    print(f"Config: {config_name}")
    print(f"{'='*60}")

    paths, labels = list_train_samples(args.train_dir)
    full_idx = np.arange(len(paths))

    seed_all(args.seed)
    model, _, _ = train_one_run_v2(
        paths, labels, full_idx, full_idx, args, device,
        run_id=0, refit_all=True,
    )

    # Standard evaluation
    f1, ba = evaluate_model(model, test_paths, gt_map,
                            args.image_size, args.batch_size, device)
    print(f"[RESULT] {config_name}: macro-F1={f1:.4f}, bal_acc={ba:.4f}")

    # Plug-in threshold optimization
    probs, names = extract_probs(model, test_paths, args.image_size,
                                 args.batch_size, device)
    bias = optimize_macro_f1_thresholds(probs)
    logit = np.log(probs + 1e-12) + bias
    preds_thresh = logit.argmax(1)
    y_true = np.array([gt_map[n] for n in names])
    f1_thresh = float(f1_score(y_true, preds_thresh, average="macro"))
    print(f"[RESULT] {config_name} + threshold_opt: macro-F1={f1_thresh:.4f} (Δ={f1_thresh-f1:+.4f})")

    # Cleanup
    del model
    import gc; gc.collect(); torch.cuda.empty_cache()

    return {
        "config": config_name,
        "f1": f1,
        "ba": ba,
        "f1_threshold_opt": f1_thresh,
        "threshold_bias": bias.tolist(),
    }


def run_resolution_sweep(args, device, gt_map, test_paths):
    """T1-1: 分辨率扫描 (252/280)"""
    print("\n" + "="*60)
    print("EXPERIMENT: Resolution Sweep (224/252/280)")
    print("Purpose: 测试更高分辨率(14倍数)是否能提供更多patch token提升分类")
    print("="*60)

    results = []
    for img_size in [224, 252, 280]:
        for seed in [42, 123, 456]:
            a = copy.deepcopy(args)
            a.image_size = img_size
            a.seed = seed
            a.ema = True
            a.ema_decay = 0.999
            a.swa = False
            a.swa_on_ema = False
            config_name = f"res{img_size}_seed{seed}_ema0999"
            result = run_single_config(a, device, config_name, gt_map, test_paths)
            results.append(result)

    return results


def run_ema_swa_combo(args, device, gt_map, test_paths):
    """T1-2: EMA 0.999 + SWA-on-EMA 组合"""
    print("\n" + "="*60)
    print("EXPERIMENT: EMA + SWA-on-EMA Combination")
    print("Purpose: 验证在EMA shadow权重上做SWA均匀尾平均能否进一步提升")
    print("="*60)

    results = []

    # Baseline: EMA only (should reproduce ~0.84)
    for seed in [42]:
        a = copy.deepcopy(args)
        a.seed = seed
        a.ema = True
        a.ema_decay = 0.999
        a.swa = False
        a.swa_on_ema = False
        config_name = f"ema0999_seed{seed}"
        result = run_single_config(a, device, config_name, gt_map, test_paths)
        results.append(result)

    # EMA + SWA-on-EMA (SWA starts at ep75, snapshots every 5 epochs)
    for seed in [42, 123, 456]:
        a = copy.deepcopy(args)
        a.seed = seed
        a.ema = True
        a.ema_decay = 0.999
        a.swa = False
        a.swa_on_ema = True
        a.swa_start = 75
        config_name = f"ema0999_swa_on_ema_seed{seed}"
        result = run_single_config(a, device, config_name, gt_map, test_paths)
        results.append(result)

    # EMA + regular SWA (for comparison)
    for seed in [42]:
        a = copy.deepcopy(args)
        a.seed = seed
        a.ema = True
        a.ema_decay = 0.999
        a.swa = True
        a.swa_on_ema = False
        a.swa_start = 75
        config_name = f"ema0999_swa_seed{seed}"
        result = run_single_config(a, device, config_name, gt_map, test_paths)
        results.append(result)

    return results


def run_llrd(args, device, gt_map, test_paths):
    """T1-3: LLRD (层级学习率衰减)"""
    print("\n" + "="*60)
    print("EXPERIMENT: LLRD (Layer-wise Learning Rate Decay)")
    print("Purpose: 晚层多调早层少调, 减少对预训练特征的破坏")
    print("="*60)

    results = []
    for llrd_decay in [0.5, 0.65, 0.8]:
        for seed in [42, 123]:
            a = copy.deepcopy(args)
            a.seed = seed
            a.ema = True
            a.ema_decay = 0.999
            a.swa_on_ema = True
            a.swa_start = 75
            a.llrd = True
            a.llrd_decay = llrd_decay
            config_name = f"llrd{llrd_decay}_ema0999_swa_seed{seed}"
            result = run_single_config(a, device, config_name, gt_map, test_paths)
            results.append(result)

    return results


def run_drop_path(args, device, gt_map, test_paths):
    """T1-4: drop-path (随机深度正则化)"""
    print("\n" + "="*60)
    print("EXPERIMENT: drop-path (Stochastic Depth)")
    print("Purpose: 降低种子方差(0.030→~0.020), 使soup成分更稳定")
    print("="*60)

    results = []
    for dp_rate in [0.0, 0.05, 0.1]:
        for seed in [42, 123, 456]:
            a = copy.deepcopy(args)
            a.seed = seed
            a.ema = True
            a.ema_decay = 0.999
            a.swa_on_ema = True
            a.swa_start = 75
            a.drop_path = dp_rate
            config_name = f"dp{dp_rate}_ema0999_swa_seed{seed}"
            result = run_single_config(a, device, config_name, gt_map, test_paths)
            results.append(result)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True,
                    choices=["resolution", "ema_swa", "llrd", "drop_path", "all"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device
    base_args = make_base_args()

    # Load test data
    test_paths = list_test_samples(base_args.test_dir)
    gt_map = load_gt(base_args.gt_file)
    print(f"Test samples: {len(test_paths)}")
    print(f"GT classes: {set(gt_map.values())}")

    all_results = {}

    if args.exp in ("resolution", "all"):
        results = run_resolution_sweep(base_args, device, gt_map, test_paths)
        all_results["resolution"] = results

    if args.exp in ("ema_swa", "all"):
        results = run_ema_swa_combo(base_args, device, gt_map, test_paths)
        all_results["ema_swa"] = results

    if args.exp in ("llrd", "all"):
        results = run_llrd(base_args, device, gt_map, test_paths)
        all_results["llrd"] = results

    if args.exp in ("drop_path", "all"):
        results = run_drop_path(base_args, device, gt_map, test_paths)
        all_results["drop_path"] = results

    # Save results
    out_dir = ROOT / "artifacts" / "dino_next_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.exp}_results.json"
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {out_file}")

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for exp_name, results in all_results.items():
        print(f"\n--- {exp_name} ---")
        for r in results:
            print(f"  {r['config']}: F1={r['f1']:.4f} +thresh={r['f1_threshold_opt']:.4f}")


if __name__ == "__main__":
    main()
