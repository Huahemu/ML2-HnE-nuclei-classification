"""Fusion training module: your reg4 DINOv2 backbone + friend's self-training framework.

Replaces ``train_lora.py`` with your proven block-unfreeze / composable-LoRA
recipe (reg4 ViT-B), while keeping the interface compatible with
``self_train.py``.

Supported backbones (timm, cached on remote server):
  * vits14_reg  -> vit_small_patch14_reg4_dinov2.lvd142m  (384-d)
  * vitb14_reg  -> vit_base_patch14_reg4_dinov2.lvd142m   (768-d)

Supported strategies:
  * block-unfreeze (first-K + last-K + embed)
  * LoRA only
  * composable LoRA + block-unfreeze (your best recipe)

Adds EMA (exponential moving average) on top of your training logic.
TTA is **removed** (project constraint).
"""
from __future__ import annotations

import os
# Point HF cache to your project's models/ dir where reg4 ViT-B is cached
os.environ.setdefault("HF_HOME", "/root/autodl-tmp/ML_2_final/models")

import argparse
import copy
import math
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

# --------------------------------------------------------------------------- #
# Constants (match friend data.py)
# --------------------------------------------------------------------------- #
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
NUM_CLASSES = 5

# --------------------------------------------------------------------------- #
# Block list discovery (from your vlm_runtime.py)
# --------------------------------------------------------------------------- #
def _find_block_list(module):
    """Return the largest nn.ModuleList or nn.Sequential inside module."""
    best, best_len = None, -1
    for _, sub in module.named_modules():
        if isinstance(sub, (nn.ModuleList, nn.Sequential)) and len(sub) > best_len:
            best, best_len = sub, len(sub)
    return best


# --------------------------------------------------------------------------- #
# Unfreeze / LoRA helpers (from your mllm_07_encoder_finetune.py)
# --------------------------------------------------------------------------- #
def _setup_unfreeze(tower, first_k, last_k, embed):
    for p in tower.parameters():
        p.requires_grad_(False)
    blocks = _find_block_list(tower)
    nblk = len(blocks) if blocks is not None else 0
    if blocks is not None:
        idxs = set(range(min(first_k, nblk)))
        idxs |= set(range(max(0, nblk - last_k), nblk))
        for i in idxs:
            for p in blocks[i].parameters():
                p.requires_grad_(True)
    if embed:
        in_block = set()
        if blocks is not None:
            for blk in blocks:
                for p in blk.parameters():
                    in_block.add(id(p))
        for p in tower.parameters():
            if id(p) not in in_block:
                p.requires_grad_(True)
    n = sum(p.numel() for p in tower.parameters() if p.requires_grad)
    return n, nblk


def _apply_lora(tower, lora_r, lora_alpha):
    from peft import LoraConfig, get_peft_model
    for p in tower.parameters():
        p.requires_grad_(False)
    targets = ["qkv", "proj", "fc1", "fc2"]
    cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05,
                     bias="none", target_modules=targets)
    get_peft_model(tower, cfg)
    n = sum(p.numel() for p in tower.parameters() if p.requires_grad)
    blocks = _find_block_list(tower)
    return n, (len(blocks) if blocks is not None else 0)


def _setup_strategy(tower, first_k, last_k, embed, lora_r, lora_alpha):
    """Composable: LoRA + block-unfreeze are additive."""
    if lora_r and lora_r > 0:
        n_lora, nblk = _apply_lora(tower, lora_r, lora_alpha)
        if first_k > 0 or last_k > 0 or embed:
            blocks = _find_block_list(tower)
            nblk2 = len(blocks) if blocks is not None else 0
            if blocks is not None:
                idxs = set(range(min(first_k, nblk2)))
                idxs |= set(range(max(0, nblk2 - last_k), nblk2))
                for i in idxs:
                    for p in blocks[i].parameters():
                        p.requires_grad_(True)
            if embed:
                in_block = set()
                if blocks is not None:
                    for blk in blocks:
                        for p in blk.parameters():
                            in_block.add(id(p))
                for p in tower.parameters():
                    if id(p) not in in_block:
                        p.requires_grad_(True)
            n = sum(p.numel() for p in tower.parameters() if p.requires_grad)
            return n, nblk2
        return n_lora, nblk
    return _setup_unfreeze(tower, first_k, last_k, embed)


# --------------------------------------------------------------------------- #
# EMA (from friend complete train_lora.py)
# --------------------------------------------------------------------------- #
class EMA:
    """Exponential moving average with optional warmup ramp."""

    def __init__(self, model, decay=0.999, warmup_steps=0):
        self.decay = decay
        self.warmup_steps = warmup_steps
        self.step_count = 0
        self.shadow = {}
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model):
        self.step_count += 1
        # ramp decay from 0 to target over warmup
        if self.warmup_steps > 0 and self.step_count <= self.warmup_steps:
            effective = self.decay * (self.step_count / self.warmup_steps)
        else:
            effective = self.decay
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name].mul_(effective).add_(param.data, alpha=1 - effective)

    def apply_shadow(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])


# --------------------------------------------------------------------------- #
# Transforms (match your project's proven recipe; NO TTA)
# --------------------------------------------------------------------------- #
def _build_train_tf(image_size: int, hed_aug: bool = False,
                    hed_sigma: float = 0.02, hed_bias: float = 0.01):
    """Training transform: YOUR proven light recipe (90° discrete rotations + flips).
    This matches the augmentation that produced 0.6993 on your main project."""
    ops = [
        T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.5),
        T.RandomChoice([
            T.RandomRotation((0, 0)),
            T.RandomRotation((90, 90)),
            T.RandomRotation((180, 180)),
            T.RandomRotation((270, 270)),
        ]),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    if hed_aug:
        # Insert HED jitter before ToTensor
        ops = ops[:-2] + [HEDColorJitter(sigma=hed_sigma, bias=hed_bias, p=0.8)] + ops[-2:]
    return T.Compose(ops)


def _build_eval_tf(image_size: int):
    """Eval transform: deterministic, NO TTA, NO CenterCrop (32→224 already exact)."""
    return T.Compose([
        T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# --------------------------------------------------------------------------- #
# HED Color Jitter (from friend complete stain_aug.py)
# --------------------------------------------------------------------------- #
class HEDColorJitter:
    def __init__(self, sigma=0.02, bias=0.01, p=0.5):
        self.sigma = sigma
        self.bias = bias
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        from PIL import Image
        import numpy as np
        im = np.array(img).astype(np.float32) / 255.0
        # RGB -> HED (simplified, using the matrix from stain_aug.py)
        # Actually use the standard Ruifrok-Johnston matrix
        rgb_to_hed = np.array([
            [0.650, 0.072, 0.268],
            [0.704, 0.990, 0.570],
            [0.286, 0.105, 0.778]
        ])
        hed = np.dot(-np.log10(im + 1e-6), np.linalg.inv(rgb_to_hed).T)
        # perturb
        for i in range(3):
            hed[:, :, i] *= (1 + np.random.normal(0, self.sigma))
            hed[:, :, i] += np.random.normal(0, self.bias)
        # back to RGB
        rgb = 10 ** (-np.dot(hed, rgb_to_hed.T))
        rgb = np.clip(rgb, 0, 1)
        return Image.fromarray((rgb * 255).astype(np.uint8))


# --------------------------------------------------------------------------- #
# Model wrapper (compatible with self_train.py)
# --------------------------------------------------------------------------- #
class FusionViTClassifier(nn.Module):
    """Wrapper that self_train.py expects:
       - model.backbone(x) -> [B, D] features
       - model(x)          -> [B, C] logits
    """

    def __init__(self, args, device):
        super().__init__()
        import timm

        # Map backbone id to timm model name
        BACKBONE_MAP = {
            "vits14_reg": "vit_small_patch14_reg4_dinov2.lvd142m",
            "vitb14_reg": "vit_base_patch14_reg4_dinov2.lvd142m",
            "vitl14_reg": "vit_large_patch14_reg4_dinov2.lvd142m",
            # legacy non-reg (friend's original)
            "vits14": "vit_small_patch14_dinov2.lvd142m",
            "vitb14": "vit_base_patch14_dinov2.lvd142m",
            "vitl14": "vit_large_patch14_dinov2.lvd142m",
        }
        model_name = BACKBONE_MAP.get(args.backbone, args.backbone)

        self.backbone_raw = timm.create_model(
            model_name, pretrained=True, num_classes=0,
            img_size=args.image_size,
        )
        self.backbone_raw = self.backbone_raw.to(device)
        self.dtype = next(self.backbone_raw.parameters()).dtype
        self.device = device

        # Strategy
        first_k = 9999 if getattr(args, "full_finetune", False) else getattr(args, "first_blocks", 0)
        last_k = 9999 if getattr(args, "full_finetune", False) else getattr(args, "last_blocks", 0)
        embed = True if getattr(args, "full_finetune", False) else getattr(args, "unfreeze_embed", False)
        lora_r = getattr(args, "lora_r", 0)
        lora_alpha = getattr(args, "lora_alpha", 16)

        n_trainable, n_blocks = _setup_strategy(
            self.backbone_raw, first_k, last_k, embed, lora_r, lora_alpha,
        )
        print(f"[FusionBackbone] {args.backbone} -> {model_name}")
        print(f"  blocks={n_blocks}  trainable={n_trainable/1e6:.2f}M  "
              f"first={first_k if first_k<9999 else 'ALL'}  last={last_k if last_k<9999 else 'ALL'}  "
              f"embed={embed}  lora_r={lora_r}")

        # Head: pure Linear (matches your mllm_07 proven recipe — no LayerNorm, no dropout)
        dim = self._get_dim()
        self.head = nn.Linear(dim, NUM_CLASSES).to(device)

        # Optional projection head for SupCon (not used in self_train by default)
        self.proj = None
        if getattr(args, "supcon_weight", 0.0) > 0:
            proj_dim = getattr(args, "proj_dim", 128)
            self.proj = nn.Sequential(
                nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, proj_dim),
            ).to(device)

    def _get_dim(self):
        """Infer feature dimension."""
        with torch.no_grad():
            img_size = getattr(self.backbone_raw, 'img_size', None)
            if isinstance(img_size, (tuple, list)):
                h = img_size[0]
            elif isinstance(img_size, int):
                h = img_size
            else:
                h = 224  # fallback
            dummy = torch.zeros(1, 3, h, h, device=self.device, dtype=self.dtype)
            out = self.backbone_raw.forward_features(dummy)
            if out.dim() == 2:
                return out.shape[1]
            return out.shape[2]

    def backbone(self, x):
        """Extract CLS token features [B, D]. Called by self_train.extract_features."""
        with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(self.device == "cuda" and x.is_cuda)):
            tok = self.backbone_raw.forward_features(x)
        if tok.dim() == 2:
            return tok
        # tok is [B, T, D]; T = 1 + N (CLS + patches); reg4 has 5 prefix tokens
        npref = int(getattr(self.backbone_raw, "num_prefix_tokens", 1))
        return tok[:, :npref].mean(dim=1)  # average all prefix tokens

    def forward(self, x):
        """Return logits [B, C]. Called by self_train.predict_probs."""
        feat = self.backbone(x)
        return self.head(feat.float())

    def forward_features(self, x):
        """Return (logits, projection) for SupCon training."""
        feat = self.backbone(x)
        logits = self.head(feat.float())
        if self.proj is not None:
            proj = F.normalize(self.proj(feat.float()), dim=1)
            return logits, proj
        return logits, None


# --------------------------------------------------------------------------- #
# SupCon loss (from friend complete train_lora.py)
# --------------------------------------------------------------------------- #
class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        device = features.device
        features = F.normalize(features, dim=1)
        batch_size = features.shape[0]
        if batch_size < 2:
            return torch.tensor(0.0, device=device)
        # gather mask: same class = 1, different = 0, self = 0
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        # remove self-similarity
        logits_mask = torch.ones_like(mask) - torch.eye(batch_size, device=device)
        mask = mask * logits_mask

        # cosine similarity
        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T), self.temperature)
        # numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)
        # mean of log-likelihood over positives
        mask_sum = mask.sum(1)
        loss = -(mask * log_prob).sum(1)
        loss = torch.where(mask_sum > 0, loss / mask_sum.clamp(min=1), loss * 0)
        return loss.mean()


# --------------------------------------------------------------------------- #
# Training (compatible with self_train.py's train_one_run interface)
# --------------------------------------------------------------------------- #
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_train_tf(image_size):
    """Build training transform. HED aug enabled via args.hed_aug in caller."""
    # NOTE: caller should set args.hed_aug before calling this.
    # For compatibility we return a basic transform; hed_aug is handled in train_one_run.
    return _build_train_tf(image_size, hed_aug=False)


def make_eval_tf(image_size):
    return _build_eval_tf(image_size)


def _stratified_split(labels, val_frac=0.15, rng=None):
    """Stratified random split: return (train_indices, val_indices)."""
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


def train_one_run(paths, labels, train_idx, val_idx, args, device,
                  run_id=0, refit_all=False):
    """Train one round. Compatible with self_train.py interface.

    When ``refit_all=True`` and ``swa`` is enabled, we train on ALL training
    data (no val split) and use SWA to average the last N epochs for a robust
    final model. This avoids the critical 15% data loss from val splitting.

    When ``refit_all=True`` and ``swa`` is NOT enabled, we hold out a
    stratified 15% val split for early-stopping.

    Returns: (model, val_metrics, train_metrics)
    """
    model = FusionViTClassifier(args, device)

    # Datasets
    train_tf = _build_train_tf(args.image_size,
                               hed_aug=getattr(args, "hed_aug", False),
                               hed_sigma=getattr(args, "hed_sigma", 0.02),
                               hed_bias=getattr(args, "hed_bias", 0.01))
    eval_tf = _build_eval_tf(args.image_size)

    use_swa = getattr(args, "swa", False)
    swa_start_ep = getattr(args, "swa_start", 75)  # start SWA at this epoch
    swa_n_avg = 0  # count of SWA snapshots

    # If refit_all, decide on val split strategy
    rng = np.random.default_rng(args.seed + run_id)
    if refit_all:
        if use_swa:
            # SWA mode: train on ALL data, no val split
            train_idx_local = train_idx
            val_idx_local = np.array([], dtype=int)  # empty val
            print(f"[train] SWA mode -> NO val split: train={len(train_idx_local)} (full data)")
        else:
            # Legacy: hold out 15% for early stopping
            internal_train, internal_val = _stratified_split(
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

    # ---- Drop-path (P0-1: was silently ignored before!) ----
    drop_path_rate = getattr(args, "drop_path", 0.0)
    if drop_path_rate > 0:
        if hasattr(model.backbone_raw, 'blocks'):
            from timm.models.vision_transformer import DropPath as TimmDropPath
            for blk in model.backbone_raw.blocks:
                if hasattr(blk, 'drop_path'):
                    blk.drop_path = TimmDropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()
        print(f"[drop-path] rate={drop_path_rate} (NOW ACTUALLY APPLIED)")

    # ---- Optimizer with LLRD (P0-1: layer-wise lr decay) ----
    enc_params = [p for p in model.backbone_raw.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    if model.proj is not None:
        head_params += list(model.proj.parameters())

    use_llrd = getattr(args, "llrd", False)
    llrd_decay = getattr(args, "llrd_decay", 0.65)
    base_lr = args.lr
    wd = getattr(args, "weight_decay", 0.1)

    if use_llrd:
        # Group parameters by layer depth — later blocks get higher LR
        param_groups = [{"params": head_params, "lr": getattr(args, "lr_head", 1e-3)}]
        if hasattr(model.backbone_raw, 'blocks'):
            n_blocks = len(model.backbone_raw.blocks)
            block_param_ids = set()
            for i, blk in enumerate(model.backbone_raw.blocks):
                blk_params = [p for p in blk.parameters() if p.requires_grad]
                for p in blk_params:
                    block_param_ids.add(id(p))
                if blk_params:
                    depth = i / max(1, n_blocks - 1)  # 0 (earliest) to 1 (latest)
                    lr_scale = llrd_decay ** (1 - depth)  # earlier = smaller LR
                    param_groups.append({
                        "params": blk_params,
                        "lr": base_lr * lr_scale,
                    })
            # Embed/pos-embed params: smallest LR (llrd_decay^1.5)
            embed_params = [p for p in model.backbone_raw.parameters()
                          if p.requires_grad and id(p) not in block_param_ids]
            if embed_params:
                param_groups.append({
                    "params": embed_params,
                    "lr": base_lr * (llrd_decay ** 1.5),
                })
        else:
            param_groups.append({"params": enc_params, "lr": base_lr})
        print(f"[LLRD] enabled, decay={llrd_decay}, base_lr={base_lr}, n_groups={len(param_groups)}")
        for gi, pg in enumerate(param_groups):
            print(f"  group {gi}: lr={pg['lr']:.2e}, n_params={sum(p.numel() for p in pg['params'])}")
        opt = torch.optim.AdamW(param_groups, weight_decay=wd)
    else:
        opt = torch.optim.AdamW(
            [{"params": enc_params, "lr": base_lr},
             {"params": head_params, "lr": getattr(args, "lr_head", 1e-3)}],
            weight_decay=wd,
        )

    # Cosine schedule with linear warmup (P0-1: warmup 10% → 25%)
    total_steps = len(train_paths) // args.batch_size * args.epochs
    warmup_frac = getattr(args, "warmup_frac", 0.25)
    warmup_steps = max(1, int(warmup_frac * total_steps))

    # P1-4: True SWA uses constant LR in the tail (not cosine→0)
    use_swa_constant_tail = getattr(args, "swa_constant_tail", False)
    swa_tail_start_frac = getattr(args, "swa_tail_start_frac", 0.75)  # start constant LR at 75%

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        if use_swa_constant_tail and prog >= swa_tail_start_frac:
            # Freeze LR at the value at swa_tail_start_frac for SWA diversity
            tail_val = 0.5 * (1.0 + math.cos(math.pi * swa_tail_start_frac))
            return tail_val
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ce = nn.CrossEntropyLoss(label_smoothing=getattr(args, "label_smoothing", 0.0))
    supcon = SupConLoss(temperature=getattr(args, "supcon_temp", 0.07)) if model.proj is not None else None
    supcon_w = getattr(args, "supcon_weight", 0.0)

    # EMA
    ema = None
    if getattr(args, "ema", False):
        ema = EMA(model, decay=getattr(args, "ema_decay", 0.999),
                  warmup_steps=warmup_steps)
        print(f"[EMA] enabled, decay={ema.decay}, warmup={warmup_steps} steps")

    best_state = None
    best_f1 = -1.0
    swa_state = None  # SWA averaged weights
    collapse_restarts = 0  # P0-1: track collapse restarts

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
                out = model.forward_features(x)
                if isinstance(out, tuple):
                    logits, proj = out
                else:
                    logits = out
                    proj = None
                loss = ce(logits, batch_labels)
                if supcon is not None and proj is not None and supcon_w > 0:
                    loss = loss + supcon_w * supcon(proj, batch_labels)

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

        # SWA: average weights starting from swa_start_ep
        if use_swa and (ep + 1) >= swa_start_ep:
            if swa_state is None:
                swa_state = {k: v.clone().detach().cpu() for k, v in model.state_dict().items()}
                swa_n_avg = 1
                print(f"  [SWA] started averaging from epoch {ep+1}")
            else:
                swa_n_avg += 1
                # Running average on CPU to avoid device mismatch
                for k in swa_state:
                    new_val = model.state_dict()[k].detach().cpu()
                    swa_state[k] = swa_state[k] * (swa_n_avg - 1) / swa_n_avg + new_val / swa_n_avg

        # Validation: compute macro-F1 (matches your project metric)
        val_f1 = 0.0
        if len(val_paths) > 0:
            model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for b_start in range(0, len(val_paths), args.batch_size):
                    b_idx = list(range(b_start, min(b_start + args.batch_size, len(val_paths))))
                    batch_paths = [val_paths[i] for i in b_idx]
                    batch_labels = torch.tensor([val_labels[i] for i in b_idx],
                                                dtype=torch.long, device=device)
                    imgs = []
                    for p in batch_paths:
                        imgs.append(eval_tf(Image.open(p).convert("RGB")))
                    x = torch.stack(imgs).to(device, model.dtype)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                            enabled=(device == "cuda")):
                        logits = model(x)
                    preds = logits.argmax(dim=1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(batch_labels.cpu().numpy())
            from sklearn.metrics import f1_score
            val_f1 = f1_score(all_labels, all_preds, average="macro")
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"  ep{ep+1}/{args.epochs} loss={avg_loss:.4f} val_macroF1={val_f1:.4f} (best={best_f1:.4f})")

        # P0-1: Collapse detection and restart
        # If training loss explodes (>5x initial) or val_f1 near chance (<0.25) at 30%+ progress,
        # reinitialize the model head and restart optimizer
        collapse_detect = getattr(args, "collapse_detect", True)
        if collapse_detect and ep > 0 and (ep + 1) >= int(0.3 * args.epochs):
            is_collapsed = False
            if len(val_paths) > 0 and val_f1 < 0.25:
                is_collapsed = True
                print(f"  [COLLAPSE] val_f1={val_f1:.4f} < 0.25 at ep{ep+1}, reinitializing head!")
            if avg_loss > 5.0 and ep < int(0.5 * args.epochs):
                is_collapsed = True
                print(f"  [COLLAPSE] loss={avg_loss:.4f} > 5.0 at ep{ep+1}, reinitializing head!")
            if is_collapsed and collapse_restarts < 2:
                # Reinitialize head only, keep backbone
                nn.init.xavier_uniform_(model.head.weight)
                nn.init.zeros_(model.head.bias)
                # Reset optimizer state for head
                opt = torch.optim.AdamW(
                    [{"params": enc_params, "lr": base_lr},
                     {"params": head_params, "lr": getattr(args, "lr_head", 1e-3)}],
                    weight_decay=wd,
                )
                sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
                if ema is not None:
                    ema = EMA(model, decay=ema.decay, warmup_steps=warmup_steps)
                collapse_restarts += 1
                print(f"  [COLLAPSE] restart #{collapse_restarts}")

    # ---- Checkpoint selection ----
    if use_swa and swa_state is not None:
        # SWA mode: use SWA-averaged weights (trained on full data, no val needed)
        model.load_state_dict(swa_state)
        print(f"[train] SWA applied (averaged last {swa_n_avg} epochs, from ep{swa_start_ep})")
        if ema is not None:
            # Also compute EMA shadow, then compare SWA vs EMA on training loss
            # In no-val mode, we prefer SWA (averages over more epochs)
            print(f"[train] SWA takes priority over EMA in no-val mode")
    elif ema is not None:
        # Evaluate EMA shadow on validation set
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
            from sklearn.metrics import f1_score
            ema_f1 = f1_score(all_labels_ema, all_preds_ema, average="macro")
            print(f"[EMA] EMA shadow val_macroF1={ema_f1:.4f} vs best_val_macroF1={best_f1:.4f}")
            if ema_f1 > best_f1:
                print(f"[train] EMA shadow is better ({ema_f1:.4f} > {best_f1:.4f}), keeping EMA")
            else:
                # Restore best checkpoint instead
                ema.restore(model)
                if best_state is not None:
                    model.load_state_dict(best_state)
                print(f"[train] best checkpoint is better ({best_f1:.4f} >= {ema_f1:.4f}), restored best")
        else:
            # No validation: trust EMA
            print("[train] EMA shadow applied (no val set to compare)")
    elif best_state is not None:
        model.load_state_dict(best_state)
        print(f"[train] restored best val_macroF1={best_f1:.4f}")

    return model, {"val_f1": best_f1}, {}
