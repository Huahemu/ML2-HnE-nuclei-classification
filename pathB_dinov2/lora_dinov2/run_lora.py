#!/usr/bin/env python
"""DINOv2 LoRA Optimized Exploration — targeting 85%+ macro-F1.

P1: LoRA config upgrade  — higher ranks (32/64/128), attn+MLP targets,
     lora_alpha=4×rank, dropout=0.1, bias=lora_only
P2: Training recipe     — staged training, warmup+cosine, layer-wise LR,
     label smoothing, gradient clipping
P3: Pathology augment    — HED stain augmentation, MixUp, stronger crop
P5: Pathology backbones  — UNI/UNI2-h/phikon etc.

Usage:
    # Quick smoke test (1 backbone, 1 rank, 5 epochs)
    python -m experiments.lora_dinov2.run_lora \
        --backbones dinov2_vits14_reg --ranks 32 --epochs 5

    # P1 only: higher ranks + attn_mlp (on DINOv2)
    python -m experiments.lora_dinov2.run_lora \
        --backbones dinov2_vits14_reg dinov2_vitb14_reg dinov2_vitl14_reg \
        --ranks 32 64 128 --targets attn_mlp

    # P5: pathology model (UNI) + P1-P3
    python -m experiments.lora_dinov2.run_lora \
        --backbones uni --ranks 32 64 128 --targets attn_mlp \
        --aug stain_mixup --epochs 100

    # Full cloud run
    python -m experiments.lora_dinov2.run_lora \
        --backbones dinov2_vitb14_reg dinov2_vitl14_reg uni \
        --ranks 32 64 128 --targets attn_mlp \
        --aug stain_mixup --epochs 100 \
        --batch_size 64 --amp --num_workers 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Allow running as `python experiments/lora_dinov2/run_lora.py` or via -m
_HERE = Path(__file__).resolve().parent
if str(_HERE.parents[1] / "src") not in sys.path:
    sys.path.insert(0, str(_HERE.parents[1] / "src"))

from histo5 import config                                              # noqa: E402
from histo5.utils import set_seed                                      # noqa: E402
from histo5.data import scan_samples, load_splits, HistoPatchDataset  # noqa: E402
from histo5.data.splits import default_split_path, make_stratified_kfold, save_splits  # noqa: E402
from histo5.backbones import load_backbone, get_spec                  # noqa: E402
from histo5.eval import compute_metrics, aggregate_cv                 # noqa: E402

import torch                                                            # noqa: E402
import torch.nn as nn                                                   # noqa: E402
from torch.utils.data import DataLoader                                # noqa: E402
from peft import LoraConfig, get_peft_model                            # noqa: E402


# =========================================================================== #
# P3: HED Stain Augmentation                                                   #
# =========================================================================== #

class HEDStainAugment:
    """HED stain normalization + random perturbation for H&E histopathology.

    Separates the RGB image into Hematoxylin-Eosin-DAB channels, applies
    random scaling to H and E channels (simulating stain variation across
    labs), then recombines back to RGB.
    """

    def __init__(self, h_sigma: float = 0.15, e_sigma: float = 0.15):
        self.h_sigma = h_sigma
        self.e_sigma = e_sigma
        # HED decomposition matrix (Macenko-style, precomputed)
        self._rgb2hed = torch.tensor([
            [0.650, 0.072, 0.000],
            [0.704, 0.990, 0.000],
            [0.286, 0.063, 1.000],
        ]).T  # [3, 3]

    def __call__(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """Apply stain augmentation to a [C, H, W] tensor in [0, 1] range.

        Expects the input BEFORE normalization (i.e. after ToTensor but
        before Normalize).  Operates in-place on a copy.
        """
        # img_tensor: [C, H, W], values in [0, 1]
        C, H, W = img_tensor.shape
        # Clamp to avoid log(0)
        img = img_tensor.clamp(min=1e-6)

        # Reshape to [H*W, 3] for matrix ops
        pixels = img.permute(1, 2, 0).reshape(-1, 3)  # [N, 3]

        # Convert to optical density: OD = -log(I / 255)
        od = -torch.log(pixels + 1e-6)

        # Project to HED space
        hed_mat = self._rgb2hed.to(od.device, od.dtype)
        hed = od @ torch.linalg.inv(hed_mat)  # [N, 3] (H, E, D)

        # Random perturbation
        alpha_h = 1.0 + self.h_sigma * (torch.rand(1, device=hed.device) * 2 - 1)
        alpha_e = 1.0 + self.e_sigma * (torch.rand(1, device=hed.device) * 2 - 1)
        hed[:, 0] *= alpha_h
        hed[:, 1] *= alpha_e

        # Back to optical density then RGB
        od_new = hed @ hed_mat
        rgb_new = torch.exp(-od_new)

        # Reshape back to [C, H, W] and clamp
        result = rgb_new.reshape(H, W, 3).permute(2, 0, 1).clamp(0, 1)
        return result


class StainMixupTrainTransform:
    """Combined stain augmentation + MixUp-friendly train transform.

    Pipeline: Resize -> RandomCrop -> H/V Flip -> Rotation -> ToTensor ->
              HEDStainAugment -> Normalize
    """

    def __init__(self, size=224, mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD):
        from torchvision import transforms as T
        from torchvision.transforms import InterpolationMode

        bicubic = InterpolationMode.BICUBIC
        self._resize_crop = T.Compose([
            T.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.9, 1.1),
                                interpolation=bicubic, antialias=True),
        ])
        self._flip_rot = nn.Sequential()  # handled in __call__
        self._to_tensor = T.ToTensor()
        self._stain = HEDStainAugment(h_sigma=0.15, e_sigma=0.15)
        self._normalize = T.Normalize(mean, std)
        self.size = size

    def __call__(self, pil_img):
        import torchvision.transforms.functional as F
        import random

        # Resize + random crop
        img = self._resize_crop(pil_img)

        # H/V flip
        if random.random() > 0.5:
            img = F.hflip(img)
        if random.random() > 0.5:
            img = F.vflip(img)

        # 90-degree rotation
        angle = random.choice([0, 90, 180, 270])
        if angle != 0:
            img = F.rotate(img, angle)

        # To tensor (0-1 range)
        tensor = self._to_tensor(img)

        # HED stain augmentation
        tensor = self._stain(tensor)

        # Normalize
        tensor = self._normalize(tensor)
        return tensor


class LightTrainTransform:
    """Same as build_train_transform(aug='light') but as a callable class."""

    def __init__(self, size=224, mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD):
        from histo5.data.transforms import build_train_transform
        self._tfm = build_train_transform(size, aug="light", mean=mean, std=std)

    def __call__(self, pil_img):
        return self._tfm(pil_img)


def build_aug_transform(aug: str, size: int = 224):
    """Build training transform by augmentation preset name."""
    if aug == "light":
        return LightTrainTransform(size)
    elif aug == "stain_mixup":
        return StainMixupTrainTransform(size)
    elif aug == "medium":
        from histo5.data.transforms import build_train_transform
        return build_train_transform(size, aug="medium")
    else:
        raise ValueError(f"Unknown aug preset: {aug!r}")


# =========================================================================== #
# P3: MixUp                                                                    #
# =========================================================================== #

def mixup_data(x, y, alpha=0.2):
    """Apply MixUp to batch. Returns mixed_x, y_a, y_b, lam."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """MixUp loss."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# =========================================================================== #
# P1: LoRA configuration (upgraded)                                            #
# =========================================================================== #

def apply_lora_v2(backbone_wrapper, rank=64, alpha_factor=4, target_modules="attn_mlp",
                  dropout=0.1, bias="lora_only"):
    """Apply LoRA with upgraded config (P1).

    vs. old apply_lora():
      - rank up to 128 (was 16)
      - alpha = alpha_factor * rank (was 2*rank)
      - target_modules includes MLP by default
      - dropout = 0.1 (was 0.05)
      - bias = "lora_only" (was "none")
    """
    model = backbone_wrapper.model

    if target_modules == "attn":
        actual_targets = ["qkv", "proj"]
    elif target_modules == "attn_mlp":
        actual_targets = ["qkv", "proj", "fc1", "fc2"]
    else:
        raise ValueError(f"Unknown target_modules: {target_modules!r}")

    alpha = alpha_factor * rank
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=actual_targets,
        lora_dropout=dropout,
        bias=bias,
    )

    peft_model = get_peft_model(model, lora_cfg)

    total = sum(p.numel() for p in peft_model.parameters())
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    trainable_pct = 100.0 * trainable / total

    return trainable_pct


# =========================================================================== #
# LoRA Classifier (with configurable head)                                    #
# =========================================================================== #

class LoRAClassifierV2(nn.Module):
    """LoRA-adapted backbone + classification head (P1-P2 optimized)."""

    def __init__(self, backbone_wrapper, feature="cls_mean",
                 num_classes=5, head_type="mlp3", hidden=256, dropout=0.3):
        super().__init__()
        self.backbone_wrapper = backbone_wrapper
        self.feature = feature
        self.spec = backbone_wrapper.spec
        self.base_dim = backbone_wrapper.spec.base_dim

        dim = self.spec.feature_dim(feature)

        if head_type == "mlp2":
            self.head = nn.Sequential(
                nn.Linear(dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, num_classes),
            )
        elif head_type == "mlp3":
            self.head = nn.Sequential(
                nn.Linear(dim, hidden),
                nn.GELU(),
                nn.LayerNorm(hidden),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden // 2, num_classes),
            )
        elif head_type == "cosine":
            self.head = nn.Sequential(
                nn.Linear(dim, hidden),
                nn.GELU(),
                nn.LayerNorm(hidden),
                nn.Dropout(dropout),
                nn.Linear(hidden, num_classes),
            )
            # Cosine classifier: weight normalized
            self.head[-1] = nn.utils.parametrizations.weight_norm(self.head[-1])
        else:
            raise ValueError(f"Unknown head_type: {head_type!r}")

    def _extract_feature(self, x):
        cls, patch = self.backbone_wrapper._tokens(x)
        if self.feature == "cls":
            return cls
        mean_patch = patch.mean(dim=1)
        if self.feature == "mean":
            return mean_patch
        return torch.cat([cls, mean_patch], dim=1)  # cls_mean

    def forward(self, x):
        feat = self._extract_feature(x)
        return self.head(feat)


# =========================================================================== #
# P2: Training loop (staged, warmup, layer-wise LR, label smoothing)          #
# =========================================================================== #

def train_lora_v2(model, train_ds, val_ds, *,
                  device="cuda", epochs=100,
                  lr=1e-3, head_lr=1e-3,
                  weight_decay=0.05, batch_size=32,
                  patience=20, class_weights=None,
                  num_workers=0, amp=False,
                  # P2 additions
                  warmup_epochs=5,
                  stage1_epochs=10,
                  label_smoothing=0.1,
                  grad_clip=1.0,
                  mixup_alpha=0.2,
                  use_mixup=True,
                  lr_layer_decay=0.5):
    """Train LoRA with P2 optimizations.

    Stage 1 (first stage1_epochs): freeze LoRA, train head only.
    Stage 2 (remaining): LoRA + head joint training with layer-wise LR.

    LR schedule: linear warmup -> cosine decay.
    """
    model = model.to(device)

    # ---- Parameter groups with layer-wise LR decay ----
    def _get_block_idx(name):
        """Extract transformer block index from parameter name."""
        import re
        m = re.search(r'blocks\.(\d+)\.', name)
        return int(m.group(1)) if m else -1

    # Count total blocks for LR scaling
    max_block = 0
    for name, _ in model.named_parameters():
        idx = _get_block_idx(name)
        if idx > max_block:
            max_block = idx
    n_blocks = max_block + 1

    lora_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        block_idx = _get_block_idx(name)
        # Layer-wise decay: deeper layers get higher LR
        if block_idx >= 0 and n_blocks > 0:
            layer_scale = lr_layer_decay ** (n_blocks - 1 - block_idx)
        else:
            layer_scale = 1.0

        if "head" in name:
            head_params.append({"params": param, "lr": head_lr,
                                "weight_decay": weight_decay})
        else:
            lora_params.append({"params": param,
                                "lr": lr * layer_scale,
                                "weight_decay": weight_decay})

    optimizer = torch.optim.AdamW(head_params + lora_params)

    # ---- LR Scheduler: warmup + cosine ----
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        # Cosine decay from warmup_epochs to epochs
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              drop_last=False, num_workers=num_workers,
                              pin_memory=(num_workers > 0))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=(num_workers > 0))

    if class_weights is not None:
        cw = torch.tensor(class_weights, dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=cw, label_smoothing=label_smoothing)
    else:
        loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_f1 = -1.0
    best_state = None
    wait = 0

    # ---- Stage 1: Freeze LoRA, train head only ----
    if stage1_epochs > 0:
        # Freeze all LoRA params
        for name, param in model.named_parameters():
            if param.requires_grad and "head" not in name:
                param.requires_grad = False

        stage1_optimizer = torch.optim.AdamW(
            [p for p in model.head.parameters() if p.requires_grad],
            lr=head_lr, weight_decay=weight_decay
        )
        stage1_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            stage1_optimizer, T_max=stage1_epochs
        )

        print(f"    Stage1 (head-only, {stage1_epochs}ep) ", end="", flush=True)
        for ep in range(stage1_epochs):
            model.train()
            for images, labels in train_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                stage1_optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=amp):
                    logits = model(images)
                    loss = loss_fn(logits, labels)

                scaler.scale(loss).backward()
                scaler.step(stage1_optimizer)
                scaler.update()

            stage1_scheduler.step()

        # Unfreeze LoRA params for Stage 2
        for name, param in model.named_parameters():
            if "head" not in name and not param.requires_grad:
                # Re-check: was it originally trainable (LoRA param)?
                # All LoRA params were set requires_grad=True before stage1,
                # then we set them to False. Now restore.
                param.requires_grad = True

        print("done", flush=True)

    # ---- Stage 2: LoRA + head joint training ----
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        n_batch = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            # MixUp (P3)
            if use_mixup and mixup_alpha > 0 and epoch < epochs - 10:
                images, y_a, y_b, lam = mixup_data(images, labels, mixup_alpha)
                with torch.amp.autocast("cuda", enabled=amp):
                    logits = model(images)
                    loss = mixup_criterion(loss_fn, logits, y_a, y_b, lam)
            else:
                with torch.amp.autocast("cuda", enabled=amp):
                    logits = model(images)
                    loss = loss_fn(logits, labels)

            scaler.scale(loss).backward()

            # Gradient clipping (P2)
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    grad_clip
                )

            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            n_batch += 1

        scheduler.step()

        # ---- Validate ----
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=amp):
                    logits = model(images)
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.numpy())

        from sklearn.metrics import f1_score
        f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    # Restore best and evaluate
    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.to(device)
    model.eval()

    all_preds = []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=amp):
                logits = model(images)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)

    return np.array(all_preds)


# =========================================================================== #
# P4: TTA (Test-Time Augmentation)                                             #
# =========================================================================== #

def tta_predict(model, dataset, device="cuda", amp=False, n_views=8):
    """8-view TTA: H-flip x V-flip x 4 rotations -> logit average."""
    from histo5.data.transforms import build_eval_transform
    import torchvision.transforms.functional as F
    from torchvision.transforms import InterpolationMode

    model.eval()
    eval_tfm = build_eval_transform(dataset.size if hasattr(dataset, 'size') else 224)
    size = dataset.size if hasattr(dataset, 'size') else 224

    all_logits = []

    loader = DataLoader(dataset, batch_size=32, shuffle=False,
                        num_workers=0, pin_memory=False)

    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            B = images.size(0)
            logit_sum = None

            # Generate augmented views
            for h_flip in [False, True]:
                for v_flip in [False, True]:
                    for angle in [0, 90, 180, 270]:
                        view = images.clone()
                        if h_flip:
                            view = torch.flip(view, [-1])
                        if v_flip:
                            view = torch.flip(view, [-2])
                        if angle != 0:
                            view = torch.rot90(view, k=angle // 90, dims=[-2, -1])

                        with torch.amp.autocast("cuda", enabled=amp):
                            logits = model(view)

                        if logit_sum is None:
                            logit_sum = torch.zeros_like(logits)
                        logit_sum += logits

            # Average over views
            avg_logits = logit_sum / n_views
            all_logits.append(avg_logits.cpu())

    all_logits = torch.cat(all_logits, dim=0)
    return all_logits.argmax(dim=1).numpy()


# =========================================================================== #
# Main experiment loop                                                        #
# =========================================================================== #

def run_lora_config(backbone_id, feature, size, rank, target_modules,
                    samples, splits, device, epochs=100,
                    lr=1e-3, head_lr=1e-3,
                    batch_size=32, num_workers=0, amp=False,
                    aug="stain_mixup", mixup_alpha=0.2,
                    stage1_epochs=10, warmup_epochs=5,
                    label_smoothing=0.1, grad_clip=1.0,
                    head_type="mlp3", alpha_factor=4,
                    lora_dropout=0.1, lora_bias="lora_only",
                    lr_layer_decay=0.5,
                    use_tta=False, hf_token=None):
    """Run LoRA v2 experiment for one backbone x rank x target config."""
    spec = get_spec(backbone_id)
    alpha = alpha_factor * rank

    # Balanced class weights
    from sklearn.utils.class_weight import compute_class_weight
    all_labels = np.array([s.label for s in samples])
    cw = compute_class_weight("balanced", classes=np.arange(config.NUM_CLASSES), y=all_labels)

    # Choose mean/std based on backbone kind
    if "uni" in backbone_id.lower() or "conch" in backbone_id.lower():
        mean, std = config.CLIP_MEAN, config.CLIP_STD
    else:
        mean, std = config.IMAGENET_MEAN, config.IMAGENET_STD

    fold_metrics = []
    trainable_pct = 0.0

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        print(f"    Fold {fold_idx+1}/5 ", end="", flush=True)

        # Reload backbone fresh each fold
        backbone_wrapper = load_backbone(backbone_id, device=device, feature=feature,
                                         img_size=size, hf_token=hf_token)
        # Freeze backbone
        for p in backbone_wrapper.model.parameters():
            p.requires_grad = False

        # Apply LoRA v2 (P1)
        trainable_pct = apply_lora_v2(
            backbone_wrapper, rank=rank, alpha_factor=alpha_factor,
            target_modules=target_modules,
            dropout=lora_dropout, bias=lora_bias,
        )

        # Build classifier (P2: mlp3 head by default)
        model = LoRAClassifierV2(backbone_wrapper, feature=feature,
                                num_classes=config.NUM_CLASSES,
                                head_type=head_type, hidden=256, dropout=0.3)

        if fold_idx == 0:
            total = sum(p.numel() for p in model.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            trainable_pct = 100.0 * trainable / total
            print(f"[train={trainable:,}/{total:,} ({trainable_pct:.2f}%)]")

        # Build datasets with augmentation (P3)
        train_tfm = build_aug_transform(aug, size)
        from histo5.data.transforms import build_eval_transform
        eval_tfm = build_eval_transform(size, mean=mean, std=std)

        train_ds = HistoPatchDataset(samples, transform=train_tfm, indices=tr_idx)
        val_ds = HistoPatchDataset(samples, transform=eval_tfm, indices=va_idx)

        pred_va = train_lora_v2(
            model, train_ds, val_ds,
            device=device, epochs=epochs,
            lr=lr, head_lr=head_lr,
            batch_size=batch_size,
            class_weights=cw.tolist(),
            num_workers=num_workers,
            amp=amp,
            warmup_epochs=warmup_epochs,
            stage1_epochs=stage1_epochs,
            label_smoothing=label_smoothing,
            grad_clip=grad_clip,
            mixup_alpha=mixup_alpha,
            use_mixup=(aug == "stain_mixup"),
            lr_layer_decay=lr_layer_decay,
        )

        # P4: TTA (optional)
        if use_tta:
            val_ds_tta = HistoPatchDataset(samples, transform=eval_tfm, indices=va_idx)
            pred_va = tta_predict(model, val_ds_tta, device=device, amp=amp)

        va_labels = np.array([samples[i].label for i in va_idx])
        fold_metrics.append(compute_metrics(va_labels, pred_va))

        # Clean up GPU memory
        del model, backbone_wrapper
        torch.cuda.empty_cache()

    agg = aggregate_cv(fold_metrics)
    agg["dim"] = spec.feature_dim(feature)
    agg["rank"] = rank
    agg["alpha"] = alpha
    agg["alpha_factor"] = alpha_factor
    agg["target_modules"] = target_modules
    agg["trainable_pct"] = trainable_pct
    agg["aug"] = aug
    agg["head_type"] = head_type
    agg["lora_dropout"] = lora_dropout
    agg["lora_bias"] = lora_bias
    agg["label_smoothing"] = label_smoothing
    agg["stage1_epochs"] = stage1_epochs
    agg["mixup_alpha"] = mixup_alpha
    agg["use_tta"] = use_tta
    return agg


def _save_results(results, out_path):
    """Serialize and save results incrementally."""
    serializable = []
    for r in results:
        sr = {}
        for k, v in r.items():
            if isinstance(v, (np.integer, np.floating)):
                v = float(v)
            elif isinstance(v, np.ndarray):
                v = v.tolist()
            elif isinstance(v, list):
                v = [float(x) if isinstance(x, (np.integer, np.floating)) else x for x in v]
            sr[k] = v
        serializable.append(sr)
    out_path.write_text(json.dumps(serializable, indent=2))


def main():
    ap = argparse.ArgumentParser(
        description="DINOv2 LoRA Optimized Exploration (P1-P5)")

    # Model
    ap.add_argument("--backbones", nargs="+",
                    default=["dinov2_vits14_reg", "dinov2_vitb14_reg", "dinov2_vitl14_reg"])
    ap.add_argument("--feature", default="cls_mean", choices=["cls", "mean", "cls_mean"])

    # P1: LoRA config
    ap.add_argument("--ranks", nargs="+", type=int, default=[32, 64, 128])
    ap.add_argument("--targets", nargs="+", default=["attn_mlp"],
                    choices=["attn", "attn_mlp"])
    ap.add_argument("--alpha_factor", type=int, default=4,
                    help="LoRA alpha = alpha_factor * rank (default: 4)")
    ap.add_argument("--lora_dropout", type=float, default=0.1)
    ap.add_argument("--lora_bias", default="lora_only",
                    choices=["none", "all", "lora_only"])

    # P2: Training recipe
    ap.add_argument("--head_type", default="mlp3", choices=["mlp2", "mlp3", "cosine"])
    ap.add_argument("--stage1_epochs", type=int, default=10,
                    help="Head-only pre-training epochs (0=disabled)")
    ap.add_argument("--warmup_epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--lr_layer_decay", type=float, default=0.5,
                    help="Per-layer LR decay factor (0.5=deeper layers get 0.5x)")
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)

    # P3: Augmentation
    ap.add_argument("--aug", default="stain_mixup",
                    choices=["light", "medium", "stain_mixup"],
                    help="stain_mixup = HED stain aug + MixUp")
    ap.add_argument("--mixup_alpha", type=float, default=0.2)

    # P4: TTA
    ap.add_argument("--tta", action="store_true", help="Enable 8-view TTA")

    # General
    ap.add_argument("--size", type=int, default=config.DEFAULT_INPUT_SIZE)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--hf_token", default=None,
                    help="HuggingFace token for gated models (e.g. UNI). "
                         "If not set, uses cached token from 'huggingface-cli login'.")
    ap.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = ap.parse_args()

    set_seed(args.seed)
    config.ensure_dirs()

    # Load or create splits
    path = default_split_path(config.DEFAULT_N_SPLITS, config.DEFAULT_SEED)
    if path.exists():
        samples, splits, _ = load_splits(path)
    else:
        samples = scan_samples()
        labels = [s.label for s in samples]
        splits = make_stratified_kfold(labels, config.DEFAULT_N_SPLITS, config.DEFAULT_SEED)
        save_splits(samples, splits, path, n_splits=config.DEFAULT_N_SPLITS, seed=config.DEFAULT_SEED)

    n_configs = len(args.backbones) * len(args.targets) * len(args.ranks)
    print("=" * 100)
    print("DINOv2 LoRA Optimized Exploration (P1-P5)")
    print(f"Backbones  : {args.backbones}")
    print(f"Ranks      : {args.ranks}")
    print(f"Targets    : {args.targets}")
    print(f"Alpha      : {args.alpha_factor} * rank")
    print(f"Feature    : {args.feature}  |  Size: {args.size}")
    print(f"Aug        : {args.aug}  |  MixUp alpha: {args.mixup_alpha}")
    print(f"Head       : {args.head_type}  |  LoRA bias: {args.lora_bias}  |  dropout: {args.lora_dropout}")
    print(f"Epochs     : {args.epochs}  |  LR: {args.lr}  |  Head LR: {args.head_lr}")
    print(f"Stage1     : {args.stage1_epochs}ep  |  Warmup: {args.warmup_epochs}ep")
    print(f"LS         : {args.label_smoothing}  |  GradClip: {args.grad_clip}  |  LayerDecay: {args.lr_layer_decay}")
    print(f"TTA        : {args.tta}")
    print(f"AMP        : {args.amp}  |  Workers: {args.num_workers}  |  Batch: {args.batch_size}")
    print(f"Total configs: {n_configs}")
    print("=" * 100)

    results = []
    # Output to dedicated subfolder
    out_dir = config.OUTPUTS_DIR / "lora_dinov2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"

    for bid in args.backbones:
        get_spec(bid)
        for target in args.targets:
            for rank in args.ranks:
                t0 = time.time()
                agg = run_lora_config(
                    bid, args.feature, args.size, rank, target,
                    samples, splits, args.device,
                    epochs=args.epochs,
                    lr=args.lr, head_lr=args.head_lr,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    amp=args.amp,
                    aug=args.aug,
                    mixup_alpha=args.mixup_alpha,
                    stage1_epochs=args.stage1_epochs,
                    warmup_epochs=args.warmup_epochs,
                    label_smoothing=args.label_smoothing,
                    grad_clip=args.grad_clip,
                    head_type=args.head_type,
                    alpha_factor=args.alpha_factor,
                    lora_dropout=args.lora_dropout,
                    lora_bias=args.lora_bias,
                    lr_layer_decay=args.lr_layer_decay,
                    use_tta=args.tta,
                    hf_token=args.hf_token,
                )
                elapsed = time.time() - t0
                result_entry = {
                    "backbone": bid,
                    "rank": rank,
                    "alpha": agg["alpha"],
                    "alpha_factor": agg["alpha_factor"],
                    "target": target,
                    "trainable_pct": round(agg["trainable_pct"], 3),
                    "aug": agg["aug"],
                    "head_type": agg["head_type"],
                    "use_tta": agg["use_tta"],
                    **agg,
                }
                results.append(result_entry)
                print(f"  {bid:<22} r={rank:<3} a={agg['alpha']:<4} {target:<10}  "
                      f"train%={agg['trainable_pct']:.2f}  "
                      f"macro-F1={agg['macro_f1_mean']:.4f}+-{agg['macro_f1_std']:.3f}  "
                      f"bal-acc={agg['balanced_accuracy_mean']:.4f}+-{agg['balanced_accuracy_std']:.3f}  "
                      f"({elapsed:.1f}s)")

                # Save incrementally
                _save_results(results, out_path)

    # Summary table
    print("\n" + "=" * 100)
    print(f"{'backbone':<22} {'r':>3} {'a':>4} {'target':<10} {'train%':>8} "
          f"{'macro-F1':>16} {'bal-acc':>16} {'aug':<12} {'head':<6} {'tta':>3}")
    print("-" * 100)
    for r in results:
        print(f"{r['backbone']:<22} {r['rank']:>3} {r['alpha']:>4} {r['target']:<10} "
              f"{r['trainable_pct']:>8.2f} "
              f"{r['macro_f1_mean']:>9.4f}+-{r['macro_f1_std']:.3f} "
              f"{r['balanced_accuracy_mean']:>9.4f}+-{r['balanced_accuracy_std']:.3f} "
              f"{r['aug']:<12} {r['head_type']:<6} {'Y' if r['use_tta'] else 'N':>3}")

    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
