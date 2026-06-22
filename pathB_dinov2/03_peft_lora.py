#!/usr/bin/env python
"""L2-1: LoRA PEFT on DINOv2 (plan §4, step 6).

Applies Low-Rank Adaptation (LoRA) via the `peft` library to the attention
(and optionally MLP) projections of a frozen DINOv2 backbone.  Only the
LoRA adapters + classification head are trained — the backbone weights are
frozen.

Key design: LoRA modifies layers in-place on the timm model. We use
backbone_wrapper._tokens() for feature extraction, which calls
forward_features() on the inner model. Since LoRA patches the layers,
forward_features automatically uses the LoRA-adapted weights, and _tokens()
gives us the full token sequence so we can properly separate CLS and mean
features (including handling DINOv2 register tokens).

Ablation axes:
  - rank: r in {4, 8, 16}
  - target modules: attention only vs. attention + MLP
  - alpha: 2xrank by default

Usage:
    # Quick test
    python experiments/04_peft_lora.py \
        --backbones dinov2_vits14_reg --ranks 4 --epochs 5

    # Full run
    python experiments/04_peft_lora.py \
        --backbones dinov2_vits14_reg dinov2_vitb14_reg dinov2_vitl14_reg \
        --ranks 4 8 16 --targets attn --feature cls_mean --device cuda --epochs 100

    # Cloud server
    python experiments/04_peft_lora.py \
        --backbones dinov2_vitl14_reg --ranks 4 8 16 --targets attn attn_mlp \
        --device cuda --epochs 100 --batch_size 64 --amp --num_workers 4

Requires: torch, peft, timm, scikit-learn
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from histo5 import config                                              # noqa: E402
from histo5.utils import set_seed                                      # noqa: E402
from histo5.data import scan_samples, load_splits, HistoPatchDataset  # noqa: E402
from histo5.data.splits import default_split_path, make_stratified_kfold, save_splits  # noqa: E402
from histo5.data.transforms import build_train_transform, build_eval_transform  # noqa: E402
from histo5.backbones import load_backbone, get_spec                  # noqa: E402
from histo5.eval import compute_metrics, aggregate_cv                 # noqa: E402

import torch                                                            # noqa: E402
import torch.nn as nn                                                   # noqa: E402
from torch.utils.data import DataLoader                                # noqa: E402
from peft import LoraConfig, get_peft_model                            # noqa: E402


# =========================================================================== #
# LoRA configuration helper                                                   #
# =========================================================================== #

def apply_lora(backbone_wrapper, rank: int = 8, alpha: int = 16,
               target_modules: str = "attn", dropout: float = 0.05):
    """Apply LoRA to the wrapped backbone model.

    Parameters
    ----------
    backbone_wrapper : nn.Module
        The _Wrapper from load_backbone — has .model as the actual timm model.
    rank : int
        LoRA rank r.
    alpha : int
        LoRA scaling factor alpha.
    target_modules : str
        "attn" for qkv+proj only, "attn_mlp" for +MLP fc1/fc2.
    dropout : float
        LoRA dropout.

    Returns
    -------
    trainable_pct : float
        Percentage of total parameters that are trainable.
    """
    model = backbone_wrapper.model

    # timm DINOv2 ViT uses merged qkv + separate proj + mlp fc1/fc2.
    # peft matches by substring, so we use the actual module names.
    if target_modules == "attn":
        actual_targets = ["qkv", "proj"]
    elif target_modules == "attn_mlp":
        actual_targets = ["qkv", "proj", "fc1", "fc2"]
    else:
        raise ValueError(f"Unknown target_modules: {target_modules!r}")

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=actual_targets,
        lora_dropout=dropout,
        bias="none",
    )

    peft_model = get_peft_model(model, lora_cfg)

    # Count trainable params
    total = sum(p.numel() for p in peft_model.parameters())
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    trainable_pct = 100.0 * trainable / total

    return trainable_pct


# =========================================================================== #
# LoRA Classifier                                                             #
# =========================================================================== #

class LoRAClassifier(nn.Module):
    """Full pipeline: LoRA-adapted backbone + classification head.

    Feature extraction uses backbone_wrapper._tokens() which calls
    forward_features() on the inner timm model. Since LoRA modifies the
    layers in-place, forward_features automatically uses LoRA-adapted
    weights. _tokens() gives us the full token sequence including CLS and
    register tokens, so we can properly separate CLS/mean/cls_mean.
    """

    def __init__(self, backbone_wrapper, feature: str = "cls_mean",
                 num_classes: int = 5, hidden: int = 256):
        super().__init__()
        self.backbone_wrapper = backbone_wrapper
        self.feature = feature
        self.spec = backbone_wrapper.spec
        self.base_dim = backbone_wrapper.spec.base_dim

        # Classification head (same MLP as L1)
        dim = self.spec.feature_dim(feature)
        self.head = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(0.3),
            nn.Linear(hidden, num_classes),
        )

    def _extract_feature(self, x):
        """Extract features using the LoRA-adapted backbone.

        backbone_wrapper._tokens() calls forward_features() on the inner
        timm model, which now has LoRA-adapted layers. The returned
        (cls, patch) tuple properly handles register tokens.
        """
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
# Training loop                                                               #
# =========================================================================== #

def train_lora(model, train_ds, val_ds, *,
               device="cuda", epochs=100, lr=2e-4, head_lr=1e-3,
               weight_decay=0.01, batch_size=32, patience=15,
               class_weights=None, num_workers=0, amp=False):
    """Train LoRA model with layer-wise LR (head gets higher LR)."""

    model = model.to(device)

    # Separate param groups: LoRA params vs. head params
    lora_params = []
    head_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if "head" in name:
                head_params.append(param)
            else:
                lora_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": lora_params, "lr": lr, "weight_decay": weight_decay},
        {"params": head_params, "lr": head_lr, "weight_decay": weight_decay},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              drop_last=False, num_workers=num_workers,
                              pin_memory=(num_workers > 0))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=(num_workers > 0))

    if class_weights is not None:
        cw = torch.tensor(class_weights, dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=cw)
    else:
        loss_fn = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_f1 = -1.0
    best_state = None
    wait = 0

    for epoch in range(epochs):
        # ---- train ----
        model.train()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=amp):
                logits = model(images)
                loss = loss_fn(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        # ---- validate ----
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
# Main experiment loop                                                        #
# =========================================================================== #

def run_lora(backbone_id, feature, size, rank, target_modules,
             samples, splits, device, epochs=100, lr=2e-4,
             batch_size=32, num_workers=0, amp=False):
    """Run LoRA experiment for one backbone x rank x target config."""
    alpha = 2 * rank
    spec = get_spec(backbone_id)

    # Compute balanced class weights
    from sklearn.utils.class_weight import compute_class_weight
    all_labels = np.array([s.label for s in samples])
    cw = compute_class_weight("balanced", classes=np.arange(config.NUM_CLASSES), y=all_labels)

    fold_metrics = []
    trainable_pct = 0.0
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        print(f"    Fold {fold_idx+1}/5 ", end="", flush=True)
        # Reload backbone fresh each fold
        backbone_wrapper = load_backbone(backbone_id, device=device, feature=feature,
                                         img_size=size)
        # Freeze the backbone inside wrapper
        for p in backbone_wrapper.model.parameters():
            p.requires_grad = False

        # Apply LoRA (modifies layers in-place)
        trainable_pct = apply_lora(
            backbone_wrapper, rank=rank, alpha=alpha,
            target_modules=target_modules
        )

        # Build classifier
        model = LoRAClassifier(backbone_wrapper, feature=feature,
                               num_classes=config.NUM_CLASSES)

        if fold_idx == 0:
            total = sum(p.numel() for p in model.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            trainable_pct = 100.0 * trainable / total
            print(f"[train={trainable:,}/{total:,} ({trainable_pct:.2f}%)]")

        # Build datasets with augmentation
        train_tfm = build_train_transform(size, aug="light")
        eval_tfm = build_eval_transform(size)
        train_ds = HistoPatchDataset(samples, transform=train_tfm, indices=tr_idx)
        val_ds = HistoPatchDataset(samples, transform=eval_tfm, indices=va_idx)

        pred_va = train_lora(
            model, train_ds, val_ds,
            device=device, epochs=epochs, lr=lr,
            batch_size=batch_size,
            class_weights=cw.tolist(),
            num_workers=num_workers,
            amp=amp,
        )
        va_labels = np.array([samples[i].label for i in va_idx])
        fold_metrics.append(compute_metrics(va_labels, pred_va))

        # Clean up GPU memory
        del model, backbone_wrapper
        torch.cuda.empty_cache()

    agg = aggregate_cv(fold_metrics)
    agg["dim"] = spec.feature_dim(feature)
    agg["rank"] = rank
    agg["alpha"] = alpha
    agg["target_modules"] = target_modules
    agg["trainable_pct"] = trainable_pct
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
            sr[k] = v
        serializable.append(sr)
    out_path.write_text(json.dumps(serializable, indent=2))


def main():
    ap = argparse.ArgumentParser(description="L2-1: LoRA PEFT on DINOv2")
    ap.add_argument("--backbones", nargs="+",
                    default=["dinov2_vitl14_reg", "dinov2_vitb14_reg", "dinov2_vits14_reg"])
    ap.add_argument("--ranks", nargs="+", type=int, default=[4, 8, 16])
    ap.add_argument("--targets", nargs="+", default=["attn"],
                    choices=["attn", "attn_mlp"])
    ap.add_argument("--feature", default="cls_mean", choices=["cls", "mean", "cls_mean"])
    ap.add_argument("--size", type=int, default=config.DEFAULT_INPUT_SIZE)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=0,
                    help="DataLoader workers. Use 4 on Linux cloud servers.")
    ap.add_argument("--amp", action="store_true",
                    help="Enable Automatic Mixed Precision")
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
    print("=" * 90)
    print("L2-1: LoRA PEFT on DINOv2")
    print(f"Backbones : {args.backbones}")
    print(f"Ranks     : {args.ranks}")
    print(f"Targets   : {args.targets}")
    print(f"Feature   : {args.feature}  |  Size: {args.size}")
    print(f"Epochs    : {args.epochs}  |  LR: {args.lr}  |  Batch: {args.batch_size}")
    print(f"AMP       : {args.amp}  |  Workers: {args.num_workers}")
    print(f"Total configs: {n_configs}")
    print("=" * 90)

    results = []
    out_dir = config.OUTPUTS_DIR / "04_peft_lora"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"

    for bid in args.backbones:
        get_spec(bid)
        for target in args.targets:
            for rank in args.ranks:
                t0 = time.time()
                agg = run_lora(
                    bid, args.feature, args.size, rank, target,
                    samples, splits, args.device,
                    epochs=args.epochs, lr=args.lr,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    amp=args.amp,
                )
                elapsed = time.time() - t0
                result_entry = {
                    "backbone": bid,
                    "rank": rank,
                    "alpha": agg["alpha"],
                    "target": target,
                    "trainable_pct": round(agg["trainable_pct"], 3),
                    **agg,
                }
                results.append(result_entry)
                print(f"  {bid:<22} r={rank:<3} a={agg['alpha']:<3} {target:<10}  "
                      f"train%={agg['trainable_pct']:.2f}  "
                      f"macro-F1={agg['macro_f1_mean']:.4f}+-{agg['macro_f1_std']:.3f}  "
                      f"bal-acc={agg['balanced_accuracy_mean']:.4f}+-{agg['balanced_accuracy_std']:.3f}  "
                      f"({elapsed:.1f}s)")

                # Save incrementally
                _save_results(results, out_path)

    # Summary table
    print("\n" + "=" * 90)
    print(f"{'backbone':<22} {'r':>3} {'a':>3} {'target':<10} {'train%':>8} "
          f"{'macro-F1':>16} {'bal-acc':>16}")
    print("-" * 90)
    for r in results:
        print(f"{r['backbone']:<22} {r['rank']:>3} {r['alpha']:>3} {r['target']:<10} "
              f"{r['trainable_pct']:>8.2f} "
              f"{r['macro_f1_mean']:>9.4f}+-{r['macro_f1_std']:.3f} "
              f"{r['balanced_accuracy_mean']:>9.4f}+-{r['balanced_accuracy_std']:.3f}")

    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
