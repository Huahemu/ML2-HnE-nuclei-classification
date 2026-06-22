#!/usr/bin/env python
"""L2-3: BitFit / LayerNorm tuning / Last-N-block fine-tuning (plan §4, step 6).

Three parameter-efficient methods that directly unfreeze small subsets of the
backbone without injecting new modules:

  1. **BitFit**: Only train bias terms (~0.1-1% params).
  2. **LayerNorm tuning**: Only train LayerNorm weight/bias (~0.5-1% params).
  3. **Last-N-block**: Unfreeze the last N transformer blocks + head (~8-33% params).

All methods use the same training pipeline with balanced class weights,
cosine LR schedule, and early stopping on validation macro-F1.

Usage:
    # Quick test (2 min)
    python experiments/06_peft_bitfit_ln.py \
        --backbones dinov2_vits14_reg --methods bitfit --epochs 5

    # Full run on all backbones
    python experiments/06_peft_bitfit_ln.py \
        --backbones dinov2_vits14_reg dinov2_vitb14_reg dinov2_vitl14_reg \
        --methods bitfit ln_tune last_1 last_2 last_4 \
        --feature cls_mean --device cuda --epochs 100 --batch_size 32

    # Cloud server with AMP + multi-worker data loading
    python experiments/06_peft_bitfit_ln.py \
        --backbones dinov2_vitl14_reg --methods last_4 \
        --device cuda --epochs 100 --batch_size 64 --amp --num_workers 4

Requires: torch, timm, scikit-learn
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import gc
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


# =========================================================================== #
# PEFT method implementations                                                 #
# =========================================================================== #

def apply_bitfit(model):
    """BitFit: freeze everything, only keep bias terms trainable."""
    for name, param in model.named_parameters():
        if "bias" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False


def apply_ln_tune(model):
    """LayerNorm tuning: only train LayerNorm weight/bias."""
    for name, param in model.named_parameters():
        if "norm" in name and ("weight" in name or "bias" in name):
            param.requires_grad = True
        else:
            param.requires_grad = False


def apply_last_n_blocks(model, n: int):
    """Unfreeze the last N transformer blocks + final norm."""
    # Freeze everything first
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze last N blocks
    if hasattr(model, 'blocks'):
        total_blocks = len(model.blocks)
        for i in range(max(0, total_blocks - n), total_blocks):
            for param in model.blocks[i].parameters():
                param.requires_grad = True

    # Unfreeze final norm
    if hasattr(model, 'norm'):
        for param in model.norm.parameters():
            param.requires_grad = True


class PEFTClassifier(nn.Module):
    """Wrapper: PEFT-adapted backbone + classification head.

    Uses backbone_wrapper.embed() for feature extraction, which internally
    calls forward_features() — this works correctly because the PEFT methods
    only freeze/unfreeze existing parameters in-place; no new modules added.
    """

    def __init__(self, backbone_wrapper, feature: str = "cls_mean",
                 num_classes: int = 5, hidden: int = 256):
        super().__init__()
        self.backbone = backbone_wrapper
        self.feature = feature
        self.spec = backbone_wrapper.spec
        self.base_dim = backbone_wrapper.spec.base_dim

        dim = self.spec.feature_dim(feature)
        self.head = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(0.3),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        feat = self.backbone.embed(x)
        return self.head(feat)


def apply_method(model_wrapper, method: str):
    """Apply a PEFT method to the backbone model inside the wrapper."""
    inner = model_wrapper.model
    if method == "bitfit":
        apply_bitfit(inner)
    elif method == "ln_tune":
        apply_ln_tune(inner)
    elif method.startswith("last_"):
        n = int(method.split("_")[1])
        apply_last_n_blocks(inner, n)
    else:
        raise ValueError(f"Unknown method: {method!r}")


# =========================================================================== #
# Training loop                                                               #
# =========================================================================== #

def train_peft(model, train_ds, val_ds, *,
               device="cuda", epochs=100, lr=2e-4, head_lr=1e-3,
               weight_decay=0.01, batch_size=32, patience=15,
               class_weights=None, num_workers=0, amp=False):
    """Train PEFT model with early stopping on macro-F1.

    Parameters
    ----------
    amp : bool
        Enable Automatic Mixed Precision (float16 forward, float32 master weights).
        Significantly speeds up ViT-L training on modern GPUs (A100/4090).
    """
    model = model.to(device)

    # Group parameters: backbone PEFT params vs. head params
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if "head" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr, "weight_decay": weight_decay},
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

    # AMP scaler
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

    # Restore best and final evaluate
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

    # -- Explicit cleanup: force-terminate DataLoader workers to prevent
    #    deadlocks when the next PEFT config creates new workers with fork().
    train_loader._shutdown_workers()
    val_loader._shutdown_workers()
    del train_loader, val_loader

    return np.array(all_preds)


# =========================================================================== #
# Main experiment loop                                                        #
# =========================================================================== #

def run_peft(backbone_id, feature, size, method,
             samples, splits, device, epochs=100, lr=2e-4,
             batch_size=32, num_workers=0, amp=False):
    """Run PEFT experiment for one backbone x method config."""
    spec = get_spec(backbone_id)

    from sklearn.utils.class_weight import compute_class_weight
    all_labels = np.array([s.label for s in samples])
    cw = compute_class_weight("balanced", classes=np.arange(config.NUM_CLASSES), y=all_labels)

    fold_metrics = []
    trainable_pct = 0.0
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        print(f"    Fold {fold_idx+1}/5 ", end="", flush=True)
        backbone_wrapper = load_backbone(backbone_id, device=device, feature=feature,
                                         img_size=size)

        # Apply PEFT method (freezes/unfreezes appropriate params)
        apply_method(backbone_wrapper, method)

        # Build classifier
        model = PEFTClassifier(backbone_wrapper, feature=feature,
                               num_classes=config.NUM_CLASSES)

        # Count trainable params (only on first fold)
        if fold_idx == 0:
            total = sum(p.numel() for p in model.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            trainable_pct = 100.0 * trainable / total
            print(f"[train={trainable:,}/{total:,} ({trainable_pct:.2f}%)]")

        train_tfm = build_train_transform(size, aug="light")
        eval_tfm = build_eval_transform(size)
        train_ds = HistoPatchDataset(samples, transform=train_tfm, indices=tr_idx)
        val_ds = HistoPatchDataset(samples, transform=eval_tfm, indices=va_idx)

        pred_va = train_peft(
            model, train_ds, val_ds,
            device=device, epochs=epochs, lr=lr,
            batch_size=batch_size,
            class_weights=cw.tolist(),
            num_workers=num_workers,
            amp=amp,
        )
        va_labels = np.array([samples[i].label for i in va_idx])
        fold_metrics.append(compute_metrics(va_labels, pred_va))

        del model, backbone_wrapper
        torch.cuda.empty_cache()
        gc.collect()

    agg = aggregate_cv(fold_metrics)
    agg["dim"] = spec.feature_dim(feature)
    agg["method"] = method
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
    ap = argparse.ArgumentParser(description="L2-3: BitFit / LayerNorm / Last-N-block on DINOv2")
    ap.add_argument("--backbones", nargs="+",
                    default=["dinov2_vitl14_reg", "dinov2_vitb14_reg", "dinov2_vits14_reg"])
    ap.add_argument("--methods", nargs="+",
                    default=["bitfit", "ln_tune", "last_1", "last_2", "last_4"],
                    help="PEFT methods: bitfit, ln_tune, last_1, last_2, last_4")
    ap.add_argument("--feature", default="cls_mean", choices=["cls", "mean", "cls_mean"])
    ap.add_argument("--size", type=int, default=config.DEFAULT_INPUT_SIZE)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=0,
                    help="DataLoader workers. Use 4 on Linux cloud servers.")
    ap.add_argument("--amp", action="store_true",
                    help="Enable Automatic Mixed Precision (faster on modern GPUs)")
    ap.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = ap.parse_args()

    set_seed(args.seed)
    config.ensure_dirs()

    path = default_split_path(config.DEFAULT_N_SPLITS, config.DEFAULT_SEED)
    if path.exists():
        samples, splits, _ = load_splits(path)
    else:
        samples = scan_samples()
        labels = [s.label for s in samples]
        splits = make_stratified_kfold(labels, config.DEFAULT_N_SPLITS, config.DEFAULT_SEED)
        save_splits(samples, splits, path, n_splits=config.DEFAULT_N_SPLITS, seed=config.DEFAULT_SEED)

    n_configs = len(args.backbones) * len(args.methods)
    print("=" * 90)
    print("L2-3: BitFit / LayerNorm / Last-N-block on DINOv2")
    print(f"Backbones : {args.backbones}")
    print(f"Methods   : {args.methods}")
    print(f"Feature   : {args.feature}  |  Size: {args.size}")
    print(f"Epochs    : {args.epochs}  |  LR: {args.lr}  |  Batch: {args.batch_size}")
    print(f"AMP       : {args.amp}  |  Workers: {args.num_workers}")
    print(f"Total configs: {n_configs}")
    print("=" * 90)

    results = []
    out_dir = config.OUTPUTS_DIR / "06_peft_bitfit_ln"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"

    for bid in args.backbones:
        get_spec(bid)
        for method in args.methods:
            t0 = time.time()
            agg = run_peft(
                bid, args.feature, args.size, method,
                samples, splits, args.device,
                epochs=args.epochs, lr=args.lr,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                amp=args.amp,
            )
            elapsed = time.time() - t0
            result_entry = {
                "backbone": bid,
                "method": method,
                "trainable_pct": round(agg["trainable_pct"], 3),
                **agg,
            }
            results.append(result_entry)
            print(f"  {bid:<22} {method:<10}  "
                  f"train%={agg['trainable_pct']:.2f}  "
                  f"macro-F1={agg['macro_f1_mean']:.4f}+-{agg['macro_f1_std']:.3f}  "
                  f"bal-acc={agg['balanced_accuracy_mean']:.4f}+-{agg['balanced_accuracy_std']:.3f}  "
                  f"({elapsed:.1f}s)")

            # Save incrementally after each config
            _save_results(results, out_path)

    # Summary table
    print("\n" + "=" * 90)
    print(f"{'backbone':<22} {'method':<10} {'train%':>8} "
          f"{'macro-F1':>16} {'bal-acc':>16}")
    print("-" * 90)
    for r in results:
        print(f"{r['backbone']:<22} {r['method']:<10} "
              f"{r['trainable_pct']:>8.2f} "
              f"{r['macro_f1_mean']:>9.4f}+-{r['macro_f1_std']:.3f} "
              f"{r['balanced_accuracy_mean']:>9.4f}+-{r['balanced_accuracy_std']:.3f}")

    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
