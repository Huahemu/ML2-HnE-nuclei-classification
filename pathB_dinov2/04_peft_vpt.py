#!/usr/bin/env python
"""L2-2: Visual Prompt Tuning (VPT) on DINOv2 (plan §4, step 6).

Injects learnable prompt tokens into the ViT input sequence (shallow or deep)
while keeping the backbone fully frozen. Only the prompts + classification head
are trained — typically <1% of total parameters.

Two modes:
  - "shallow": prompts are prepended to the patch embedding sequence once at
    the input, then flow through all blocks naturally.
  - "deep": prompts are re-injected at every block input by temporarily
    concatenating them before each block and removing after.

Handles DINOv2-reg models with register tokens. The token sequence is:
    [CLS, reg_0..reg_R, prompts (if shallow), patches]
Prompts are inserted between registers and patches.

Ablation axes:
  - prompt depth: shallow (input only) vs. deep (every block)
  - number of prompts: p in {5, 10, 20}

Usage:
    # Quick test
    python experiments/05_peft_vpt.py \
        --backbones dinov2_vits14_reg --n_prompts 5 --depths shallow --epochs 5

    # Full run
    python experiments/05_peft_vpt.py \
        --backbones dinov2_vits14_reg dinov2_vitb14_reg dinov2_vitl14_reg \
        --n_prompts 5 10 20 --depths shallow deep \
        --feature cls_mean --device cuda --epochs 100

    # Cloud server
    python experiments/05_peft_vpt.py \
        --backbones dinov2_vitl14_reg --n_prompts 5 10 20 --depths deep \
        --device cuda --epochs 100 --batch_size 64 --amp --num_workers 4

Requires: torch, timm, scikit-learn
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


# =========================================================================== #
# VPT implementation                                                          #
# =========================================================================== #

class VPTModel(nn.Module):
    """Visual Prompt Tuning: inject learnable prompts into ViT.

    Handles DINOv2-reg models with register tokens. The token sequence is:
        [CLS, reg_0..reg_R, prompts (if shallow), patches]
    For deep prompts, they are injected between registers and patches at
    every block, then removed after each block.

    The backbone is fully frozen; only prompts and classification head are trained.
    """

    def __init__(self, backbone_wrapper, n_prompts: int = 10,
                 depth: str = "deep", feature: str = "cls_mean",
                 num_classes: int = 5, hidden: int = 256):
        super().__init__()
        self.feature = feature
        self.spec = backbone_wrapper.spec
        self.base_dim = backbone_wrapper.spec.base_dim
        self.n_prompts = n_prompts
        self.depth = depth

        model = backbone_wrapper.model

        # Freeze backbone completely
        for p in model.parameters():
            p.requires_grad = False

        # Detect register tokens
        self.num_reg = 0
        if hasattr(model, 'reg_token'):
            self.num_reg = model.reg_token.shape[1]
        self.num_prefix = int(getattr(model, 'num_prefix_tokens', 1))

        # Learnable prompt tokens
        self.prompts = nn.Parameter(
            torch.randn(1, n_prompts, self.base_dim) * 0.02
        )

        # For deep prompts: separate prompt per block
        if depth == "deep":
            n_blocks = len(model.blocks) if hasattr(model, 'blocks') else 24
            self.deep_prompts = nn.Parameter(
                torch.randn(1, n_blocks, n_prompts, self.base_dim) * 0.02
            )

        # Store backbone for forward
        self.backbone = model

        # Classification head
        dim = self.spec.feature_dim(feature)
        self.head = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(0.3),
            nn.Linear(hidden, num_classes),
        )

    def _build_input_tokens(self, x):
        """Build the full input token sequence: [CLS, reg, patches] + pos_embed.

        Follows timm's ViT forward logic for DINOv2-reg models:
        - pos_embed only covers patch tokens (not CLS or registers)
        - CLS token and register tokens have their own learned embeddings
        """
        model = self.backbone
        B = x.shape[0]

        # Patch embeddings + positional embeddings
        x = model.patch_embed(x)  # [B, N, D]
        if hasattr(model, 'pos_embed'):
            # timm DINOv2-reg: pos_embed covers patches only
            if model.pos_embed.shape[1] == x.shape[1]:
                x = x + model.pos_embed
            else:
                # Need interpolation (e.g. different img_size)
                x = x + self._interpolate_pos_embed(model.pos_embed, x.shape[1])

        if hasattr(model, 'pos_drop'):
            x = model.pos_drop(x)

        # Prepend CLS token
        cls_token = model.cls_token.expand(B, -1, -1)  # [B, 1, D]
        x = torch.cat([cls_token, x], dim=1)  # [B, 1+N, D]

        # Insert register tokens after CLS
        if self.num_reg > 0 and hasattr(model, 'reg_token'):
            reg_tokens = model.reg_token.expand(B, -1, -1)  # [B, R, D]
            x = torch.cat([x[:, :1, :], reg_tokens, x[:, 1:, :]], dim=1)
            # Result: [B, 1+R+N, D]

        return x

    def _inject_shallow(self, x):
        """Forward with shallow prompts: inject once at the input."""
        B = x.shape[0]
        model = self.backbone

        # Build base token sequence: [CLS, reg, patches] + pos_embed
        tokens = self._build_input_tokens(x)  # [B, 1+R+N, D]

        # Insert prompts after register tokens (before patches)
        # Current: [CLS, reg_0..reg_R, patch_0..patch_N]
        # Target:  [CLS, reg_0..reg_R, prompt_0..prompt_P, patch_0..patch_N]
        prompts = self.prompts.expand(B, -1, -1)  # [B, P, D]
        prefix_len = 1 + self.num_reg  # CLS + registers
        tokens = torch.cat([
            tokens[:, :prefix_len, :],   # CLS + registers
            prompts,                      # learnable prompts
            tokens[:, prefix_len:, :],    # patch tokens
        ], dim=1)

        # Through blocks
        for blk in model.blocks:
            tokens = blk(tokens)

        tokens = model.norm(tokens)  # final LayerNorm
        return tokens

    def _inject_deep(self, x):
        """Forward with deep prompts: re-inject at every block.

        Optimization: instead of modifying attention masks or creating new
        tensors each time, we simply concatenate prompts before each block
        and slice them out after. This is the standard VPT-Deep approach.
        """
        B = x.shape[0]
        model = self.backbone

        # Build base token sequence without prompts
        tokens = self._build_input_tokens(x)  # [B, 1+R+N, D]
        prefix_len = 1 + self.num_reg  # CLS + registers

        # Through blocks with deep prompts
        for i, blk in enumerate(model.blocks):
            # Inject deep prompts at this block
            deep_prompts = self.deep_prompts[:, i, :, :].expand(B, -1, -1)
            tokens = torch.cat([
                tokens[:, :prefix_len, :],   # CLS + registers
                deep_prompts,                  # deep prompts
                tokens[:, prefix_len:, :],     # patch tokens
            ], dim=1)
            tokens = blk(tokens)
            # Remove prompts after block (keep CLS + registers + patches)
            tokens = torch.cat([
                tokens[:, :prefix_len, :],
                tokens[:, prefix_len + self.n_prompts:, :],
            ], dim=1)

        tokens = model.norm(tokens)
        return tokens

    def _interpolate_pos_embed(self, pos_embed, num_patches):
        """Interpolate positional embeddings for different resolution.

        pos_embed is assumed to cover PATCH tokens only (timm DINOv2-reg convention).
        """
        import torch.nn.functional as TF
        orig_N = pos_embed.shape[1]
        dim = pos_embed.shape[-1]
        h_orig = int(orig_N ** 0.5)
        h_new = int(num_patches ** 0.5)
        if h_orig * h_orig != orig_N or h_new * h_new != num_patches:
            # Fallback: just truncate or pad
            if num_patches <= orig_N:
                return pos_embed[:, :num_patches, :]
            else:
                pad = torch.zeros(1, num_patches - orig_N, dim, device=pos_embed.device)
                return torch.cat([pos_embed, pad], dim=1)
        patch_pos = TF.interpolate(
            pos_embed.reshape(1, h_orig, h_orig, dim).permute(0, 3, 1, 2),
            size=(h_new, h_new), mode='bicubic', align_corners=False
        ).permute(0, 2, 3, 1).reshape(1, num_patches, dim)
        return patch_pos

    def forward(self, x):
        if self.depth == "shallow":
            tokens = self._inject_shallow(x)
        else:
            tokens = self._inject_deep(x)

        # Extract features: CLS is token 0, skip register tokens, then patches/prompts
        cls = tokens[:, 0]
        # For shallow: tokens are [CLS, reg, prompts, patches]
        # For deep:    tokens are [CLS, reg, patches] (prompts removed)
        prefix_len = 1 + self.num_reg  # CLS + registers
        if self.depth == "shallow":
            # Skip CLS + registers + prompts to get patch tokens
            patch = tokens[:, prefix_len + self.n_prompts:, :]
        else:
            # Skip CLS + registers to get patch tokens
            patch = tokens[:, prefix_len:, :]

        mean_patch = patch.mean(dim=1)
        if self.feature == "cls":
            feat = cls
        elif self.feature == "mean":
            feat = mean_patch
        else:
            feat = torch.cat([cls, mean_patch], dim=1)

        return self.head(feat)


# =========================================================================== #
# Training loop                                                               #
# =========================================================================== #

def train_vpt(model, train_ds, val_ds, *,
              device="cuda", epochs=100, lr=1e-3, weight_decay=0.01,
              batch_size=32, patience=15, class_weights=None,
              num_workers=0, amp=False):
    """Train VPT model with early stopping on macro-F1."""

    model = model.to(device)

    # Separate param groups: prompts vs. head
    prompt_params = []
    head_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if "head" in name:
                head_params.append(param)
            else:
                prompt_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": prompt_params, "lr": lr, "weight_decay": weight_decay},
        {"params": head_params, "lr": lr * 2, "weight_decay": weight_decay},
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

def run_vpt(backbone_id, feature, size, n_prompts, depth,
            samples, splits, device, epochs=100, lr=1e-3,
            batch_size=32, num_workers=0, amp=False):
    """Run VPT experiment for one backbone x n_prompts x depth config."""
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

        model = VPTModel(backbone_wrapper, n_prompts=n_prompts, depth=depth,
                         feature=feature, num_classes=config.NUM_CLASSES)

        # Count trainable params
        if fold_idx == 0:
            total = sum(p.numel() for p in model.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            trainable_pct = 100.0 * trainable / total
            print(f"[train={trainable:,}/{total:,} ({trainable_pct:.2f}%)]")

        train_tfm = build_train_transform(size, aug="light")
        eval_tfm = build_eval_transform(size)
        train_ds = HistoPatchDataset(samples, transform=train_tfm, indices=tr_idx)
        val_ds = HistoPatchDataset(samples, transform=eval_tfm, indices=va_idx)

        pred_va = train_vpt(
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

    agg = aggregate_cv(fold_metrics)
    agg["dim"] = spec.feature_dim(feature)
    agg["n_prompts"] = n_prompts
    agg["depth"] = depth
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
    ap = argparse.ArgumentParser(description="L2-2: Visual Prompt Tuning on DINOv2")
    ap.add_argument("--backbones", nargs="+",
                    default=["dinov2_vitl14_reg", "dinov2_vitb14_reg", "dinov2_vits14_reg"])
    ap.add_argument("--n_prompts", nargs="+", type=int, default=[5, 10, 20])
    ap.add_argument("--depths", nargs="+", default=["shallow", "deep"],
                    choices=["shallow", "deep"])
    ap.add_argument("--feature", default="cls_mean", choices=["cls", "mean", "cls_mean"])
    ap.add_argument("--size", type=int, default=config.DEFAULT_INPUT_SIZE)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=0,
                    help="DataLoader workers. Use 4 on Linux cloud servers.")
    ap.add_argument("--amp", action="store_true",
                    help="Enable Automatic Mixed Precision")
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

    n_configs = len(args.backbones) * len(args.depths) * len(args.n_prompts)
    print("=" * 90)
    print("L2-2: Visual Prompt Tuning (VPT) on DINOv2")
    print(f"Backbones : {args.backbones}")
    print(f"N_prompts : {args.n_prompts}")
    print(f"Depths    : {args.depths}")
    print(f"Feature   : {args.feature}  |  Size: {args.size}")
    print(f"Epochs    : {args.epochs}  |  LR: {args.lr}  |  Batch: {args.batch_size}")
    print(f"AMP       : {args.amp}  |  Workers: {args.num_workers}")
    print(f"Total configs: {n_configs}")
    print("=" * 90)

    results = []
    out_dir = config.OUTPUTS_DIR / "05_peft_vpt"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"

    for bid in args.backbones:
        get_spec(bid)
        for depth in args.depths:
            for n_p in args.n_prompts:
                t0 = time.time()
                agg = run_vpt(
                    bid, args.feature, args.size, n_p, depth,
                    samples, splits, args.device,
                    epochs=args.epochs, lr=args.lr,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    amp=args.amp,
                )
                elapsed = time.time() - t0
                result_entry = {
                    "backbone": bid,
                    "n_prompts": n_p,
                    "depth": depth,
                    "trainable_pct": round(agg["trainable_pct"], 3),
                    **agg,
                }
                results.append(result_entry)
                print(f"  {bid:<22} p={n_p:<3} {depth:<8}  "
                      f"train%={agg['trainable_pct']:.2f}  "
                      f"macro-F1={agg['macro_f1_mean']:.4f}+-{agg['macro_f1_std']:.3f}  "
                      f"bal-acc={agg['balanced_accuracy_mean']:.4f}+-{agg['balanced_accuracy_std']:.3f}  "
                      f"({elapsed:.1f}s)")

                # Save incrementally
                _save_results(results, out_path)

    # Summary table
    print("\n" + "=" * 90)
    print(f"{'backbone':<22} {'p':>3} {'depth':<8} {'train%':>8} "
          f"{'macro-F1':>16} {'bal-acc':>16}")
    print("-" * 90)
    for r in results:
        print(f"{r['backbone']:<22} {r['n_prompts']:>3} {r['depth']:<8} "
              f"{r['trainable_pct']:>8.2f} "
              f"{r['macro_f1_mean']:>9.4f}+-{r['macro_f1_std']:.3f} "
              f"{r['balanced_accuracy_mean']:>9.4f}+-{r['balanced_accuracy_std']:.3f}")

    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
