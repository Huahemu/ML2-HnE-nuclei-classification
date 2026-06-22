#!/usr/bin/env python
"""L1: frozen DINOv2 features + lightweight trainable heads (plan §4, step 5).

Heads tested (all on *cached* frozen features, so no GPU needed for the
backbone forward pass):

  1. **MLP**  – 1 or 2 hidden layers + GELU + Dropout + LayerNorm.
  2. **Attention-pooling** – a learnable query attends to patch tokens,
     then a linear classifier on the pooled vector.  More expressive than
     mean-pool for pathology textures.
  3. **Cosine / Prototypical** – learnable class prototypes + temperature-
     scaled cosine similarity.  Few-shot friendly.

All heads are trained with PyTorch (AdamW, cosine LR schedule, early
stopping on the validation fold).  Results are reported as macro-F1 and
balanced accuracy (mean ± std over 5-fold CV).

Usage:
    python experiments/03_heads.py \
        --backbones dinov2_vitl14_reg dinov2_vitb14_reg \
        --heads mlp attn cosine \
        --feature cls_mean --device cuda

Requires: torch (for head training), the frozen feature cache from
experiments/01_linear_probe.py, and scikit-learn for metrics.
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
from histo5.data import scan_samples, load_splits                     # noqa: E402
from histo5.data.splits import default_split_path, make_stratified_kfold, save_splits  # noqa: E402
from histo5.data.transforms import build_eval_transform, transform_id  # noqa: E402
from histo5.features import FeatureCache, extract_features            # noqa: E402
from histo5.backbones import load_backbone, get_spec                  # noqa: E402
from histo5.eval import compute_metrics, aggregate_cv                 # noqa: E402


# =========================================================================== #
# Head implementations (pure PyTorch, small enough to train on CPU if needed)  #
# =========================================================================== #

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


class MLPHead(nn.Module):
    """1- or 2-hidden-layer MLP with GELU, Dropout, LayerNorm."""

    def __init__(self, dim: int, num_classes: int = 5,
                 hidden: int = 256, n_layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        layers = []
        in_dim = dim
        for _ in range(n_layers):
            layers += [
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.LayerNorm(hidden),
                nn.Dropout(dropout),
            ]
            in_dim = hidden
        layers.append(nn.Linear(hidden, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class AttentionPoolHead(nn.Module):
    """Attention-pooling: learnable query attends to the feature, then classify.

    The input is a single feature vector (not patch tokens).  We project both
    the input and a learnable query into a shared hidden space, compute
    scaled dot-product attention, and classify the pooled output.
    """

    def __init__(self, dim: int, num_classes: int = 5,
                 hidden: int = 256, n_queries: int = 4,
                 dropout: float = 0.2):
        super().__init__()
        self.n_queries = n_queries
        self.query_proj = nn.Linear(dim, hidden)
        self.key_proj = nn.Linear(dim, hidden)
        self.value_proj = nn.Linear(dim, hidden)
        self.query_bias = nn.Parameter(torch.randn(n_queries, hidden) * 0.02)
        self.scale = hidden ** -0.5
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden * n_queries),
            nn.Dropout(dropout),
            nn.Linear(hidden * n_queries, num_classes),
        )

    def forward(self, x):
        # x: [B, D]
        B = x.shape[0]
        # Create Q queries: project x then add learnable bias
        q = self.query_proj(x).unsqueeze(1) + self.query_bias.unsqueeze(0)  # [B, Q, H]
        k = self.key_proj(x).unsqueeze(1)          # [B, 1, H]
        v = self.value_proj(x).unsqueeze(1)        # [B, 1, H]

        attn = (q @ k.transpose(-2, -1)) * self.scale     # [B, Q, 1]
        attn = attn.softmax(dim=-1)
        pooled = (attn @ v).squeeze(2)                    # [B, Q, H]
        pooled = pooled.reshape(B, -1)                     # [B, Q*H]
        return self.out_proj(pooled)


class CosinePrototypeHead(nn.Module):
    """Cosine classifier: learnable per-class prototypes + temperature.

    Features are L2-normalized, then cosine similarity with learnable
    prototypes is computed. Temperature scales the logits. Very few-shot
    friendly because the decision boundaries are angular.
    """

    def __init__(self, dim: int, num_classes: int = 5,
                 temperature: float = 0.07):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
        self.log_temp = nn.Parameter(torch.tensor(1.0 / temperature).log())

    def forward(self, x):
        x_norm = F.normalize(x, dim=-1)
        p_norm = F.normalize(self.prototypes, dim=-1)
        temp = self.log_temp.exp().clamp(min=0.01, max=100.0)
        logits = x_norm @ p_norm.T * temp
        return logits


# =========================================================================== #
# Training & evaluation loop                                                  #
# =========================================================================== #

HEAD_REGISTRY = {
    "mlp": MLPHead,
    "attn": AttentionPoolHead,
    "cosine": CosinePrototypeHead,
}


def train_head(head, X_tr, y_tr, X_va, y_va, *,
               device="cuda", epochs=200, lr=1e-3, weight_decay=0.01,
               batch_size=256, patience=20, class_weights=None):
    """Train a head with AdamW, cosine LR, early stopping on val macro-F1."""

    head = head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
    X_va_t = torch.tensor(X_va, dtype=torch.float32, device=device)
    y_va_t = torch.tensor(y_va, dtype=torch.long, device=device)

    ds = TensorDataset(X_tr_t, y_tr_t)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    if class_weights is not None:
        cw = torch.tensor(class_weights, dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=cw)
    else:
        loss_fn = nn.CrossEntropyLoss()

    best_f1 = -1.0
    best_state = None
    wait = 0

    for epoch in range(epochs):
        head.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = head(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # ---- val ----
        head.eval()
        with torch.no_grad():
            logits_va = head(X_va_t)
            pred_va = logits_va.argmax(dim=1).cpu().numpy()
        from sklearn.metrics import f1_score
        f1 = f1_score(y_va, pred_va, average="macro", zero_division=0)

        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    # Restore best
    if best_state is not None:
        head.load_state_dict(best_state)
    head = head.to(device)
    head.eval()
    with torch.no_grad():
        pred_va = head(X_va_t).argmax(dim=1).cpu().numpy()
    return pred_va


# =========================================================================== #
# Feature cache loader                                                         #
# =========================================================================== #

def get_features(backbone_id, feature, size, samples, device):
    """Return cached [N,D] features for all samples (extract once)."""
    cache = FeatureCache()
    tid = transform_id(size, "eval")
    key = cache.make_key(backbone_id, tid, feature, "all")
    if cache.has(key):
        return cache.load(key)
    backbone = load_backbone(backbone_id, device=device, feature=feature,
                             img_size=size)
    tfm = build_eval_transform(size)
    bundle = extract_features(backbone, samples, tfm, device=device,
                              meta={"backbone": backbone_id, "feature": feature, "size": size})
    cache.save(key, bundle)
    return bundle


# =========================================================================== #
# Main experiment loop                                                        #
# =========================================================================== #

def run_head_on_backbone(head_name, backbone_id, feature, size,
                         samples, splits, device, epochs=200, lr=1e-3):
    """Train and evaluate one head type on one backbone, 5-fold CV."""
    bundle = get_features(backbone_id, feature, size, samples, device)
    X, y = bundle.X, bundle.labels

    # Compute balanced class weights
    from sklearn.utils.class_weight import compute_class_weight
    cw = compute_class_weight("balanced", classes=np.arange(config.NUM_CLASSES), y=y)

    fold_metrics = []
    for fold_idx, (tr, va) in enumerate(splits):
        head_cls = HEAD_REGISTRY[head_name]
        head = head_cls(dim=X.shape[1], num_classes=config.NUM_CLASSES)

        pred_va = train_head(
            head, X[tr], y[tr], X[va], y[va],
            device=device, epochs=epochs, lr=lr,
            class_weights=cw.tolist(),
        )
        fold_metrics.append(compute_metrics(y[va], pred_va))

    agg = aggregate_cv(fold_metrics)
    agg["dim"] = bundle.dim
    agg["head"] = head_name
    return agg


def main():
    ap = argparse.ArgumentParser(description="L1: lightweight trainable heads on frozen features")
    ap.add_argument("--backbones", nargs="+",
                    default=["dinov2_vitl14_reg", "dinov2_vitb14_reg", "dinov2_vits14_reg"])
    ap.add_argument("--heads", nargs="+",
                    default=["mlp", "attn", "cosine"],
                    choices=list(HEAD_REGISTRY.keys()))
    ap.add_argument("--feature", default="cls_mean", choices=["cls", "mean", "cls_mean"])
    ap.add_argument("--size", type=int, default=config.DEFAULT_INPUT_SIZE)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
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

    print("=" * 80)
    print("L1: Lightweight trainable heads on frozen DINOv2 features")
    print(f"Backbones : {args.backbones}")
    print(f"Heads     : {args.heads}")
    print(f"Feature   : {args.feature}")
    print(f"Size      : {args.size}")
    print(f"Device    : {args.device}")
    print(f"Epochs    : {args.epochs}, LR: {args.lr}")
    print("=" * 80)

    results = []

    for bid in args.backbones:
        get_spec(bid)  # validate id
        for head_name in args.heads:
            t0 = time.time()
            agg = run_head_on_backbone(
                head_name, bid, args.feature, args.size,
                samples, splits, args.device,
                epochs=args.epochs, lr=args.lr,
            )
            elapsed = time.time() - t0
            results.append({
                "backbone": bid,
                "head": head_name,
                **agg,
            })
            print(f"  {bid:<22} {head_name:<8}  "
                  f"dim={agg['dim']:>5}  "
                  f"macro-F1={agg['macro_f1_mean']:.4f}+-{agg['macro_f1_std']:.3f}  "
                  f"bal-acc={agg['balanced_accuracy_mean']:.4f}+-{agg['balanced_accuracy_std']:.3f}  "
                  f"({elapsed:.1f}s)")

    # ---- Summary table ----
    print("\n" + "=" * 80)
    print(f"{'backbone':<22} {'head':<8} {'dim':>5} {'macro-F1':>16} {'bal-acc':>16}")
    print("-" * 80)
    for r in results:
        print(f"{r['backbone']:<22} {r['head']:<8} {r['dim']:>5} "
              f"{r['macro_f1_mean']:>9.4f}+-{r['macro_f1_std']:.3f} "
              f"{r['balanced_accuracy_mean']:>9.4f}+-{r['balanced_accuracy_std']:.3f}")

    # Save results
    out_dir = config.OUTPUTS_DIR / "03_heads"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"
    # Convert non-serializable types
    serializable = []
    for r in results:
        sr = {}
        for k, v in r.items():
            if isinstance(v, (np.integer, np.floating)):
                v = float(v)
            elif isinstance(v, (np.ndarray,)):
                v = v.tolist()
            sr[k] = v
        serializable.append(sr)
    out_path.write_text(json.dumps(serializable, indent=2))
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
