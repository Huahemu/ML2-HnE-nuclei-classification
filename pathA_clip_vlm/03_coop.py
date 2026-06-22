#!/usr/bin/env python
"""CoOp-style prompt learning on a CLIP-family model (plan MLLM §3.3).

Idea: keep BOTH encoders frozen; learn a small set of continuous "context"
vectors prepended to each class's token embedding, so the text prompt itself is
optimized from the 50 images/class. ~few-thousand trainable params — ideal for
few-shot, and the signature multimodal few-shot method.

The learnable-context injection is implemented for the **open_clip** text tower
(covers clip_vitl14, openclip_vitl14_laion2b, quiltnet_b32, biomedclip). For the
de-anonymized class names, run ``mllm_01 --identify`` first; CoOp then optimizes
the *context* around those names. Image features are frozen + cached, so each
fold trains in seconds.

Run:
    HF_ENDPOINT=https://hf-mirror.com python experiments/mllm_02_coop_prompt.py \
        --backbone quiltnet_b32 --n-ctx 16 --epochs 80 --write-oof
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from histo5 import config                                              # noqa: E402
from histo5.utils import set_seed                                      # noqa: E402
from histo5.data import scan_samples, load_splits                     # noqa: E402
from histo5.data.splits import default_split_path, make_stratified_kfold, save_splits  # noqa: E402
from histo5.data.transforms import build_eval_transform, transform_id  # noqa: E402
from histo5.features import FeatureCache, extract_features            # noqa: E402
from histo5.backbones.clip import load_clip, get_clip_spec            # noqa: E402
from histo5.eval import compute_metrics, aggregate_cv                 # noqa: E402
from histo5.eval.oof import save_oof                                  # noqa: E402
from histo5.text import semantic_names                                # noqa: E402


def get_or_make_split():
    path = default_split_path(config.DEFAULT_N_SPLITS, config.DEFAULT_SEED)
    if path.exists():
        return load_splits(path)
    samples = scan_samples()
    labels = [s.label for s in samples]
    splits = make_stratified_kfold(labels, config.DEFAULT_N_SPLITS, config.DEFAULT_SEED)
    save_splits(samples, splits, path, n_splits=config.DEFAULT_N_SPLITS, seed=config.DEFAULT_SEED)
    return samples, splits, {}


class PromptLearner:
    """Learnable CoOp context + frozen class-name token embeddings (open_clip).

    Builds, once per class, the frozen ``[SOS]`` prefix and ``[name + EOS + pad]``
    suffix token embeddings, and a single shared learnable ``ctx`` block of
    ``n_ctx`` vectors inserted between them (CoOp "unified" variant).
    """

    def __init__(self, model, classnames, n_ctx=16):
        import torch

        backend = model.spec.backend
        if backend != "open_clip":
            raise NotImplementedError(
                f"CoOp here supports the open_clip text tower; backbone "
                f"{model.spec.id!r} uses backend {backend!r}. Use an open_clip "
                f"model (clip_vitl14 / quiltnet_b32 / biomedclip / "
                f"openclip_vitl14_laion2b).")

        self.oc = model.model                       # underlying open_clip model
        self.tokenizer = model.tokenizer
        self.classnames = list(classnames)
        self.n_ctx = n_ctx
        self.device = next(self.oc.parameters()).device
        self.dtype = torch.float32                  # model is loaded in fp32

        width = self.oc.token_embedding.weight.shape[1]
        self.ctx = torch.nn.Parameter(
            0.02 * torch.randn(n_ctx, width, dtype=self.dtype, device=self.device))

        # "X X ... X classname." — the X tokens are placeholders we overwrite.
        ctx_init = " ".join(["X"] * n_ctx)
        prompts = [f"{ctx_init} {name}." for name in self.classnames]
        tokenized = self.tokenizer(prompts).to(self.device)            # [C, L]
        with torch.no_grad():
            emb = self.oc.token_embedding(tokenized).to(self.dtype)    # [C, L, W]
        self.token_prefix = emb[:, :1, :]                              # [C,1,W] SOS
        self.token_suffix = emb[:, 1 + n_ctx:, :]                      # [C,*,W]
        self.tokenized_prompts = tokenized

    def parameters(self):
        return [self.ctx]

    def text_features(self):
        import torch
        import torch.nn.functional as F

        C = len(self.classnames)
        ctx = self.ctx.unsqueeze(0).expand(C, -1, -1)                  # [C,n_ctx,W]
        x = torch.cat([self.token_prefix, ctx, self.token_suffix], dim=1)  # [C,L,W]
        x = x + self.oc.positional_embedding.to(self.dtype)
        x = x.permute(1, 0, 2)                                         # NLD->LND
        x = self.oc.transformer(x, attn_mask=self.oc.attn_mask)
        x = x.permute(1, 0, 2)                                         # LND->NLD
        x = self.oc.ln_final(x).to(self.dtype)
        pooled = x[torch.arange(C), self.tokenized_prompts.argmax(dim=-1)]
        tp = self.oc.text_projection
        feat = pooled @ tp if torch.is_tensor(tp) else tp(pooled)
        return F.normalize(feat, dim=-1)


def train_one_fold(model, image_feats, y, tr, va, n_ctx, epochs, lr):
    import torch
    learner = PromptLearner(model, _classnames(), n_ctx=n_ctx)
    opt = torch.optim.AdamW(learner.parameters(), lr=lr, weight_decay=1e-3)
    dev = learner.device
    Xtr = torch.tensor(image_feats[tr], dtype=torch.float32, device=dev)
    ytr = torch.tensor(y[tr], dtype=torch.long, device=dev)
    Xva = torch.tensor(image_feats[va], dtype=torch.float32, device=dev)
    scale = model.logit_scale.to(dev)
    for _ in range(epochs):
        opt.zero_grad()
        tw = learner.text_features()                 # [C, D]
        logits = scale * Xtr @ tw.t()                # [Ntr, C]
        loss = torch.nn.functional.cross_entropy(logits, ytr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        tw = learner.text_features()
        val_logits = scale * Xva @ tw.t()
        probs = torch.softmax(val_logits, dim=1).cpu().numpy()
    return compute_metrics(y[va], probs.argmax(1)), probs


def _classnames():
    """Use de-anonymized names if available, else the raw Class_X tokens."""
    sem = semantic_names()
    # CoOp wants single-token-ish names; collapse phrases to their head noun.
    return [s.split()[-1] if s.split() else s for s in sem]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="clip_vitl14")
    ap.add_argument("--n-ctx", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--size", type=int, default=config.DEFAULT_INPUT_SIZE)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--write-oof", action="store_true")
    args = ap.parse_args()

    set_seed(config.DEFAULT_SEED)
    config.ensure_dirs()
    get_clip_spec(args.backbone)
    samples, splits, _ = get_or_make_split()
    y = np.array([s.label for s in samples])
    filenames = [s.filename for s in samples]

    model = load_clip(args.backbone, device=args.device)
    cache = FeatureCache()
    key = cache.make_key(args.backbone, transform_id(args.size, "eval"), "embed", "all")
    if cache.has(key):
        bundle = cache.load(key)
    else:
        tfm = build_eval_transform(args.size, mean=model.image_mean, std=model.image_std)
        bundle = extract_features(model, samples, tfm, device=args.device)
        cache.save(key, bundle)
    X = bundle.X

    oof = np.zeros((len(y), config.NUM_CLASSES), dtype=np.float32)
    fold_metrics = []
    for tr, va in splits:
        m, probs = train_one_fold(model, X, y, tr, va, args.n_ctx, args.epochs, args.lr)
        oof[va] = probs
        fold_metrics.append(m)
    agg = aggregate_cv(fold_metrics)
    print(f"CoOp[{args.backbone}] names={_classnames()}")
    print(f"  macro-F1={agg['macro_f1_mean']:.4f}+-{agg['macro_f1_std']:.3f} "
          f"bal-acc={agg['balanced_accuracy_mean']:.4f}+-{agg['balanced_accuracy_std']:.3f}")

    if args.write_oof:
        save_oof(f"coop_{args.backbone}", oof_probs=oof, labels=y, filenames=filenames,
                 meta={"method": "coop", "backbone": args.backbone,
                       "n_ctx": args.n_ctx, "macro_f1": agg["macro_f1_mean"]})

    out = config.OUTPUTS_DIR / "mllm_02_coop"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(
        {"backbone": args.backbone, "n_ctx": args.n_ctx, **agg}, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
