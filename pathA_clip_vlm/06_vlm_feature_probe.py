#!/usr/bin/env python
"""VLM visual-tower feature probe: extract Qwen3-VL / Qwen2.5-VL vision
encoder embeddings and train a linear probe / kNN on them.

The generative VLM route (mllm_03) suffered from readout collapse: QLoRA
fine-tuning at lr=5e-4 collapsed to predicting a single class.  But "can't
say it" != "can't see it".  This script bypasses the LLM head entirely,
pulling the frozen visual-tower's patch-level embeddings, mean-pooling them,
and running a simple linear probe (LogisticRegression) + kNN on top.

This is the fastest way to measure whether the VLM's vision encoder actually
separates the 5 H&E classes at 32x32 -- the "true score" of the VLM.

Run:
    # smoke test (2 images, confirm visual tower loads)
    python experiments/mllm_06_vlm_feature_probe.py --vlm qwen3_vl_8b --smoke

    # full 5-fold probe + kNN + OOF output
    python experiments/mllm_06_vlm_feature_probe.py --vlm qwen3_vl_8b --ks 1 5 9 --write-oof
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from histo5 import config
from histo5.utils import set_seed
from histo5.data import scan_samples, load_splits
from histo5.data.splits import default_split_path
from histo5.eval import compute_metrics, aggregate_cv
from histo5.eval.oof import save_oof
from histo5.backbones.vlm import get_vlm_spec


def _extract_visual_features(vlm_id, samples, device):
    """Load VLM, extract visual-tower embeddings for all samples.

    Returns X[N, D] numpy array of L2-normalized visual embeddings.
    """
    import torch
    from PIL import Image
    from histo5.backbones.vlm_runtime import load_vlm

    spec = get_vlm_spec(vlm_id)
    # Use full precision (not 4-bit) to avoid quantization artifacts in features
    model, processor, _ = load_vlm(vlm_id, device=device, four_bit=False)
    model.eval()

    # Find the visual tower
    if hasattr(model, 'model') and hasattr(model.model, 'visual'):
        visual = model.model.visual
    elif hasattr(model, 'visual'):
        visual = model.visual
    elif hasattr(model, 'base_model') and hasattr(model.base_model, 'model'):
        # PEFT-wrapped
        inner = model.base_model.model
        if hasattr(inner, 'model') and hasattr(inner.model, 'visual'):
            visual = inner.model.visual
        elif hasattr(inner, 'visual'):
            visual = inner.visual
        else:
            raise RuntimeError("Cannot find visual tower in PEFT-wrapped model")
    else:
        raise RuntimeError("Cannot find visual tower in model")

    print(f"  Visual tower: {type(visual).__name__}")
    vdim = getattr(visual.config, 'hidden_size', None)
    print(f"  Visual hidden_size: {vdim}")

    all_feats = []
    for i, s in enumerate(samples):
        img = Image.open(s.path).convert("RGB")
        # Resize to standard input size for the VLM
        img = img.resize((448, 448), Image.BILINEAR)

        # Build a minimal prompt to get the processor to encode the image
        msgs = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Describe this image."}
        ]}]
        text = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v)
                  for k, v in inputs.items()}

        with torch.no_grad():
            pixel_values = inputs.get("pixel_values", None)
            image_grid_thw = inputs.get("image_grid_thw", None)

            if pixel_values is not None:
                if image_grid_thw is not None:
                    # Qwen-VL style: visual tower needs grid_thw
                    vout = visual(pixel_values, grid_thw=image_grid_thw)
                else:
                    vout = visual(pixel_values)

                # Handle different output types:
                # - BaseModelOutputWithDeepstackFeatures (Qwen3-VL):
                #     last_hidden_state [N_patches, D]
                #     deepstack_features: list of [N_patches_small, 4096]
                # - plain tensor (other VLMs)
                if hasattr(vout, "last_hidden_state"):
                    # Use last_hidden_state: [N_patches, D]
                    patch_feats = vout.last_hidden_state
                    # Mean-pool over patch tokens -> [D]
                    feat = patch_feats.mean(dim=0)
                elif isinstance(vout, torch.Tensor):
                    feat = vout.mean(dim=0) if vout.dim() > 1 else vout
                else:
                    raise RuntimeError(
                        f"Unexpected visual output type: {type(vout).__name__}")
            else:
                raise RuntimeError("No pixel_values in processor output")

        # L2-normalize
        feat_np = feat.float().cpu().numpy().squeeze()
        norm = np.linalg.norm(feat_np)
        if norm > 1e-8:
            feat_np = feat_np / norm
        all_feats.append(feat_np)

        if (i + 1) % 50 == 0:
            print(f"    Extracted {i+1}/{len(samples)} features")

    X = np.stack(all_feats, axis=0)
    print(f"  Feature matrix: {X.shape}")
    return X


def _proba_to_full(clf, P):
    full = np.zeros((P.shape[0], config.NUM_CLASSES), dtype=np.float32)
    for j, c in enumerate(clf.classes_):
        full[:, int(c)] = P[:, j]
    return full


def linear_probe(X, y, splits):
    # FIX: the pooled ViT features are dominated by a few outlier
    # ("massive-activation") dimensions. Without standardization the LogReg
    # collapses to a single class (macro-F1 0.067) while cosine-kNN is fine.
    # StandardScaler (fit on train only, inside the fold) removes the outlier
    # scaling so the linear probe can actually separate the classes.
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    oof = np.zeros((len(y), config.NUM_CLASSES), dtype=np.float32)
    fold_metrics = []
    for tr, va in splits:
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000, C=1.0, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        oof[va] = _proba_to_full(clf[-1], clf.predict_proba(X[va]))
        fold_metrics.append(compute_metrics(y[va], oof[va].argmax(1)))
    return aggregate_cv(fold_metrics), oof


def knn_probe(X, y, splits, k=5):
    from sklearn.neighbors import KNeighborsClassifier
    oof = np.zeros((len(y), config.NUM_CLASSES), dtype=np.float32)
    fold_metrics = []
    for tr, va in splits:
        clf = KNeighborsClassifier(n_neighbors=k, metric="cosine")
        clf.fit(X[tr], y[tr])
        oof[va] = _proba_to_full(clf, clf.predict_proba(X[va]))
        fold_metrics.append(compute_metrics(y[va], oof[va].argmax(1)))
    return aggregate_cv(fold_metrics), oof


def main():
    ap = argparse.ArgumentParser(description="VLM visual-tower feature probe")
    ap.add_argument("--vlm", required=True, help="VLM id (e.g. qwen3_vl_8b)")
    ap.add_argument("--smoke", action="store_true",
                    help="Only extract 2 images to confirm visual tower works")
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 5, 9],
                    help="k values for kNN probe")
    ap.add_argument("--write-oof", action="store_true",
                    help="Persist OOF probs for ensemble fusion")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    set_seed(config.DEFAULT_SEED)
    config.ensure_dirs()

    spec = get_vlm_spec(args.vlm)
    print(f"VLM: {spec.display_name} (family={spec.family})")

    spath = default_split_path(config.DEFAULT_N_SPLITS, config.DEFAULT_SEED)
    samples, splits, _ = load_splits(spath)

    if args.smoke:
        samples = samples[:2]
        print(f"SMOKE: using {len(samples)} samples")

    y = np.array([s.label for s in samples])
    filenames = [s.filename for s in samples]

    print("Extracting visual-tower features...")
    X = _extract_visual_features(args.vlm, samples, args.device)

    if args.smoke:
        print(f"SMOKE OK: feature dim={X.shape[1]}, samples={X.shape[0]}")
        print("Visual tower extraction works! Run without --smoke for full evaluation.")
        return

    results = []
    print(f"{'method':<20}{'k':>4}{'macro-F1':>16}{'bal-acc':>16}")
    print("-" * 56)

    # Linear probe
    agg, oof_lr = linear_probe(X, y, splits)
    print(f"{'linear_probe':<20}{'-':>4}"
          f"{agg['macro_f1_mean']:>9.4f}+-{agg['macro_f1_std']:.3f}"
          f"{agg['balanced_accuracy_mean']:>9.4f}+-{agg['balanced_accuracy_std']:.3f}")
    results.append({
        "vlm": args.vlm, "method": "linear_probe", "k": None,
        **{k: agg[k] for k in agg}, "dim": X.shape[1]
    })

    if args.write_oof:
        save_oof(f"vlmprobe_{args.vlm}", oof_probs=oof_lr, labels=y,
                 filenames=filenames,
                 meta={"method": "vlm_visual_probe", "vlm": args.vlm,
                       "readout": "linear", "macro_f1": agg["macro_f1_mean"]})

    # kNN probes
    for k in args.ks:
        agg_k, oof_k = knn_probe(X, y, splits, k=k)
        print(f"{'knn':<20}{k:>4}"
              f"{agg_k['macro_f1_mean']:>9.4f}+-{agg_k['macro_f1_std']:.3f}"
              f"{agg_k['balanced_accuracy_mean']:>9.4f}+-{agg_k['balanced_accuracy_std']:.3f}")
        results.append({
            "vlm": args.vlm, "method": "knn", "k": k,
            **{k_: agg_k[k_] for k_ in agg_k}, "dim": X.shape[1]
        })
        if args.write_oof and k == args.ks[-1]:
            save_oof(f"vlmprobe_{args.vlm}_knn{k}", oof_probs=oof_k, labels=y,
                     filenames=filenames,
                     meta={"method": "vlm_visual_probe", "vlm": args.vlm,
                           "readout": f"knn_{k}", "macro_f1": agg_k["macro_f1_mean"]})

    out = config.OUTPUTS_DIR / "mllm_06_vlm_probe"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nResults saved to {out / 'results.json'}")


if __name__ == "__main__":
    main()
