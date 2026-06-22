#!/usr/bin/env python
"""CLIP-family baseline: linear probe + zero-shot concept identification.

Two things per backbone (plan MLLM §3, §7):
  1. **Linear probe** on frozen CLIP *image* embeddings (5-fold CV) — the same
     pipeline as the DINOv2 route, so numbers are directly comparable. Persists
     out-of-fold softmax probabilities for the ensemble, and (with --test-dir)
     a test-set submission from a probe refit on all 250 images.
  2. **Concept identification** — embed a bank of H&E tissue concepts with the
     *text* tower, build a class prototype per ``Class_X`` from its images, and
     report each class's nearest concepts. This de-anonymizes the labels (a
     unique concept per class is persisted to ``artifacts/outputs/semantics.json``)
     and feeds the zero-shot / SFT / RAG prompts and the error analysis.

Requires torch + open_clip / transformers (+ `conch`/`musk` for those) +
scikit-learn and network/weights. Torch-free pieces are covered by tests.

Run:
    HF_ENDPOINT=https://hf-mirror.com python experiments/mllm_01_clip_probe.py \
        --backbones conch musk plip biomedclip quiltnet_b32 clip_vitl14 \
        --identify --write-oof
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
from histo5.data.dataset import scan_test_dir                         # noqa: E402
from histo5.data.splits import default_split_path, make_stratified_kfold, save_splits  # noqa: E402
from histo5.data.transforms import build_eval_transform, transform_id  # noqa: E402
from histo5.features import FeatureCache, extract_features            # noqa: E402
from histo5.backbones.clip import load_clip, get_clip_spec            # noqa: E402
from histo5.eval import compute_metrics, aggregate_cv                 # noqa: E402
from histo5.eval.oof import save_oof                                  # noqa: E402
from histo5.eval.submission import write_submission                  # noqa: E402
from histo5.text import (build_concept_bank, class_prototypes,         # noqa: E402
                         identify_classes_by_concepts, save_semantics)


def get_or_make_split():
    path = default_split_path(config.DEFAULT_N_SPLITS, config.DEFAULT_SEED)
    if path.exists():
        return load_splits(path)
    samples = scan_samples()
    labels = [s.label for s in samples]
    splits = make_stratified_kfold(labels, config.DEFAULT_N_SPLITS, config.DEFAULT_SEED)
    save_splits(samples, splits, path, n_splits=config.DEFAULT_N_SPLITS, seed=config.DEFAULT_SEED)
    return samples, splits, {}


def get_image_features(clip_id, size, samples, device, split_tag="all"):
    """Cache + return L2-normalized CLIP image embeddings for ``samples``."""
    cache = FeatureCache()
    tid = transform_id(size, "eval")
    key = cache.make_key(clip_id, tid, "embed", split_tag)
    if cache.has(key):
        return cache.load(key), None
    model = load_clip(clip_id, device=device)
    # CLIP-family models use their own normalization, not ImageNet's.
    tfm = build_eval_transform(size, mean=model.image_mean, std=model.image_std)
    bundle = extract_features(model, samples, tfm, device=device,
                              meta={"backbone": clip_id, "feature": "embed",
                                    "size": size, "split": split_tag})
    cache.save(key, bundle)
    return bundle, model


def _proba_to_full(clf, P):
    """Map a classifier's predict_proba columns to canonical 0..C-1 order."""
    full = np.zeros((P.shape[0], config.NUM_CLASSES), dtype=np.float32)
    for j, c in enumerate(clf.classes_):
        full[:, int(c)] = P[:, j]
    return full


def linear_probe(bundle, splits, test_X=None):
    """5-fold CV linear probe; returns (agg, oof_probs[N,C], test_probs|None)."""
    from sklearn.linear_model import LogisticRegression
    X, y = bundle.X, bundle.labels
    oof = np.zeros((len(y), config.NUM_CLASSES), dtype=np.float32)
    fold_metrics = []
    for tr, va in splits:
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
        clf.fit(X[tr], y[tr])
        oof[va] = _proba_to_full(clf, clf.predict_proba(X[va]))
        fold_metrics.append(compute_metrics(y[va], oof[va].argmax(1)))
    agg = aggregate_cv(fold_metrics)
    agg["dim"] = bundle.dim

    test_probs = None
    if test_X is not None:
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
        clf.fit(X, y)
        test_probs = _proba_to_full(clf, clf.predict_proba(test_X))
    return agg, oof, test_probs


def identify_classes(model, bundle, backbone_id, persist=True):
    """Use the text tower to guess what each anonymized class is, and persist it."""
    names, prompts_per_concept = build_concept_bank()
    concept_vecs = []
    for prompts in prompts_per_concept:
        te = model.encode_text(prompts)             # [P, D]
        concept_vecs.append(te.mean(0).detach().cpu().numpy())
    concept_feats = np.stack(concept_vecs, axis=0)  # [K, D]
    protos = class_prototypes(bundle.X, bundle.labels, config.NUM_CLASSES)
    ranked = identify_classes_by_concepts(protos, concept_feats, names, topk=3)
    if persist:
        chosen = _assign_unique(ranked)
        sem = [chosen[c].replace("_", " ") for c in range(config.NUM_CLASSES)]
        save_semantics(sem, backbone=backbone_id,
                       ranked=[[(n, float(s)) for n, s in r] for r in ranked])
    return ranked


def _assign_unique(ranked):
    triples = sorted(((s, c, n) for c, lst in enumerate(ranked) for n, s in lst),
                     reverse=True)
    chosen, used = {}, set()
    for s, c, n in triples:
        if c in chosen or n in used:
            continue
        chosen[c], _ = n, used.add(n)
    for c, lst in enumerate(ranked):
        chosen.setdefault(c, lst[0][0] if lst else f"class_{c}")
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+",
                    default=["clip_vitl14", "plip", "biomedclip", "quiltnet_b32"])
    ap.add_argument("--size", type=int, default=config.DEFAULT_INPUT_SIZE)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--identify", action="store_true",
                    help="also run text-tower concept identification per class")
    ap.add_argument("--write-oof", action="store_true",
                    help="persist OOF (+test) probs to artifacts/outputs/oof")
    ap.add_argument("--test-dir", default=None, help="released test image dir")
    ap.add_argument("--submit", default=None,
                    help="write a submission.csv from the first backbone's probe")
    args = ap.parse_args()

    set_seed(config.DEFAULT_SEED)
    config.ensure_dirs()
    samples, splits, _ = get_or_make_split()
    y = np.array([s.label for s in samples])
    filenames = [s.filename for s in samples]
    test_samples = scan_test_dir(Path(args.test_dir)) if args.test_dir else None

    results = []
    print(f"{'backbone':<26}{'dim':>6}{'macro-F1':>16}{'bal-acc':>16}")
    print("-" * 64)
    for bid in args.backbones:
        get_clip_spec(bid)  # validate id early
        bundle, model = get_image_features(bid, args.size, samples, args.device)

        test_X = test_fn = None
        if test_samples is not None:
            tb, _ = get_image_features(bid, args.size, test_samples, args.device,
                                       split_tag="test")
            test_X, test_fn = tb.X, [s.filename for s in test_samples]

        agg, oof, test_probs = linear_probe(bundle, splits, test_X=test_X)
        print(f"{bid:<26}{agg['dim']:>6}"
              f"{agg['macro_f1_mean']:>9.4f}+-{agg['macro_f1_std']:.3f}"
              f"{agg['balanced_accuracy_mean']:>9.4f}+-{agg['balanced_accuracy_std']:.3f}")
        results.append({"backbone": bid, **{k: agg[k] for k in agg if k != "dim"},
                        "dim": agg["dim"]})

        if args.write_oof:
            save_oof(f"clipprobe_{bid}", oof_probs=oof, labels=y, filenames=filenames,
                     test_probs=test_probs, test_filenames=test_fn,
                     meta={"method": "clip_linear_probe", "backbone": bid,
                           "macro_f1": agg["macro_f1_mean"]})
        if args.submit and bid == args.backbones[0] and test_probs is not None:
            write_submission(test_fn, [config.CLASS_NAMES[i] for i in test_probs.argmax(1)],
                             args.submit)
            print(f"  wrote submission -> {args.submit}")

        if args.identify:
            if model is None:                      # features were cached; reload tower
                model = load_clip(bid, device=args.device)
            ranked = identify_classes(model, bundle, bid,
                                      persist=(bid == args.backbones[0]))
            for c, concepts in enumerate(ranked):
                pretty = ", ".join(f"{n}({s:.2f})" for n, s in concepts)
                print(f"    {config.CLASS_NAMES[c]} ~ {pretty}")

    out = config.OUTPUTS_DIR / "mllm_01_clip_probe"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
