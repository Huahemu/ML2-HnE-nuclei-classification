#!/usr/bin/env python
"""G0 — CLIP-family zero-shot classification (training-free lower bound).

Pipeline (plan §3.0 / LLM_PATH §3-G0):
  1. De-anonymize the labels: build a class prototype per ``Class_X`` from its
     50 images and match it to the nearest H&E concept with the *text* tower.
  2. Turn each class's concept(s) into a prompt-ensembled zero-shot weight vector.
  3. Score every image by scaled cosine similarity -> softmax -> argmax.

Because zero-shot is training-free, the "OOF" predictions are simply the
predictions over all 250 labeled images (no fold leakage). We still report the
5-fold val breakdown for comparability and persist softmax probabilities so the
ensemble script can fuse this with the probe / CoOp / VLM routes.

Run (after downloading the CLIP weights):
    HF_ENDPOINT=https://hf-mirror.com \
    python experiments/mllm_00_zeroshot.py \
        --backbones conch musk plip biomedclip quiltnet_b32 clip_vitl14 \
        --write-oof
Optionally predict the released test set and write a submission:
    python experiments/mllm_00_zeroshot.py --backbones conch \
        --test-dir datasets/test --submit submissions/zeroshot_conch.csv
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
from histo5.data.splits import (default_split_path, make_stratified_kfold,  # noqa: E402
                                save_splits)
from histo5.data.transforms import build_eval_transform, transform_id  # noqa: E402
from histo5.features import FeatureCache, extract_features            # noqa: E402
from histo5.backbones.clip import load_clip, get_clip_spec            # noqa: E402
from histo5.eval import compute_metrics, aggregate_cv, format_report  # noqa: E402
from histo5.eval.oof import save_oof                                  # noqa: E402
from histo5.eval.submission import write_submission                  # noqa: E402
from histo5.text import (build_concept_bank, build_prompts,           # noqa: E402
                         class_prototypes, identify_classes_by_concepts,
                         save_semantics, semantic_names, PROMPT_TEMPLATES)


def get_or_make_split():
    path = default_split_path(config.DEFAULT_N_SPLITS, config.DEFAULT_SEED)
    if path.exists():
        return load_splits(path)
    samples = scan_samples()
    labels = [s.label for s in samples]
    splits = make_stratified_kfold(labels, config.DEFAULT_N_SPLITS, config.DEFAULT_SEED)
    save_splits(samples, splits, path, n_splits=config.DEFAULT_N_SPLITS,
                seed=config.DEFAULT_SEED)
    return samples, splits, {}


def get_image_features(clip_id, size, samples, device, split_tag="all"):
    """Cache + return L2-normalized CLIP image embeddings for ``samples``."""
    cache = FeatureCache()
    tid = transform_id(size, "eval")
    key = cache.make_key(clip_id, tid, "embed", split_tag)
    if cache.has(key):
        return cache.load(key)
    model = load_clip(clip_id, device=device)
    tfm = build_eval_transform(size, mean=model.image_mean, std=model.image_std)
    bundle = extract_features(model, samples, tfm, device=device,
                              meta={"backbone": clip_id, "feature": "embed",
                                    "size": size, "split": split_tag})
    cache.save(key, bundle)
    return bundle


def identify_and_persist(model, bundle, backbone_id):
    """Concept-retrieval de-anonymization; persist the per-class guess to disk."""
    names, prompts_per_concept = build_concept_bank()
    concept_vecs = []
    for prompts in prompts_per_concept:
        te = model.encode_text(prompts)
        concept_vecs.append(te.mean(0).detach().cpu().numpy())
    concept_feats = np.stack(concept_vecs, axis=0)
    protos = class_prototypes(bundle.X, bundle.labels, config.NUM_CLASSES)
    ranked = identify_classes_by_concepts(protos, concept_feats, names, topk=3)
    # Greedy unique assignment so two classes don't grab the same concept.
    best = _assign_unique(ranked, names)
    sem = [best[c].replace("_", " ") for c in range(config.NUM_CLASSES)]
    save_semantics(sem, backbone=backbone_id,
                   ranked=[[(n, float(s)) for n, s in r] for r in ranked])
    return sem, ranked


def _assign_unique(ranked, names):
    """Pick one concept per class, preferring high similarity, no duplicates."""
    # Flatten (class, concept, score), sort desc, greedily assign.
    triples = []
    for c, lst in enumerate(ranked):
        for n, s in lst:
            triples.append((s, c, n))
    triples.sort(reverse=True)
    chosen = {}
    used = set()
    for s, c, n in triples:
        if c in chosen or n in used:
            continue
        chosen[c] = n
        used.add(n)
    # Any class still unassigned -> its top concept (even if duplicate).
    for c, lst in enumerate(ranked):
        chosen.setdefault(c, lst[0][0] if lst else f"class {c}")
    return chosen


def _softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def zeroshot_probs(model, X, sem_names):
    """Prompt-ensembled zero-shot softmax probabilities ``[N, C]``."""
    import torch
    prompts_per_class = [build_prompts([name], PROMPT_TEMPLATES) for name in sem_names]
    W = model.build_zeroshot_classifier(prompts_per_class)        # [C, D] torch
    W = W.detach().cpu().numpy().astype(np.float32)
    scale = float(model.logit_scale.detach().cpu().numpy()) \
        if hasattr(model.logit_scale, "detach") else float(model.logit_scale)
    logits = scale * (np.asarray(X, dtype=np.float32) @ W.T)       # [N, C]
    return _softmax(logits, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+",
                    default=["conch", "plip", "biomedclip", "quiltnet_b32", "clip_vitl14"])
    ap.add_argument("--size", type=int, default=config.DEFAULT_INPUT_SIZE)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reuse-semantics", action="store_true",
                    help="use the persisted semantics.json instead of re-identifying")
    ap.add_argument("--write-oof", action="store_true",
                    help="persist softmax probs to artifacts/outputs/oof for ensembling")
    ap.add_argument("--test-dir", default=None,
                    help="released test image dir (flat folder of pngs)")
    ap.add_argument("--submit", default=None,
                    help="write a submission.csv for --test-dir using the first backbone")
    args = ap.parse_args()

    set_seed(config.DEFAULT_SEED)
    config.ensure_dirs()
    samples, splits, _ = get_or_make_split()
    y = np.array([s.label for s in samples])
    filenames = [s.filename for s in samples]

    test_samples = scan_test_dir(Path(args.test_dir)) if args.test_dir else None

    print(f"{'backbone':<26}{'macro-F1':>12}{'bal-acc':>12}{'acc':>10}   semantic class names")
    print("-" * 96)
    for bid in args.backbones:
        get_clip_spec(bid)
        bundle = get_image_features(bid, args.size, samples, args.device)
        model = load_clip(bid, device=args.device)

        if args.reuse_semantics:
            sem = semantic_names()
        else:
            sem, _ = identify_and_persist(model, bundle, bid)

        probs = zeroshot_probs(model, bundle.X, sem)
        preds = probs.argmax(1)
        m = compute_metrics(y, preds)
        # per-fold val view (training-free, but reported for comparability)
        fold_m = [compute_metrics(y[va], preds[va]) for _, va in splits]
        agg = aggregate_cv(fold_m)
        print(f"{bid:<26}{m['macro_f1']:>12.4f}{m['balanced_accuracy']:>12.4f}"
              f"{m['accuracy']:>10.4f}   {sem}")
        print(f"{'':<26}(5-fold val macro-F1 {agg['macro_f1_mean']:.4f}"
              f"+-{agg['macro_f1_std']:.3f})")

        test_probs = test_fn = None
        if test_samples is not None:
            tb = get_image_features(bid, args.size, test_samples, args.device,
                                    split_tag="test")
            test_probs = zeroshot_probs(model, tb.X, sem)
            test_fn = [s.filename for s in test_samples]

        if args.write_oof:
            save_oof(f"zeroshot_{bid}", oof_probs=probs, labels=y, filenames=filenames,
                     test_probs=test_probs, test_filenames=test_fn,
                     meta={"method": "clip_zeroshot", "backbone": bid,
                           "semantics": sem, "macro_f1": m["macro_f1"]})

        if args.submit and bid == args.backbones[0] and test_probs is not None:
            labels = [config.CLASS_NAMES[i] for i in test_probs.argmax(1)]
            write_submission(test_fn, labels, args.submit)
            print(f"  wrote submission -> {args.submit}")

    # Persist a small per-backbone summary for the report.
    out = config.OUTPUTS_DIR / "mllm_00_zeroshot"
    out.mkdir(parents=True, exist_ok=True)
    (out / "semantics_used.json").write_text(
        json.dumps({"semantic_names": semantic_names()}, indent=2, ensure_ascii=False),
        encoding="utf-8")


if __name__ == "__main__":
    main()
