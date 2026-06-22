#!/usr/bin/env python
"""LLM + RAG few-shot inference (the assignment's "大语言模型 + RAG" path).

The 250 labeled patches are the *retrieval库*. We embed every image with a
(pathology) CLIP encoder, build a vector index, and for each query retrieve its
most similar labeled exemplars. Two readouts:

  A. **Retrieval classifier** (training-free, reliable, the workhorse):
       - weighted-kNN over the retrieved neighbours' labels, and
       - nearest-class-prototype (centroid) cosine,
     evaluated with proper 5-fold OOF (val fold queries search only the train
     fold, so there is no leakage). This alone is often the strongest method.

  B. **VLM multi-image in-context inference** (the generative RAG, optional):
     drop the top-k retrieved (image, label) exemplars into a single chat prompt,
     append the query image, and let a VLM (Qwen3-VL / InternVL3) pick the label
     by multiple-choice scoring. This is literal retrieval-augmented few-shot
     reasoning with an LLM. Heavier, so it defaults to validation only.

Run de-anonymization first (mllm_01 --identify) so the prompts carry meaning.

Examples:
    # A) retrieval classifier sweep over encoders + k (fast, no VLM)
    HF_ENDPOINT=https://hf-mirror.com python experiments/mllm_04_rag_icl.py \
        --backbones conch musk plip --ks 1 3 5 9 --write-oof

    # B) add VLM in-context inference on the validation folds
    python experiments/mllm_04_rag_icl.py --backbones conch --ks 5 \
        --vlm qwen3_vl_8b --shots 4 --write-oof

    # final test submission from the retrieval classifier
    python experiments/mllm_04_rag_icl.py --backbones conch --ks 5 \
        --test-dir datasets/test --submit submissions/rag_conch_knn.csv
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
from histo5.data.dataset import scan_test_dir, load_image            # noqa: E402
from histo5.data.splits import default_split_path, make_stratified_kfold, save_splits  # noqa: E402
from histo5.data.transforms import build_eval_transform, transform_id  # noqa: E402
from histo5.features import FeatureCache, extract_features            # noqa: E402
from histo5.backbones.clip import load_clip, get_clip_spec            # noqa: E402
from histo5.eval import compute_metrics, aggregate_cv                 # noqa: E402
from histo5.eval.oof import save_oof                                  # noqa: E402
from histo5.eval.submission import write_submission                  # noqa: E402
from histo5.text import l2_normalize, class_prototypes, semantic_names  # noqa: E402


# --------------------------------------------------------------------------- #
# Retrieval readouts (numpy; embeddings are already L2-normalized)
# --------------------------------------------------------------------------- #
def knn_probs(Xtr, ytr, Xq, k, num_classes):
    """Similarity-weighted kNN vote -> probabilities [Nq, C]."""
    sims = np.asarray(Xq, np.float32) @ np.asarray(Xtr, np.float32).T   # [Nq,Ntr]
    k = min(k, Xtr.shape[0])
    nn = np.argsort(-sims, axis=1)[:, :k]
    probs = np.zeros((len(Xq), num_classes), dtype=np.float32)
    for i in range(len(Xq)):
        for j in nn[i]:
            probs[i, int(ytr[j])] += max(float(sims[i, j]), 0.0)
    s = probs.sum(1, keepdims=True)
    s[s == 0] = 1.0
    return probs / s


def proto_probs(Xtr, ytr, Xq, num_classes, scale=12.0):
    """Nearest-class-prototype cosine -> softmax probabilities [Nq, C]."""
    protos = class_prototypes(Xtr, ytr, num_classes)                   # [C, D] L2
    logits = scale * (l2_normalize(Xq, 1) @ protos.T)
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def get_or_make_split():
    path = default_split_path(config.DEFAULT_N_SPLITS, config.DEFAULT_SEED)
    if path.exists():
        return load_splits(path)
    samples = scan_samples()
    labels = [s.label for s in samples]
    splits = make_stratified_kfold(labels, config.DEFAULT_N_SPLITS, config.DEFAULT_SEED)
    save_splits(samples, splits, path, n_splits=config.DEFAULT_N_SPLITS, seed=config.DEFAULT_SEED)
    return samples, splits, {}


def get_features(clip_id, size, samples, device, split_tag="all"):
    cache = FeatureCache()
    key = cache.make_key(clip_id, transform_id(size, "eval"), "embed", split_tag)
    if cache.has(key):
        return cache.load(key)
    model = load_clip(clip_id, device=device)
    tfm = build_eval_transform(size, mean=model.image_mean, std=model.image_std)
    bundle = extract_features(model, samples, tfm, device=device,
                              meta={"backbone": clip_id, "split": split_tag})
    cache.save(key, bundle)
    return bundle


def oof_retrieval(X, y, splits, method, num_classes, k=5):
    """Leak-free OOF probabilities for a retrieval readout."""
    oof = np.zeros((len(y), num_classes), dtype=np.float32)
    fold_metrics = []
    for tr, va in splits:
        if method == "knn":
            p = knn_probs(X[tr], y[tr], X[va], k, num_classes)
        else:
            p = proto_probs(X[tr], y[tr], X[va], num_classes)
        oof[va] = p
        fold_metrics.append(compute_metrics(y[va], p.argmax(1)))
    return oof, aggregate_cv(fold_metrics)


# --------------------------------------------------------------------------- #
# B) VLM multi-image in-context inference
# --------------------------------------------------------------------------- #
def build_icl_prompt(exemplar_labels, sem):
    lines = "; ".join(f"{config.CLASS_NAMES[i]} = {sem[i]}"
                      for i in range(config.NUM_CLASSES))
    s = ("You are a histopathology classifier. Tissue categories: " + lines + ".\n"
         "Below are labeled reference patches, in order:\n")
    for j, lab in enumerate(exemplar_labels):
        s += f"  Reference image {j+1} -> {lab}.\n"
    s += ("The FINAL image is the query. Using the references, answer with exactly "
          "one label from " + ", ".join(config.CLASS_NAMES) + " and nothing else.")
    return s


def vlm_icl_oof(args, samples, X, y, splits, sem):
    """VLM in-context few-shot on the val folds, retrieving exemplars per query."""
    from histo5.backbones.vlm_runtime import load_vlm, score_choices, softmax_np
    from PIL import Image

    model, processor, spec = load_vlm(args.vlm, device=args.device,
                                      four_bit=not args.no_four_bit)
    print(f"VLM-ICL with {spec.display_name}, shots={args.shots}")

    def img_of(i):
        im = load_image(samples[i].path)
        return im.resize((args.image_size, args.image_size), Image.BICUBIC)

    oof = np.full((len(y), config.NUM_CLASSES), 1.0 / config.NUM_CLASSES, dtype=np.float32)
    fold_metrics = []
    for tr, va in splits:
        sims_all = X[va] @ X[tr].T
        for qi, vi in enumerate(va):
            order = np.argsort(-sims_all[qi])[:args.shots]
            ex_idx = [tr[j] for j in order]
            ex_labels = [config.CLASS_NAMES[int(y[e])] for e in ex_idx]
            prompt = build_icl_prompt(ex_labels, sem)
            images = [img_of(e) for e in ex_idx] + [img_of(vi)]
            s = score_choices(model, processor, images, prompt, config.CLASS_NAMES,
                              args.device)
            oof[vi] = softmax_np(s)
        fold_metrics.append(compute_metrics(y[va], oof[va].argmax(1)))
        print(f"  fold done: macro-F1={fold_metrics[-1]['macro_f1']:.4f}")
    return oof, aggregate_cv(fold_metrics)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["conch", "plip"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5, 9])
    ap.add_argument("--size", type=int, default=config.DEFAULT_INPUT_SIZE)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--write-oof", action="store_true")
    ap.add_argument("--test-dir", default=None)
    ap.add_argument("--submit", default=None)
    # VLM in-context (optional)
    ap.add_argument("--vlm", default=None, help="enable VLM in-context inference")
    ap.add_argument("--shots", type=int, default=4)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--no-four-bit", action="store_true")
    args = ap.parse_args()

    set_seed(config.DEFAULT_SEED)
    config.ensure_dirs()
    samples, splits, _ = get_or_make_split()
    y = np.array([s.label for s in samples])
    filenames = [s.filename for s in samples]
    sem = semantic_names()
    test_samples = scan_test_dir(Path(args.test_dir)) if args.test_dir else None

    results = []
    best = {"macro_f1": -1.0}
    for bid in args.backbones:
        get_clip_spec(bid)
        bundle = get_features(bid, args.size, samples, args.device)
        X = l2_normalize(bundle.X, 1)

        # prototype
        oof_p, agg_p = oof_retrieval(X, y, splits, "proto", config.NUM_CLASSES)
        print(f"[{bid}] prototype     macro-F1={agg_p['macro_f1_mean']:.4f}"
              f"+-{agg_p['macro_f1_std']:.3f}")
        _track(results, best, bid, "proto", None, agg_p, oof_p)
        # knn sweep
        for k in args.ks:
            oof_k, agg_k = oof_retrieval(X, y, splits, "knn", config.NUM_CLASSES, k=k)
            print(f"[{bid}] knn(k={k:<2})    macro-F1={agg_k['macro_f1_mean']:.4f}"
                  f"+-{agg_k['macro_f1_std']:.3f}")
            _track(results, best, bid, "knn", k, agg_k, oof_k)

        if args.write_oof:
            # persist the best retrieval readout for this backbone
            m, oofb = best["per_backbone"].get(bid, (None, None))
            if oofb is not None:
                save_oof(f"rag_{bid}", oof_probs=oofb, labels=y, filenames=filenames,
                         meta={"method": "rag_retrieval", "backbone": bid,
                               "readout": m, "macro_f1": best["per_backbone_f1"][bid]})

        # test submission from this backbone's best readout (refit on all 250)
        if test_samples is not None and bid == args.backbones[0]:
            tb = get_features(bid, args.size, test_samples, args.device, split_tag="test")
            Xt = l2_normalize(tb.X, 1)
            m = best["per_backbone"][bid][0]
            if m == "proto":
                tprob = proto_probs(X, y, Xt, config.NUM_CLASSES)
            else:
                tprob = knn_probs(X, y, Xt, best["per_backbone_k"].get(bid, 5),
                                  config.NUM_CLASSES)
            if args.submit:
                write_submission([s.filename for s in test_samples],
                                 [config.CLASS_NAMES[i] for i in tprob.argmax(1)], args.submit)
                print(f"  wrote submission -> {args.submit}")
            if args.write_oof:
                save_oof(f"rag_{bid}_test", oof_probs=best["per_backbone"][bid][1],
                         labels=y, filenames=filenames,
                         test_probs=tprob, test_filenames=[s.filename for s in test_samples],
                         meta={"method": "rag_retrieval_test", "backbone": bid})

    # B) optional VLM in-context inference (uses the first backbone's index)
    if args.vlm is not None:
        bundle = get_features(args.backbones[0], args.size, samples, args.device)
        X = l2_normalize(bundle.X, 1)
        oof_v, agg_v = vlm_icl_oof(args, samples, X, y, splits, sem)
        print(f"[VLM-ICL {args.vlm}] macro-F1={agg_v['macro_f1_mean']:.4f}"
              f"+-{agg_v['macro_f1_std']:.3f}")
        if args.write_oof:
            save_oof(f"ragicl_{args.vlm}", oof_probs=oof_v, labels=y, filenames=filenames,
                     meta={"method": "vlm_rag_icl", "vlm": args.vlm,
                           "shots": args.shots, "macro_f1": agg_v["macro_f1_mean"]})
        results.append({"method": f"vlm_icl_{args.vlm}", **agg_v})

    out = config.OUTPUTS_DIR / "mllm_04_rag"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nBest retrieval: {best.get('backbone')} / {best.get('readout')} "
          f"(k={best.get('k')}) macro-F1={best['macro_f1']:.4f}")


def _track(results, best, bid, readout, k, agg, oof):
    f1 = agg["macro_f1_mean"]
    results.append({"backbone": bid, "readout": readout, "k": k, **agg})
    best.setdefault("per_backbone", {})
    best.setdefault("per_backbone_f1", {})
    best.setdefault("per_backbone_k", {})
    if f1 > best["per_backbone_f1"].get(bid, -1):
        best["per_backbone"][bid] = (readout, oof)
        best["per_backbone_f1"][bid] = f1
        if k is not None:
            best["per_backbone_k"][bid] = k
    if f1 > best["macro_f1"]:
        best.update(macro_f1=f1, backbone=bid, readout=readout, k=k)


if __name__ == "__main__":
    main()
