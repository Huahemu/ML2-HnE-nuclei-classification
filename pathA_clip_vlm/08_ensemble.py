#!/usr/bin/env python
"""Cross-method ensemble + error analysis + final submission (plan §7-§8).

Loads every per-method OOF (and test) probability file written by the other
``mllm_*`` scripts to ``artifacts/outputs/oof/``, aligns them by filename, fuses
them, and:

  * reports each method's OOF macro-F1 and the fused macro-F1;
  * supports equal / macro-F1-weighted blends and greedy forward selection;
  * does error analysis (confusion matrix + per-class recall) on the fused OOF;
  * writes ``submissions/<name>.csv`` from the methods that carry test probs.

Run after producing OOF files (mllm_00/01/02/03/04 with --write-oof):
    python experiments/mllm_05_ensemble.py --weight f1 --greedy \
        --submit submissions/ensemble.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from histo5 import config                                              # noqa: E402
from histo5.data import scan_samples, load_splits                    # noqa: E402
from histo5.data.splits import default_split_path                    # noqa: E402
from histo5.eval import compute_metrics, format_report               # noqa: E402
from histo5.eval.oof import list_oof, load_oof, align_by_filename     # noqa: E402
from histo5.eval.submission import write_submission                  # noqa: E402
from histo5.text import semantic_names                                # noqa: E402


def macro_f1(y, probs):
    return compute_metrics(y, probs.argmax(1))["macro_f1"]


def load_methods(ref_filenames, include, exclude):
    """Return list of dicts: name, oof (aligned [N,C]), test (probs, filenames)."""
    methods = []
    for p in list_oof():
        rec = load_oof(p)
        name = rec["method"]
        if include and not any(s in name for s in include):
            continue
        if exclude and any(s in name for s in exclude):
            continue
        oof = align_by_filename(rec["filenames"], rec["oof_probs"], ref_filenames)
        m = {"name": name, "oof": oof}
        if "test_probs" in rec:
            m["test_probs"] = np.asarray(rec["test_probs"], np.float32)
            m["test_filenames"] = rec["test_filenames"]
        methods.append(m)
    return methods


def weights_for(methods, y, scheme):
    f1 = np.array([macro_f1(y, m["oof"]) for m in methods], dtype=np.float64)
    if scheme == "equal":
        w = np.ones_like(f1)
    elif scheme == "softmax":
        z = (f1 - f1.max()) / 0.05
        w = np.exp(z)
    else:  # "f1"
        w = np.clip(f1, 1e-6, None)
    w = w / w.sum()
    return w, f1


def blend(methods, weights, key="oof"):
    acc = None
    for m, w in zip(methods, weights):
        if key not in m:
            continue
        acc = (w * m[key]) if acc is None else acc + w * m[key]
    return acc


def greedy_select(methods, y):
    """Forward-select methods that improve fused OOF macro-F1 (equal weight)."""
    chosen, best_f1, best_blend = [], -1.0, None
    remaining = list(range(len(methods)))
    while remaining:
        gains = []
        for i in remaining:
            cand = chosen + [i]
            b = np.mean([methods[j]["oof"] for j in cand], axis=0)
            gains.append((macro_f1(y, b), i, b))
        gains.sort(key=lambda t: t[0], reverse=True)
        f1, i, b = gains[0]
        if f1 <= best_f1 + 1e-5:
            break
        chosen.append(i); remaining.remove(i); best_f1, best_blend = f1, b
    return chosen, best_f1, best_blend


def stack_oof(methods, y, splits):
    """Stacking: a LogReg meta-classifier on the concatenated method OOF probs,
    trained leak-free per fold (often beats greedy averaging when methods are
    complementary). Returns OOF probabilities ``[N, C]``."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    F = np.concatenate([m["oof"] for m in methods], axis=1)   # [N, n_methods*C]
    oof = np.zeros((len(y), config.NUM_CLASSES), np.float32)
    for tr, va in splits:
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=5000, C=1.0, class_weight="balanced"))
        clf.fit(F[tr], y[tr])
        P = clf.predict_proba(F[va])
        for j, c in enumerate(clf[-1].classes_):
            oof[va, int(c)] = P[:, j]
    return oof


def error_analysis(y, probs, out_dir):
    m = compute_metrics(y, probs.argmax(1))
    sem = semantic_names()
    print(format_report(m, title="ensemble OOF"))
    cm = np.array(m["confusion_matrix"])
    print("\nconfusion matrix (rows=true, cols=pred):")
    header = "        " + " ".join(f"{config.CLASS_NAMES[i].split('_')[1]:>5}" for i in range(config.NUM_CLASSES))
    print(header)
    for i, row in enumerate(cm):
        print(f"{config.CLASS_NAMES[i]:>8} " + " ".join(f"{v:>5}" for v in row)
              + f"   ({sem[i]})")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "error_analysis.json").write_text(
        json.dumps({"metrics": m, "semantics": sem}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4.2))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(config.NUM_CLASSES)); ax.set_yticks(range(config.NUM_CLASSES))
        ax.set_xticklabels(config.CLASS_NAMES, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels([f"{c}\n{s}" for c, s in zip(config.CLASS_NAMES, sem)], fontsize=7)
        for i in range(config.NUM_CLASSES):
            for j in range(config.NUM_CLASSES):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"Ensemble OOF — macro-F1={m['macro_f1']:.3f}")
        fig.colorbar(im, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out_dir / "confusion.png", dpi=150)
        print(f"  saved {out_dir / 'confusion.png'}")
    except Exception as e:  # matplotlib optional
        print(f"  (confusion PNG skipped: {e})")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight", choices=["f1", "equal", "softmax"], default="f1")
    ap.add_argument("--greedy", action="store_true",
                    help="forward-select the subset of methods maximizing OOF macro-F1")
    ap.add_argument("--stack", action="store_true",
                    help="also try a LogReg meta-learner (stacking) on the OOF probs")
    ap.add_argument("--include", nargs="*", default=None,
                    help="only methods whose name contains any of these substrings")
    ap.add_argument("--exclude", nargs="*", default=None)
    ap.add_argument("--submit", default="submissions/ensemble.csv")
    args = ap.parse_args()

    config.ensure_dirs()
    samples = scan_samples()
    y = np.array([s.label for s in samples])
    ref_filenames = [s.filename for s in samples]

    methods = load_methods(ref_filenames, args.include, args.exclude)
    if not methods:
        raise SystemExit("No OOF files found in artifacts/outputs/oof/. "
                         "Run mllm_00/01/02/03/04 with --write-oof first.")

    w, f1 = weights_for(methods, y, args.weight)
    print(f"{'method':<28}{'OOF macro-F1':>14}{'weight':>10}{'test?':>7}")
    print("-" * 62)
    for m, wi, fi in zip(methods, w, f1):
        print(f"{m['name']:<28}{fi:>14.4f}{wi:>10.3f}{('yes' if 'test_probs' in m else '-'):>7}")

    fused = blend(methods, w, key="oof")
    print(f"\nweighted ensemble OOF macro-F1 = {macro_f1(y, fused):.4f}")
    chosen_idx = list(range(len(methods)))
    if args.greedy:
        chosen_idx, gf1, gblend = greedy_select(methods, y)
        names = [methods[i]['name'] for i in chosen_idx]
        print(f"greedy subset ({len(names)}) macro-F1 = {gf1:.4f}: {names}")
        fused = gblend

    if args.stack:
        _, splits, _ = load_splits(default_split_path(config.DEFAULT_N_SPLITS, config.DEFAULT_SEED))
        stk = stack_oof(methods, y, splits)
        print(f"stacking (LogReg meta) OOF macro-F1 = {macro_f1(y, stk):.4f}")
        if macro_f1(y, stk) > macro_f1(y, fused):
            print("  -> stacking wins; using it for error analysis")
            fused = stk

    out_dir = config.OUTPUTS_DIR / "mllm_05_ensemble"
    error_analysis(y, fused, out_dir)

    # ---- final test submission from methods carrying test probs ------------ #
    test_methods = [methods[i] for i in chosen_idx if "test_probs" in methods[i]]
    if test_methods:
        ref_test = test_methods[0]["test_filenames"]
        tw, _ = weights_for(test_methods, y, args.weight)
        acc = None
        for m, wi in zip(test_methods, tw):
            aligned = align_by_filename(m["test_filenames"], m["test_probs"], ref_test)
            acc = wi * aligned if acc is None else acc + wi * aligned
        labels = [config.CLASS_NAMES[i] for i in acc.argmax(1)]
        write_submission(ref_test, labels, args.submit)
        print(f"\nwrote ensemble submission ({len(test_methods)} methods, "
              f"{len(ref_test)} rows) -> {args.submit}")
    else:
        print("\n(no method carried test probs; rerun a method with --test-dir to "
              "produce the test-set submission.)")

    (out_dir / "ensemble_summary.json").write_text(json.dumps({
        "weight_scheme": args.weight,
        "methods": [{"name": m["name"], "oof_macro_f1": float(fi)}
                    for m, fi in zip(methods, f1)],
        "fused_oof_macro_f1": float(macro_f1(y, fused)),
        "greedy_subset": [methods[i]["name"] for i in chosen_idx] if args.greedy else None,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
