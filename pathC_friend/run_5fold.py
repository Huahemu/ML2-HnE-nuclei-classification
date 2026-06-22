#!/usr/bin/env python3
"""5-fold CV self-training experiment.

Proper non-overlapping 5-fold: each class's 50 images -> 5 groups of 10.
Fold k uses group k as test, rest as train.
Runs self_train.py on each fold with 2 configs and aggregates per-round results.

Configs:
  A_default:       conf=0.9, tukey_beta=1.0 (argparse defaults)
  B_arch_diagram:  conf=0.8, tukey_beta=0.5 (architecture diagram spec)
Both: lr=5e-4, epochs=30, lora_r=32, lora_alpha=64, final_method=mahalanobis
"""
import sys
import json
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

# Add friend_script to path for imports
SCRIPTS = Path("/root/autodl-tmp/ML_2_final/friend_script")
sys.path.insert(0, str(SCRIPTS))
from data import CLASS_NAMES

BASE = Path("/root/autodl-tmp/ML_2_final")
RAW = BASE / "datasets" / "raw"
TEST_PER_CLASS = 10
SEED = 42
ROUNDS = 3

CONFIGS = {
    "A_default": {
        "conf_thresh": 0.9,
        "tukey_beta": 1.0,
        "desc": "argparse defaults",
    },
    "B_arch": {
        "conf_thresh": 0.8,
        "tukey_beta": 0.5,
        "desc": "architecture diagram spec",
    },
}
COMMON_ARGS = {
    "lr": 5e-4,
    "epochs": 30,
    "final_method": "mahalanobis",
    "maha_shrink": 0.3,
    "lora_r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.1,
    "head_dropout": 0.1,
    "weight_decay": 0.05,
    "label_smoothing": 0.1,
    "batch_size": 32,
    "seed": 42,
}


def create_folds():
    """Create 5 proper non-overlapping folds from datasets/raw."""
    rng = np.random.default_rng(SEED)

    for fold in range(5):
        fold_dir = BASE / f"cv5_fold_{fold}"
        if fold_dir.exists():
            shutil.rmtree(fold_dir)

        dev_dir = fold_dir / "dev_few_shot"
        test_dir = fold_dir / "frozen_test"
        manifest = []

        for cls in CLASS_NAMES:
            files = sorted((RAW / cls).glob("*.png"))
            idx = np.arange(len(files))
            rng.shuffle(idx)

            # Fold k gets indices [10k : 10(k+1)]  (non-overlapping)
            test_idx = set(idx[fold * TEST_PER_CLASS : (fold + 1) * TEST_PER_CLASS].tolist())

            (dev_dir / cls).mkdir(parents=True, exist_ok=True)
            test_dir.mkdir(parents=True, exist_ok=True)

            for i, f in enumerate(files):
                if i in test_idx:
                    new_name = f"test_{cls}_{f.stem}.png"
                    shutil.copy2(f, test_dir / new_name)
                    manifest.append((new_name, cls))
                else:
                    shutil.copy2(f, dev_dir / cls / f.name)

        # Write groundtruth CSV
        gt_path = test_dir / "_groundtruth.csv"
        with open(gt_path, "w") as fh:
            fh.write("filename,label\n")
            for name, lbl in manifest:
                fh.write(f"{name},{lbl}\n")

        n_dev = sum(1 for _ in dev_dir.rglob("*.png"))
        n_test = len(manifest)
        print(f"  fold {fold}: dev={n_dev}, test={n_test}", flush=True)


def run_self_train(fold, config_name, cfg):
    """Run self_train.py for one fold+config. Returns (summary, final_eval)."""
    fold_dir = BASE / f"cv5_fold_{fold}"
    dev_dir = fold_dir / "dev_few_shot"
    test_dir = fold_dir / "frozen_test"
    gt_csv = test_dir / "_groundtruth.csv"
    out_dir = fold_dir / f"artifacts_{config_name}" / "selftrain"

    cmd = [
        sys.executable, str(SCRIPTS / "self_train.py"),
        "--train_dir", str(dev_dir),
        "--test_dir", str(test_dir),
        "--gt_csv", str(gt_csv),
        "--out_dir", str(out_dir),
        "--rounds", str(ROUNDS),
        # config-specific
        "--conf_thresh", str(cfg["conf_thresh"]),
        "--tukey_beta", str(cfg["tukey_beta"]),
        # common
        "--lr", str(COMMON_ARGS["lr"]),
        "--epochs", str(COMMON_ARGS["epochs"]),
        "--final_method", COMMON_ARGS["final_method"],
        "--maha_shrink", str(COMMON_ARGS["maha_shrink"]),
        "--lora_r", str(COMMON_ARGS["lora_r"]),
        "--lora_alpha", str(COMMON_ARGS["lora_alpha"]),
        "--lora_dropout", str(COMMON_ARGS["lora_dropout"]),
        "--head_dropout", str(COMMON_ARGS["head_dropout"]),
        "--weight_decay", str(COMMON_ARGS["weight_decay"]),
        "--label_smoothing", str(COMMON_ARGS["label_smoothing"]),
        "--batch_size", str(COMMON_ARGS["batch_size"]),
        "--seed", str(COMMON_ARGS["seed"]),
        "--num_workers", "2",
    ]

    print(f"\n  Running fold {fold}, config {config_name}...", flush=True)
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(SCRIPTS))
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"  ERROR after {elapsed:.0f}s: {result.stderr[-500:]}", flush=True)
        return None, None

    # Parse results
    summary = None
    final = None
    summary_path = out_dir / "summary.json"
    final_path = out_dir / "final_eval.json"

    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
    if final_path.exists():
        with open(final_path) as f:
            final = json.load(f)

    print(f"  Done in {elapsed:.0f}s", flush=True)
    return summary, final


def main():
    t_start = time.time()

    print("=" * 60, flush=True)
    print("5-FOLD CV SELF-TRAINING EXPERIMENT", flush=True)
    print("=" * 60, flush=True)

    # Step 1: Create folds
    print("\n[1/3] Creating 5-fold splits...", flush=True)
    create_folds()

    # Step 2: Run experiments
    all_results = {}

    for config_name, cfg in CONFIGS.items():
        print(f"\n{'='*60}", flush=True)
        print(f"[2/3] Config {config_name}: {cfg['desc']}", flush=True)
        print(f"  conf_thresh={cfg['conf_thresh']}, tukey_beta={cfg['tukey_beta']}", flush=True)
        print(f"{'='*60}", flush=True)

        config_results = {}

        for fold in range(5):
            summary, final = run_self_train(fold, config_name, cfg)
            if summary:
                config_results[f"fold_{fold}"] = {"summary": summary, "final": final}
                for m in summary:
                    print(f"    round {m['round']}: CE-F1={m['macro_f1']:.4f}  "
                          f"bal-acc={m['bal_acc']:.4f}  (+{m['n_pseudo']} pseudo)", flush=True)
                if final:
                    print(f"    FINAL Maha: F1={final['macro_f1']:.4f}  "
                          f"bal-acc={final['bal_acc']:.4f}", flush=True)

        all_results[config_name] = config_results

    # Step 3: Save + summary
    print(f"\n{'='*60}", flush=True)
    print("[3/3] RESULTS SUMMARY", flush=True)
    print(f"{'='*60}", flush=True)

    # Save raw JSON
    with open(BASE / "5fold_selftrain_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Print aggregate
    for config_name, config_results in all_results.items():
        cfg = CONFIGS[config_name]
        print(f"\nConfig {config_name} (conf={cfg['conf_thresh']}, tukey={cfg['tukey_beta']}):", flush=True)

        round_f1s = {r: [] for r in range(ROUNDS + 1)}
        round_ba = {r: [] for r in range(ROUNDS + 1)}
        best_rounds = []
        final_maha_f1 = []

        for fold_name, fold_data in config_results.items():
            if fold_data["summary"]:
                best = max(fold_data["summary"], key=lambda x: x['macro_f1'])
                best_rounds.append(best['round'])
                for m in fold_data["summary"]:
                    round_f1s[m['round']].append(m['macro_f1'])
                    round_ba[m['round']].append(m['bal_acc'])
            if fold_data["final"]:
                final_maha_f1.append(fold_data["final"]["macro_f1"])

        for r in range(ROUNDS + 1):
            f1s = round_f1s[r]
            bas = round_ba[r]
            if f1s:
                print(f"  round {r}: CE-F1 = {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}  "
                      f"bal-acc = {np.mean(bas):.4f} +/- {np.std(bas):.4f}  (n={len(f1s)})", flush=True)

        if final_maha_f1:
            print(f"  FINAL Maha: F1 = {np.mean(final_maha_f1):.4f} +/- {np.std(final_maha_f1):.4f}", flush=True)

        print(f"  Best round per fold: {best_rounds}", flush=True)
        if best_rounds:
            from collections import Counter
            most_common = Counter(best_rounds).most_common(1)[0]
            print(f"  Most common best round: round {most_common[0]} ({most_common[1]}/5 folds)", flush=True)

    elapsed = time.time() - t_start
    print(f"\nTotal time: {elapsed/60:.1f} min", flush=True)
    print(f"Results saved to {BASE / '5fold_selftrain_results.json'}", flush=True)


if __name__ == "__main__":
    main()
