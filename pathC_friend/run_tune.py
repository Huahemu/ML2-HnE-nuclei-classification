#!/usr/bin/env python3
"""Systematic hyperparameter search for friend_script self-training pipeline.

Strategy: 
  - Phase 1: Fold0 only for rapid iteration (~1.5 min per config)
  - Phase 2: Top configs validated on full 5-fold CV
  
Key insights from previous experiments:
  - Config A (conf=0.9, tukey=1.0) > Config B (conf=0.8, tukey=0.5)
  - mllm_13 showed enc_lr=1e-4 >> 2e-4 >> 5e-4 for LoRA (+0.11 F1)
  - Maha helps after self-training (0.659→0.715 on single split)
  - Best single-fold: 0.752 (Config A fold0 Maha)
  - Current 5-fold best: 0.646 ± 0.069 (Config A)
  - Target: 0.84

Priority order:
  1. lr sweep: 1e-4, 2e-4 (we know 5e-4 is baseline)
  2. epochs: 50, 100 (30 is baseline, likely insufficient)
  3. EMA: may stabilize small-data training
  4. SupCon loss: shapes feature geometry
  5. LoRA init: pissa/orthogonal may help
  6. conf_thresh: 0.8 vs 0.9 vs 0.95
  7. Combination of best individual params
"""
import sys
import json
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

SCRIPTS = Path("/root/autodl-tmp/ML_2_final/friend_script")
sys.path.insert(0, str(SCRIPTS))
from data import CLASS_NAMES

BASE = Path("/root/autodl-tmp/ML_2_final")
RAW = BASE / "datasets" / "raw"
TEST_PER_CLASS = 10
SEED = 42
ROUNDS = 3

# Phase 1 experiments: fold0 only
EXPERIMENTS = [
    # ---- Group 1: LR sweep (most promising) ----
    {
        "name": "C_lr1e-4_ep30",
        "desc": "lr=1e-4, rest default",
        "overrides": {"lr": 1e-4},
    },
    {
        "name": "D_lr2e-4_ep30",
        "desc": "lr=2e-4, rest default",
        "overrides": {"lr": 2e-4},
    },
    # ---- Group 2: More epochs ----
    {
        "name": "E_lr5e-4_ep50",
        "desc": "baseline lr, more epochs",
        "overrides": {"epochs": 50},
    },
    {
        "name": "F_lr5e-4_ep100",
        "desc": "baseline lr, 100 epochs",
        "overrides": {"epochs": 100},
    },
    # ---- Group 3: Lower lr + more epochs (key combo) ----
    {
        "name": "G_lr1e-4_ep50",
        "desc": "low lr + moderate epochs",
        "overrides": {"lr": 1e-4, "epochs": 50},
    },
    {
        "name": "H_lr1e-4_ep100",
        "desc": "low lr + long training",
        "overrides": {"lr": 1e-4, "epochs": 100},
    },
    {
        "name": "I_lr2e-4_ep50",
        "desc": "mid lr + moderate epochs",
        "overrides": {"lr": 2e-4, "epochs": 50},
    },
    # ---- Group 4: EMA ----
    {
        "name": "J_ema_lr5e-4_ep30",
        "desc": "EMA with baseline params",
        "overrides": {"ema": True},
    },
    {
        "name": "K_ema_lr1e-4_ep50",
        "desc": "EMA + low lr + moderate epochs",
        "overrides": {"lr": 1e-4, "epochs": 50, "ema": True},
    },
    # ---- Group 5: SupCon loss ----
    {
        "name": "L_supcon_lr5e-4_ep30",
        "desc": "SupCon loss with baseline",
        "overrides": {"supcon_weight": 0.3},
    },
    {
        "name": "M_supcon_lr1e-4_ep50",
        "desc": "SupCon + low lr + moderate epochs",
        "overrides": {"lr": 1e-4, "epochs": 50, "supcon_weight": 0.3},
    },
    # ---- Group 6: LoRA init ----
    {
        "name": "N_pissa_lr1e-4_ep50",
        "desc": "PiSSA init + low lr",
        "overrides": {"lr": 1e-4, "epochs": 50, "lora_init": "pissa"},
    },
    {
        "name": "O_orthogonal_lr1e-4_ep50",
        "desc": "Orthogonal init + low lr",
        "overrides": {"lr": 1e-4, "epochs": 50, "lora_init": "orthogonal"},
    },
    # ---- Group 7: conf_thresh variants ----
    {
        "name": "P_conf08_lr1e-4_ep50",
        "desc": "conf=0.8 + low lr + moderate epochs",
        "overrides": {"conf_thresh": 0.8, "tukey_beta": 0.5, "lr": 1e-4, "epochs": 50},
    },
    {
        "name": "Q_conf095_lr1e-4_ep50",
        "desc": "conf=0.95 + low lr + moderate epochs",
        "overrides": {"conf_thresh": 0.95, "lr": 1e-4, "epochs": 50},
    },
    # ---- Group 8: No label smoothing + lower dropout ----
    {
        "name": "R_nolabelsmooth_lr1e-4_ep50",
        "desc": "no label smoothing + low lr",
        "overrides": {"lr": 1e-4, "epochs": 50, "label_smoothing": 0.0},
    },
    {
        "name": "S_nodropout_lr1e-4_ep50",
        "desc": "no LoRA dropout, no head dropout + low lr",
        "overrides": {"lr": 1e-4, "epochs": 50, "lora_dropout": 0.0, "head_dropout": 0.0},
    },
    # ---- Group 9: Higher lr_head ----
    {
        "name": "T_lrhead5e-3_lr1e-4_ep50",
        "desc": "higher head lr + low encoder lr",
        "overrides": {"lr": 1e-4, "epochs": 50, "lr_head": 5e-3},
    },
    # ---- Group 10: Mixup ----
    {
        "name": "U_mixup_lr1e-4_ep50",
        "desc": "mixup + low lr",
        "overrides": {"lr": 1e-4, "epochs": 50, "mixup": 0.5},
    },
]

# Default args (Config A baseline from run_5fold)
DEFAULT_ARGS = {
    "lr": 5e-4,
    "lr_head": 1e-3,
    "epochs": 30,
    "final_method": "mahalanobis",
    "maha_shrink": 0.3,
    "conf_thresh": 0.9,
    "tukey_beta": 1.0,
    "lora_r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.1,
    "head_dropout": 0.1,
    "weight_decay": 0.05,
    "label_smoothing": 0.1,
    "batch_size": 32,
    "seed": 42,
    "lora_init": "default",
    "ema": False,
    "ema_decay": 0.95,
    "supcon_weight": 0.0,
    "supcon_temp": 0.07,
    "mixup": 0.0,
    "cutmix": 0.0,
    "hed_aug": False,
}


def create_fold0():
    """Create fold0 data for quick iteration."""
    rng = np.random.default_rng(SEED)
    fold = 0
    fold_dir = BASE / "cv5_fold_0"
    if fold_dir.exists():
        shutil.rmtree(fold_dir)
    
    dev_dir = fold_dir / "dev_few_shot"
    test_dir = fold_dir / "frozen_test"
    manifest = []
    
    for cls in CLASS_NAMES:
        files = sorted((RAW / cls).glob("*.png"))
        idx = np.arange(len(files))
        rng.shuffle(idx)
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
    
    gt_path = test_dir / "_groundtruth.csv"
    with open(gt_path, "w") as fh:
        fh.write("filename,label\n")
        for name, lbl in manifest:
            fh.write(f"{name},{lbl}\n")
    
    n_dev = sum(1 for _ in dev_dir.rglob("*.png"))
    n_test = len(manifest)
    print(f"  fold0: dev={n_dev}, test={n_test}", flush=True)


def build_cmd(exp, fold=0):
    """Build subprocess command for one experiment."""
    # Merge defaults with overrides
    args = dict(DEFAULT_ARGS)
    args.update(exp["overrides"])
    
    fold_dir = BASE / f"cv5_fold_{fold}"
    dev_dir = fold_dir / "dev_few_shot"
    test_dir = fold_dir / "frozen_test"
    gt_csv = test_dir / "_groundtruth.csv"
    out_dir = BASE / "tune_results" / exp["name"] / f"fold_{fold}" / "selftrain"
    
    cmd = [
        sys.executable, str(SCRIPTS / "self_train.py"),
        "--train_dir", str(dev_dir),
        "--test_dir", str(test_dir),
        "--gt_csv", str(gt_csv),
        "--out_dir", str(out_dir),
        "--rounds", str(ROUNDS),
    ]
    
    # Add all args
    bool_flags = {"ema", "hed_aug", "lora_mlp", "dora"}
    
    for k, v in args.items():
        if k in bool_flags and v:
            cmd.append(f"--{k}")
        elif k not in bool_flags:
            cmd.extend([f"--{k}", str(v)])
    
    return cmd, out_dir


def run_one_exp(exp, fold=0):
    """Run one experiment on one fold. Returns dict of results."""
    cmd, out_dir = build_cmd(exp, fold)
    
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(SCRIPTS))
    elapsed = time.time() - t0
    
    if result.returncode != 0:
        return {
            "name": exp["name"],
            "desc": exp["desc"],
            "overrides": exp["overrides"],
            "error": result.stderr[-500:],
            "elapsed": elapsed,
        }
    
    # Parse results
    summary, final = None, None
    summary_path = out_dir / "summary.json"
    final_path = out_dir / "final_eval.json"
    
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
    if final_path.exists():
        with open(final_path) as f:
            final = json.load(f)
    
    return {
        "name": exp["name"],
        "desc": exp["desc"],
        "overrides": exp["overrides"],
        "summary": summary,
        "final": final,
        "elapsed": elapsed,
    }


def print_result(r):
    """Pretty print one experiment result."""
    name = r["name"]
    if "error" in r:
        print(f"  {name}: ERROR - {r['error'][:100]}", flush=True)
        return
    
    summary = r.get("summary", [])
    final = r.get("final", {})
    
    best_ce = max((m["macro_f1"] for m in summary), default=0)
    best_round = max(summary, key=lambda x: x["macro_f1"])["round"] if summary else -1
    maha_f1 = final.get("macro_f1", 0) if final else 0
    
    print(f"  {name}: best_CE={best_ce:.4f}(R{best_round}) Maha={maha_f1:.4f} "
          f"({r['elapsed']:.0f}s)", flush=True)


def main():
    t_start = time.time()
    
    print("=" * 70, flush=True)
    print("HYPERPARAMETER SEARCH - PHASE 1 (fold0 only)", flush=True)
    print("=" * 70, flush=True)
    
    # Create fold0
    print("\n[1/3] Ensuring fold0 data exists...", flush=True)
    create_fold0()
    
    # Run experiments sequentially
    print(f"\n[2/3] Running {len(EXPERIMENTS)} experiments on fold0...", flush=True)
    
    results = []
    for i, exp in enumerate(EXPERIMENTS):
        print(f"\n--- [{i+1}/{len(EXPERIMENTS)}] {exp['name']}: {exp['desc']} ---", flush=True)
        r = run_one_exp(exp, fold=0)
        results.append(r)
        print_result(r)
        
        # Save intermediate results after each experiment
        with open(BASE / "tune_results" / "phase1_results.json", "w") as f:
            json.dump(results, f, indent=2)
    
    # Summary table sorted by best Maha F1
    print(f"\n{'='*70}", flush=True)
    print("[3/3] PHASE 1 SUMMARY (sorted by final Maha F1)", flush=True)
    print(f"{'='*70}", flush=True)
    
    valid = [r for r in results if "error" not in r and r.get("final")]
    valid.sort(key=lambda x: x["final"].get("macro_f1", 0), reverse=True)
    
    print(f"{'Name':<30} {'Best CE':>8} {'Round':>5} {'Maha F1':>8} {'Time':>6}", flush=True)
    print("-" * 65, flush=True)
    for r in valid:
        summary = r.get("summary", [])
        final = r.get("final", {})
        best = max(summary, key=lambda x: x["macro_f1"]) if summary else {}
        print(f"{r['name']:<30} {best.get('macro_f1',0):>8.4f} "
              f"R{best.get('round',0):>4} {final.get('macro_f1',0):>8.4f} "
              f"{r['elapsed']:>5.0f}s", flush=True)
    
    # Also show best CE head results
    print(f"\n--- Sorted by best CE head F1 ---", flush=True)
    valid.sort(key=lambda x: max((m["macro_f1"] for m in x.get("summary", [])), default=0), reverse=True)
    print(f"{'Name':<30} {'Best CE':>8} {'Round':>5} {'Maha F1':>8}", flush=True)
    print("-" * 55, flush=True)
    for r in valid:
        summary = r.get("summary", [])
        final = r.get("final", {})
        best = max(summary, key=lambda x: x["macro_f1"]) if summary else {}
        print(f"{r['name']:<30} {best.get('macro_f1',0):>8.4f} "
              f"R{best.get('round',0):>4} {final.get('macro_f1',0):>8.4f}", flush=True)
    
    elapsed = time.time() - t_start
    print(f"\nTotal time: {elapsed/60:.1f} min", flush=True)
    
    # Identify top-3 for Phase 2 (5-fold validation)
    top3 = valid[:3]
    print(f"\n*** TOP 3 for Phase 2 (5-fold validation): ***", flush=True)
    for r in top3:
        print(f"  {r['name']}: {r['desc']}", flush=True)
    
    # Save final results
    with open(BASE / "tune_results" / "phase1_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {BASE / 'tune_results' / 'phase1_results.json'}", flush=True)


if __name__ == "__main__":
    main()
