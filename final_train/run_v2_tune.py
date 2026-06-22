#!/usr/bin/env python3
"""Run complete-version self_train.py with multiple configs on 5-fold CV.

Uses the v2 (complete) scripts in friend_script_v2/ which have:
  - Non-reg4 DINOv2 (vit_small_patch14_dinov2.lvd142m)
  - LayerNorm in head
  - Separate lr / lr_head
  - EMA with warmup
  - SupCon loss option
  - HED stain augmentation
  - CenterCrop + RandomApply rotation
  - Per-fold seeding
"""
import subprocess, json, time, os
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
BASE = Path("/root/autodl-tmp/ML_2_final")
PYTHON = "/root/miniconda3/bin/python"
SEED = 42

# Ensure HF mirror is used
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

CONFIGS = {
    # A: baseline (defaults from self_train.py)
    "A_baseline": {},

    # B: EMA enabled
    "B_ema": {"--ema": True},

    # C: EMA + HED augmentation
    "C_ema_hed": {"--ema": True, "--hed_aug": True},

    # D: EMA + SupCon (weight=0.3)
    "D_ema_supcon": {"--ema": True, "--supcon_weight": 0.3},

    # E: EMA + more epochs
    "E_ema_ep50": {"--ema": True, "--epochs": 50},

    # F: EMA + SupCon + HED
    "F_ema_supcon_hed": {"--ema": True, "--supcon_weight": 0.3, "--hed_aug": True},

    # G: friend's reported config: lower conf_thresh + lower tukey
    "G_ema_conf08_tukey05": {"--ema": True, "--conf_thresh": 0.8, "--tukey_beta": 0.5},

    # H: PiSSA init + EMA
    "H_pissa_ema": {"--ema": True, "--lora_init": "pissa"},

    # I: EMA + SupCon + ep50 (max power)
    "I_ema_supcon_ep50": {"--ema": True, "--supcon_weight": 0.3, "--epochs": 50},
}

COMMON_ARGS = [
    "--backbone", "vits14",
    "--lora_r", "32",
    "--lora_alpha", "64",
    "--lora_dropout", "0.1",
    "--head_dropout", "0.1",
    "--lr", "5e-4",
    "--lr_head", "1e-3",
    "--weight_decay", "0.05",
    "--label_smoothing", "0.1",
    "--grad_clip", "1.0",
    "--batch_size", "32",
    "--seed", str(SEED),
    "--rounds", "3",
    "--final_method", "mahalanobis",
    "--maha_shrink", "0.3",
    "--num_workers", "2",
]

def run_config(name: str, overrides: dict, folds: list[int]):
    results = {}
    for fold in folds:
        fold_dir = BASE / f"cv5_fold_{fold}"
        train_dir = fold_dir / "dev_few_shot"
        test_dir = fold_dir / "frozen_test"
        gt_csv = test_dir / "_groundtruth.csv"
        out_dir = BASE / "v2_results" / name / f"fold_{fold}"

        cmd = [PYTHON, str(SCRIPT_DIR / "self_train.py"),
               "--train_dir", str(train_dir),
               "--test_dir", str(test_dir),
               "--gt_csv", str(gt_csv),
               "--out_dir", str(out_dir)]
        cmd += COMMON_ARGS

        for k, v in overrides.items():
            cmd.append(k)
            if isinstance(v, bool):
                pass  # flag already added
            else:
                cmd.append(str(v))

        print(f"\n{'='*60}")
        print(f"[{name}] fold={fold}")
        print(f"  cmd: {' '.join(cmd)}")
        print(f"{'='*60}")

        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              env={**os.environ, "HF_ENDPOINT": "https://hf-mirror.com"})
        elapsed = time.time() - t0

        # Parse round metrics
        round_f1s = []
        final_f1 = None
        if proc.returncode == 0:
            # Try reading eval.json from each round
            for r in range(4):
                ej = out_dir / f"round_{r}" / "eval.json"
                if ej.exists():
                    with open(ej) as f:
                        d = json.load(f)
                        round_f1s.append(d.get("macro_f1", -1))
            # Try reading final eval
            fej = out_dir / "final_eval.json"
            if fej.exists():
                with open(fej) as f:
                    d = json.load(f)
                    final_f1 = d.get("macro_f1", -1)
        else:
            print(f"  ERROR (rc={proc.returncode}):")
            print(proc.stderr[-1000:] if len(proc.stderr) > 1000 else proc.stderr)

        results[fold] = {
            "round_f1": round_f1s,
            "final_f1": final_f1,
            "elapsed": elapsed,
            "returncode": proc.returncode,
        }
        print(f"  Rounds: {round_f1s}")
        print(f"  Final ({'mahalanobis'}): {final_f1}")
        print(f"  Time: {elapsed:.0f}s")

    return results


def main():
    # Run on fold0 first for all configs, then expand to all folds for best
    all_results = {}
    for name, overrides in CONFIGS.items():
        print(f"\n\n{'#'*60}")
        print(f"# Config: {name}")
        print(f"{'#'*60}")
        r = run_config(name, overrides, folds=[0])
        all_results[name] = r

        # Save intermediate results
        with open(BASE / "v2_results" / "phase1_fold0.json", "w") as f:
            json.dump(all_results, f, indent=2, default=str)

    # Summary
    print("\n\n" + "="*70)
    print("PHASE 1 SUMMARY (fold0 only)")
    print("="*70)
    for name, folds_data in all_results.items():
        f0 = folds_data.get(0, {})
        rf1 = f0.get("round_f1", [])
        ff1 = f0.get("final_f1", -1)
        best_round_f1 = max(rf1) if rf1 else -1
        print(f"  {name:25s}  best_round={best_round_f1:.4f}  "
              f"maha_final={ff1:.4f}  rounds={rf1}")

    # Pick top-3 for 5-fold validation
    ranked = sorted(all_results.items(),
                    key=lambda x: x[1].get(0, {}).get("final_f1", -1), reverse=True)
    top3 = [n for n, _ in ranked[:3]]
    print(f"\nTop-3 configs for 5-fold: {top3}")

    # Phase 2: run top-3 on all folds
    phase2_results = {}
    for name in top3:
        overrides = CONFIGS[name]
        r = run_config(name, overrides, folds=[1, 2, 3, 4])
        phase2_results[name] = {**all_results[name], **r}

        with open(BASE / "v2_results" / "phase2_5fold.json", "w") as f:
            json.dump(phase2_results, f, indent=2, default=str)

    # Final 5-fold summary
    print("\n\n" + "="*70)
    print("FINAL 5-FOLD SUMMARY")
    print("="*70)
    for name, folds_data in phase2_results.items():
        final_f1s = [folds_data[f].get("final_f1", -1) for f in range(5)
                     if f in folds_data]
        if final_f1s:
            import numpy as np
            print(f"  {name:25s}  maha_F1 = {np.mean(final_f1s):.4f} ± {np.std(final_f1s):.4f}  "
                  f"per-fold = {[round(x,4) for x in final_f1s]}")


if __name__ == "__main__":
    main()
