#!/usr/bin/env python3
"""Round 2 tuning: extend B_ema to 5-fold + try new promising configs."""
import subprocess, json, time, os
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
BASE = Path("/root/autodl-tmp/ML_2_final")
PYTHON = "/root/miniconda3/bin/python"
SEED = 42

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# Round 2 configs: more promising combos based on Phase 1 analysis
CONFIGS = {
    # B_ema was stable on fold0, validate on 5 folds
    # Already done fold0, need folds 1-4

    # New: EMA + higher tukey (0.5 was in friend's config)
    "J_ema_tukey05": {"--ema": True, "--tukey_beta": 0.5},

    # New: EMA + conf=0.8 + tukey=0.5 (friend's reported config)
    "K_ema_conf08_tukey05": {"--ema": True, "--conf_thresh": 0.8, "--tukey_beta": 0.5},

    # New: EMA + hed_aug + conf=0.8 + tukey=0.5 (friend's full config)
    "L_ema_hed_conf08_tukey05": {"--ema": True, "--hed_aug": True, "--conf_thresh": 0.8, "--tukey_beta": 0.5},

    # New: EMA + hed + conf=0.8 + tukey=0.5 + per_class_topk=5
    "M_ema_hed_conf08_tukey05_topk5": {"--ema": True, "--hed_aug": True, "--conf_thresh": 0.8, "--tukey_beta": 0.5, "--per_class_topk": 5},

    # New: EMA + hed + conf=0.9 + tukey=0.5 (strict but with tukey=0.5)
    "N_ema_hed_conf09_tukey05": {"--ema": True, "--hed_aug": True, "--tukey_beta": 0.5},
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

        # Skip if already done
        if (out_dir / "final_eval.json").exists():
            with open(out_dir / "final_eval.json") as f:
                d = json.load(f)
                results[fold] = {"final_f1": d.get("macro_f1", -1), "skipped": True}
            print(f"  [{name}] fold={fold} SKIPPED (exists), Maha={d.get('macro_f1', -1):.4f}")
            continue

        cmd = [PYTHON, str(SCRIPT_DIR / "self_train.py"),
               "--train_dir", str(train_dir),
               "--test_dir", str(test_dir),
               "--gt_csv", str(gt_csv),
               "--out_dir", str(out_dir)]
        cmd += COMMON_ARGS

        for k, v in overrides.items():
            cmd.append(k)
            if isinstance(v, bool):
                pass
            else:
                cmd.append(str(v))

        print(f"  [{name}] fold={fold} ...", end="", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              env={**os.environ, "HF_ENDPOINT": "https://hf-mirror.com"})
        elapsed = time.time() - t0

        final_f1 = -1
        round_f1s = []
        if proc.returncode == 0:
            for r in range(4):
                ej = out_dir / f"round_{r}" / "eval.json"
                if ej.exists():
                    with open(ej) as f:
                        d = json.load(f)
                        round_f1s.append(d.get("macro_f1", -1))
            fej = out_dir / "final_eval.json"
            if fej.exists():
                with open(fej) as f:
                    d = json.load(f)
                    final_f1 = d.get("macro_f1", -1)

        results[fold] = {
            "round_f1": round_f1s,
            "final_f1": final_f1,
            "elapsed": elapsed,
        }
        print(f" R={round_f1s} Maha={final_f1:.4f} ({elapsed:.0f}s)")

    return results


def main():
    all_results = {}

    # First, extend B_ema to all folds (fold0 already done)
    print("\n=== Extending B_ema to 5 folds ===")
    r = run_config("B_ema", {"--ema": True}, folds=[1, 2, 3, 4])
    # Load fold0 result
    all_results["B_ema"] = {0: {"final_f1": 0.7042955874534822}}  # from phase1
    all_results["B_ema"].update(r)

    # Run new configs on fold0 first
    for name, overrides in CONFIGS.items():
        print(f"\n=== {name} (fold0) ===")
        r = run_config(name, overrides, folds=[0])
        all_results[name] = r

        # Save intermediate
        with open(BASE / "v2_results" / "phase2_round2.json", "w") as f:
            json.dump(all_results, f, indent=2, default=str)

    # Pick best fold0 results and extend to 5 folds
    print("\n\n=== Selecting top configs for 5-fold ===")
    fold0_scores = {}
    for name, folds_data in all_results.items():
        if 0 in folds_data:
            fold0_scores[name] = folds_data[0].get("final_f1", -1)

    ranked = sorted(fold0_scores.items(), key=lambda x: x[1], reverse=True)
    print("Fold0 ranking:")
    for name, score in ranked:
        print(f"  {name:35s}  {score:.4f}")

    # Run top-5 on all folds
    top5 = [n for n, _ in ranked[:5]]
    print(f"\nTop-5 for full 5-fold: {top5}")

    for name in top5:
        if name == "B_ema":
            continue  # already done above
        overrides = CONFIGS.get(name, {"--ema": True})
        r = run_config(name, overrides, folds=[1, 2, 3, 4])
        if name in all_results:
            all_results[name].update(r)
        else:
            all_results[name] = r

        with open(BASE / "v2_results" / "phase2_round2.json", "w") as f:
            json.dump(all_results, f, indent=2, default=str)

    # Final summary
    print("\n\n" + "=" * 80)
    print("ROUND 2 FINAL 5-FOLD SUMMARY")
    print("=" * 80)
    import numpy as np
    for name, folds_data in all_results.items():
        f1s = [folds_data.get(f, {}).get("final_f1", None) for f in range(5)]
        valid = [v for v in f1s if v is not None and v > 0]
        if len(valid) == 5:
            print(f"  {name:35s}  mean={np.mean(valid):.4f} ± {np.std(valid):.4f}  "
                  f"per-fold={[round(v,4) for v in valid]}")


if __name__ == "__main__":
    main()
