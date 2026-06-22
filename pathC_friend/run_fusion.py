"""Run 4 backbone recipes (your best configs) through the fusion self-training pipeline.

Backbones tested on fold-0 first (fast), then top performers go to 5-fold.

Configs:
  A  vitb14_reg  first4+last6+emb  + EMA      (your most stable: 0.6993)
  B  vitb14_reg  first2+last4+emb  + EMA      (your 0.699)
  C  vitb14_reg  LoRA r8 + f2l4+emb + EMA     (your single-fold best: 0.750)
  D  vits14_reg  first2+last4+emb  + EMA      (reference baseline: 0.654)

All use:
  lr=1e-4, lr_head=1e-3, epochs=100, batch=16, ema_decay=0.999
  conf_thresh=0.6, per_class_min=2, tukey_beta=0.5, final_method=head (CE head)
  NO TTA (hard-guarded)

Key changes from v1:
  - EMA vs best-val comparison (not blind apply_shadow)
  - Pure Linear head (no LayerNorm/dropout — matches mllm_07)
  - conf_thresh 0.9→0.6 (0.9 yields 0 pseudo-labels)
  - epochs 30→100 (matches best config)
  - batch_size 32→16 (matches mllm_07)
  - final_method mahalanobis→head (Maha hurts on LoRA/fine-tuned features)
  - No CenterCrop in eval (32→224 is exact, no need to crop)
"""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# Configs (your 4 best recipes)
# --------------------------------------------------------------------------- #
CONFIGS = {
    "A_vitb_f4l6_emb": {
        "backbone": "vitb14_reg",
        "first_blocks": 4, "last_blocks": 6, "unfreeze_embed": True,
        "lora_r": 0,
    },
    "B_vitb_f2l4_emb": {
        "backbone": "vitb14_reg",
        "first_blocks": 2, "last_blocks": 4, "unfreeze_embed": True,
        "lora_r": 0,
    },
    "C_vitb_lora8_f2l4_emb": {
        "backbone": "vitb14_reg",
        "first_blocks": 2, "last_blocks": 4, "unfreeze_embed": True,
        "lora_r": 8, "lora_alpha": 16,
    },
    "D_vits_f2l4_emb": {
        "backbone": "vits14_reg",
        "first_blocks": 2, "last_blocks": 4, "unfreeze_embed": True,
        "lora_r": 0,
    },
    "E_vitb_f4l6_emb_nost": {
        "backbone": "vitb14_reg",
        "first_blocks": 4, "last_blocks": 6, "unfreeze_embed": True,
        "lora_r": 0,
        "_override": {"rounds": 0},  # No self-training, pure CE head baseline
    },
}

COMMON_ARGS = {
    "lr": 1e-4,
    "lr_head": 1e-3,
    "epochs": 100,
    "batch_size": 16,
    "ema": True,
    "ema_decay": 0.999,
    "conf_thresh": 0.6,
    "per_class_min": 2,
    "tukey_beta": 0.5,
    "final_method": "head",
    "rounds": 3,
    "image_size": 224,
    "seed": 42,
    "label_smoothing": 0.1,
}

FOLD_DIRS = [Path(f"/root/autodl-tmp/ML_2_final/cv5_fold_{i}") for i in range(5)]
OUT_ROOT = Path("/root/autodl-tmp/ML_2_final/fusion_results")


def _arg_name(k: str) -> str:
    """Map Python snake_case to CLI arg name.
    self_train_fusion.py uses kebab-case ONLY for: first-blocks, last-blocks, unfreeze-embed.
    Everything else uses snake_case (lr_head, batch_size, etc.)."""
    if k in ("first_blocks", "last_blocks", "unfreeze_embed"):
        return f"--{k.replace('_', '-')}"
    return f"--{k}"


def run_config(name: str, cfg: dict, fold: int, out_dir: Path):
    """Run one config on one fold."""
    fd = FOLD_DIRS[fold]
    train_dir = fd / "dev_few_shot"
    test_dir = fd / "frozen_test"
    gt_csv = fd / "frozen_test" / "_groundtruth.csv"

    # Handle per-config overrides (e.g. rounds=0 for no-ST baseline)
    overrides = cfg.get("_override", {})

    cmd = [
        sys.executable, "self_train_fusion.py",
        "--train_dir", str(train_dir),
        "--test_dir", str(test_dir),
        "--gt_csv", str(gt_csv),
        "--out_dir", str(out_dir),
        "--seed", str(COMMON_ARGS["seed"] + fold),
    ]
    for k, v in COMMON_ARGS.items():
        # Allow per-config override
        if k in overrides:
            v = overrides[k]
        if k in ("ema", "unfreeze_embed"):
            if v:
                cmd.append(_arg_name(k))
        else:
            cmd.extend([_arg_name(k), str(v)])
    for k, v in cfg.items():
        if k.startswith("_"):
            continue  # skip _override and other meta keys
        if k in ("unfreeze_embed",):
            if v:
                cmd.append(_arg_name(k))
        else:
            cmd.extend([_arg_name(k), str(v)])

    print(f"\n{'='*60}")
    print(f"Running {name} fold{fold}")
    print(f"{'='*60}")
    print(" ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(f"ERROR (rc={result.returncode}):")
        print(result.stderr)
    return result.returncode == 0


def get_final_f1(out_dir: Path) -> float | None:
    fe = out_dir / "final_eval.json"
    if not fe.exists():
        return None
    data = json.loads(fe.read_text())
    return data.get("macro_f1")


def get_round_f1s(out_dir: Path) -> list[float]:
    f1s = []
    for r in range(4):
        ej = out_dir / f"round_{r}" / "eval.json"
        if ej.exists():
            f1s.append(json.loads(ej.read_text()).get("macro_f1", 0.0))
        else:
            f1s.append(0.0)
    return f1s


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    results_file = OUT_ROOT / "phase1_fold0.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else {}

    # Phase 1: all configs on fold 0
    for name, cfg in CONFIGS.items():
        if name in results:
            print(f"Skip {name} (already done)")
            continue
        out_dir = OUT_ROOT / name / "fold_0"
        ok = run_config(name, cfg, 0, out_dir)
        if ok:
            round_f1s = get_round_f1s(out_dir)
            final_f1 = get_final_f1(out_dir)
            results[name] = {
                "fold_0": {
                    "round_f1": round_f1s,
                    "final_f1": final_f1,
                }
            }
            results_file.write_text(json.dumps(results, indent=2))
            print(f"\n>>> {name} fold0: rounds={round_f1s}, FINAL={final_f1}")

    # Rank by fold0 final Maha F1
    ranked = sorted(results.items(),
                    key=lambda x: x[1].get("fold_0", {}).get("final_f1", 0),
                    reverse=True)
    print("\n========== PHASE 1 RANKING (fold0) ==========")
    for name, data in ranked:
        f0 = data.get("fold_0", {})
        print(f"  {name:25s}  final={f0.get('final_f1', 0):.4f}  rounds={f0.get('round_f1', [])}")

    # Phase 2: top-3 on all 5 folds
    top3 = [name for name, _ in ranked[:3]]
    phase2_file = OUT_ROOT / "phase2_5fold.json"
    phase2 = json.loads(phase2_file.read_text()) if phase2_file.exists() else {}

    for name in top3:
        if name not in CONFIGS:
            continue
        cfg = CONFIGS[name]
        phase2.setdefault(name, {})
        for fold in range(5):
            if str(fold) in phase2[name]:
                continue
            out_dir = OUT_ROOT / name / f"fold_{fold}"
            ok = run_config(name, cfg, fold, out_dir)
            if ok:
                final_f1 = get_final_f1(out_dir)
                phase2[name][str(fold)] = {"final_f1": final_f1}
                phase2_file.write_text(json.dumps(phase2, indent=2))

    # Summary
    print("\n========== PHASE 2 (5-FOLD) ==========")
    for name, folds in phase2.items():
        f1s = [folds.get(str(f), {}).get("final_f1", 0) for f in range(5)]
        valid = [v for v in f1s if v is not None and v > 0]
        if valid:
            mean = sum(valid) / len(valid)
            std = (sum((v - mean) ** 2 for v in valid) / len(valid)) ** 0.5
            print(f"  {name:25s}  mean={mean:.4f}+/-{std:.4f}  folds={valid}")


if __name__ == "__main__":
    main()
