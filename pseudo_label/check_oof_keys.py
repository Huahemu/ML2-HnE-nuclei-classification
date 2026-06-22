import numpy as np
from pathlib import Path

oof_dir = Path("/root/autodl-tmp/ML_2_final/artifacts/outputs/oof")

# Check a few R0 files
for name in ["finetune_vitb_f2l4_s0", "finetune_biomedclip_s0", "finetune_musk_s0"]:
    f = oof_dir / f"{name}.npz"
    if f.exists():
        d = np.load(f, allow_pickle=True)
        print(f"{name}: keys={list(d.keys())}")
        for k in d.keys():
            v = d[k]
            if hasattr(v, "shape"):
                print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
            else:
                print(f"  {k}: {type(v)} = {v}")

# Check a few R1 files
for name in ["finetune_vitb_f2l4_s0_r1", "finetune_biomedclip_s0_r1"]:
    f = oof_dir / f"{name}.npz"
    if f.exists():
        d = np.load(f, allow_pickle=True)
        print(f"{name}: keys={list(d.keys())}")
        for k in d.keys():
            v = d[k]
            if hasattr(v, "shape"):
                print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
            else:
                print(f"  {k}: {type(v)} = {v}")

# Also check for test prediction files
print("\n=== Test prediction files ===")
submissions_dir = Path("/root/autodl-tmp/ML_2_final/fake_label/submissions")
if submissions_dir.exists():
    for f in sorted(submissions_dir.glob("*.csv")):
        print(f"  {f.name}")
else:
    print("  No submissions dir")

# Check for test_probs in other locations
print("\n=== Test probs files ===")
for f in sorted(oof_dir.glob("*test*")):
    print(f"  {f.name}")

# Check ensemble files
print("\n=== Ensemble files ===")
for f in sorted(oof_dir.glob("ensemble*")):
    d = np.load(f, allow_pickle=True)
    print(f"  {f.name}: keys={list(d.keys())}")
    for k in d.keys():
        v = d[k]
        if hasattr(v, "shape"):
            print(f"    {k}: shape={v.shape}")
