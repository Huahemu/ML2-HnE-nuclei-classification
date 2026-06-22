"""Convert an mllm_07 OOF npz (which carries the 61k test_probs) into a submission
CSV in the EXACT format of 24124000.csv:  header `filename,label`, rows like
`test_00001.png,Class_3`, sorted by filename.

  python npz_to_csv.py finetune_vitb_f4l6_s0_r1.npz submission_r1.csv
"""
import sys, csv
import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else "finetune_vitb_f4l6_s0_r1.npz"
out = sys.argv[2] if len(sys.argv) > 2 else "submission_temp.csv"

d = np.load(src, allow_pickle=True)
keys = list(d.files)
# test predictions: prefer test_probs/test_filenames (save_oof), fall back to probs/names
probs_key = "test_probs" if "test_probs" in keys else ("probs" if "probs" in keys else None)
name_key = "test_filenames" if "test_filenames" in keys else ("names" if "names" in keys else None)
if probs_key is None or name_key is None:
    raise SystemExit(f"npz has no test predictions. keys={keys}. "
                     f"This npz only has OOF (250) — re-run the model with --test-dir to get 61k test_probs.")

probs = np.asarray(d[probs_key], np.float64)
names = [str(x) for x in d[name_key]]
labels = probs.argmax(1)
rows = sorted(zip(names, labels), key=lambda r: r[0])   # sort by filename like 24124000.csv

with open(out, "w", newline="") as fh:                  # csv default newline -> \r\n (matches sample)
    w = csv.writer(fh)
    w.writerow(["filename", "label"])
    for fn, lab in rows:
        w.writerow([fn, f"Class_{int(lab)}"])

print(f"[ok] {len(rows)} rows -> {out}")
from collections import Counter
print("class distribution:", dict(sorted(Counter(int(l) for _, l in rows).items())))
