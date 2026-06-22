#!/usr/bin/env python
"""Probe Qwen3-VL merger output for better features."""
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HOME'] = '/root/autodl-tmp/ML_2_final/models'
os.environ['HUGGINGFACE_HUB_CACHE'] = '/root/autodl-tmp/ML_2_final/models/hub'

import sys
sys.path.insert(0, "/root/autodl-tmp/ML_2_final/src")
import torch
import numpy as np
from PIL import Image
from histo5 import config
from histo5.data import load_splits
from histo5.data.splits import default_split_path
from histo5.backbones.vlm_runtime import load_vlm
from histo5.backbones.vlm import get_vlm_spec
from histo5.eval import compute_metrics, aggregate_cv
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

config.ensure_dirs()
config.setup_hf_cache()

print("Loading Qwen3-VL-8B in full precision...")
model, processor, spec = load_vlm("qwen3_vl_8b", device="cuda", four_bit=False)
model.eval()

spath = default_split_path(5, 42)
samples, splits, _ = load_splits(spath)
y = np.array([s.label for s in samples])

# Hook into the model to capture image_embeds after visual merger
captured_embeds = {}

def hook_fn(name):
    def fn(module, input, output):
        if isinstance(output, torch.Tensor):
            captured_embeds[name] = output.detach()
        elif hasattr(output, "last_hidden_state"):
            captured_embeds[name] = output.last_hidden_state.detach()
    return fn

# Register hook on the visual merger/connector
hooks = []
if hasattr(model.model, "merger"):
    h = model.model.merger.register_forward_hook(hook_fn("merger"))
    hooks.append(h)
    print("Hooked into model.model.merger")
else:
    print("No merger found, trying other paths...")
    h = model.model.visual.register_forward_hook(hook_fn("visual"))
    hooks.append(h)
    print("Hooked into model.model.visual")

# Check model structure
print("\n=== Model structure ===")
for name, mod in model.model.named_children():
    print(f"  model.model.{name}: {type(mod).__name__}")

# Extract ALL samples with merger hook
print("\n=== Extracting merger features ===")
all_feats = []
for i, s in enumerate(samples):
    img = Image.open(s.path).convert("RGB")
    img = img.resize((448, 448), Image.BILINEAR)
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "test"}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt")
    inputs = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in inputs.items()}

    captured_embeds.clear()
    with torch.no_grad():
        out = model(**inputs)

    if "merger" in captured_embeds:
        emb = captured_embeds["merger"]
        feat = emb.mean(dim=0) if emb.dim() > 1 else emb
        feat = feat.float().cpu().numpy().squeeze()
    else:
        print(f"  No merger output for sample {i}, skipping")
        continue

    norm = np.linalg.norm(feat)
    if norm > 1e-8:
        feat = feat / norm
    all_feats.append(feat)

    if (i + 1) % 50 == 0:
        print(f"  Extracted {i+1}/{len(samples)} features")

# Clean up hooks
for h in hooks:
    h.remove()

X = np.stack(all_feats)
print(f"Feature matrix: {X.shape}")

# Run linear probe + kNN
def _proba_to_full(clf, P):
    full = np.zeros((P.shape[0], config.NUM_CLASSES), dtype=np.float32)
    for j, c in enumerate(clf.classes_):
        full[:, int(c)] = P[:, j]
    return full

print("\n=== Linear Probe ===")
oof = np.zeros((len(y), config.NUM_CLASSES), dtype=np.float32)
fold_metrics = []
for tr, va in splits:
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    clf.fit(X[tr], y[tr])
    oof[va] = _proba_to_full(clf, clf.predict_proba(X[va]))
    fold_metrics.append(compute_metrics(y[va], oof[va].argmax(1)))
agg = aggregate_cv(fold_metrics)
print(f"  Linear Probe: F1={agg['macro_f1_mean']:.4f}+-{agg['macro_f1_std']:.3f}")

print("\n=== kNN ===")
for k in [1, 5, 9]:
    oof_k = np.zeros((len(y), config.NUM_CLASSES), dtype=np.float32)
    fold_metrics_k = []
    for tr, va in splits:
        clf = KNeighborsClassifier(n_neighbors=k, metric="cosine")
        clf.fit(X[tr], y[tr])
        oof_k[va] = _proba_to_full(clf, clf.predict_proba(X[va]))
        fold_metrics_k.append(compute_metrics(y[va], oof_k[va].argmax(1)))
    agg_k = aggregate_cv(fold_metrics_k)
    print(f"  kNN k={k}: F1={agg_k['macro_f1_mean']:.4f}+-{agg_k['macro_f1_std']:.3f}")

# Save OOF
from histo5.eval.oof import save_oof
save_oof("vlmprobe_qwen3_vl_8b_merger", oof_probs=oof, labels=y,
         filenames=[s.filename for s in samples],
         meta={"method": "vlm_merger_probe", "vlm": "qwen3_vl_8b",
               "readout": "linear", "macro_f1": agg["macro_f1_mean"]})

# Save results
import json
from pathlib import Path
out_dir = Path("/root/autodl-tmp/ML_2_final/artifacts/outputs/mllm_06_vlm_probe")
out_dir.mkdir(parents=True, exist_ok=True)
results = [
    {"vlm": "qwen3_vl_8b", "method": "merger_linear_probe", **agg,
     "dim": X.shape[1], "feature_source": "merger_hook"},
]
(out_dir / "results_merger.json").write_text(json.dumps(results, indent=2))
print(f"\nResults saved to {out_dir / 'results_merger.json'}")

del model
print("\nDone!")
