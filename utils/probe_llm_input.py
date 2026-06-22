#!/usr/bin/env python
"""Probe Qwen3-VL via model forward - get actual image embeddings as seen by LLM.

Strategy: Use the model's own forward to get the inputs_embeds that the LLM
receives. We'll extract the image portion of inputs_embeds and mean-pool them.
This is the "true" visual representation that the language model sees.
"""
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
from histo5.eval import compute_metrics, aggregate_cv
from histo5.eval.oof import save_oof
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import json
from pathlib import Path

config.ensure_dirs()
config.setup_hf_cache()

print("Loading Qwen3-VL-8B in full precision...")
model, processor, spec = load_vlm("qwen3_vl_8b", device="cuda", four_bit=False)
model.eval()

spath = default_split_path(5, 42)
samples, splits, _ = load_splits(spath)
y = np.array([s.label for s in samples])

# Method: Override model.forward to capture the inputs_embeds
# The key insight: we need the EMBEDDINGS that go into the LLM,
# not the raw visual tower output. The model internally calls
# visual -> project -> merge into LLM input space.
# We can get these by calling model.model.visual + model.model.project
# or by hooking into the language model's input.

# Try approach: use model.model to get image_embeds directly
# Qwen3-VL's model.model has:
#   - visual: Qwen3VLVisionModel
#   - language_model: Qwen3VLTextModel (which has the LLM + embedding)
# The model.model.forward() processes images through visual, then
# merges them with text embeddings to create inputs_embeds for LLM.

# Let's look at model.model's forward method to find the right hook point
print("\n=== Looking for hook points ===")
# Check language_model structure
if hasattr(model.model, 'language_model'):
    lm = model.model.language_model
    for name, mod in lm.named_children():
        print(f"  language_model.{name}: {type(mod).__name__}")
    # The embed_tokens is what converts token ids to embeddings
    # We need to capture the inputs_embeds right before they go into the transformer layers

# Approach: Hook into the first transformer layer to capture inputs_embeds
captured = {}

def capture_hook(name):
    def fn(module, args, kwargs):
        # The first layer receives hidden_states as the first positional arg
        # or as kwargs['hidden_states']
        if args and isinstance(args[0], torch.Tensor):
            captured[name] = args[0].detach()
        elif 'hidden_states' in kwargs:
            captured[name] = kwargs['hidden_states'].detach()
    return fn

# Find the first layer
if hasattr(model.model, 'language_model'):
    lm = model.model.language_model
    if hasattr(lm, 'model') and hasattr(lm.model, 'layers'):
        first_layer = lm.model.layers[0]
        h = first_layer.register_forward_pre_hook(capture_hook("first_layer_input"), with_kwargs=True)
        print(f"Hooked into first transformer layer: {type(first_layer).__name__}")
    elif hasattr(lm, 'layers'):
        first_layer = lm.layers[0]
        h = first_layer.register_forward_pre_hook(capture_hook("first_layer_input"), with_kwargs=True)
        print(f"Hooked into first transformer layer: {type(first_layer).__name__}")

# Extract features
print("\n=== Extracting LLM input features ===")
all_feats = []
for i, s in enumerate(samples):
    img = Image.open(s.path).convert("RGB")
    img = img.resize((448, 448), Image.BILINEAR)
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "test"}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt")
    inputs = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in inputs.items()}

    captured.clear()
    with torch.no_grad():
        out = model(**inputs)

    if "first_layer_input" in captured:
        # This is the full sequence (image tokens + text tokens) as seen by LLM
        # Shape: [1, seq_len, hidden_dim]
        full_embeds = captured["first_layer_input"]
        # Mean-pool over entire sequence
        feat = full_embeds.mean(dim=1).squeeze()  # [hidden_dim]
        feat = feat.float().cpu().numpy()
    else:
        print(f"  No capture for sample {i}")
        continue

    norm = np.linalg.norm(feat)
    if norm > 1e-8:
        feat = feat / norm
    all_feats.append(feat)

    if (i + 1) % 50 == 0:
        print(f"  Extracted {i+1}/{len(samples)} features")

h.remove()

X = np.stack(all_feats)
print(f"Feature matrix: {X.shape}")
print(f"Feature dim: {X.shape[1]}")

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
print(f"  Linear Probe: F1={agg['macro_f1_mean']:.4f}+-{agg['macro_f1_std']:.3f} acc={agg['balanced_accuracy_mean']:.4f}")

print("\n=== kNN ===")
best_k = None
best_knn_f1 = 0
for k in [1, 3, 5, 7, 9]:
    oof_k = np.zeros((len(y), config.NUM_CLASSES), dtype=np.float32)
    fold_metrics_k = []
    for tr, va in splits:
        clf = KNeighborsClassifier(n_neighbors=k, metric="cosine")
        clf.fit(X[tr], y[tr])
        oof_k[va] = _proba_to_full(clf, clf.predict_proba(X[va]))
        fold_metrics_k.append(compute_metrics(y[va], oof_k[va].argmax(1)))
    agg_k = aggregate_cv(fold_metrics_k)
    print(f"  kNN k={k}: F1={agg_k['macro_f1_mean']:.4f}+-{agg_k['macro_f1_std']:.3f}")
    if agg_k['macro_f1_mean'] > best_knn_f1:
        best_knn_f1 = agg_k['macro_f1_mean']
        best_k = k

# Save OOF
save_oof("vlmprobe_qwen3_vl_8b_llminput", oof_probs=oof, labels=y,
         filenames=[s.filename for s in samples],
         meta={"method": "vlm_llm_input_probe", "vlm": "qwen3_vl_8b",
               "readout": "linear", "macro_f1": agg["macro_f1_mean"],
               "dim": X.shape[1]})

# Save results
out_dir = Path("/root/autodl-tmp/ML_2_final/artifacts/outputs/mllm_06_vlm_probe")
out_dir.mkdir(parents=True, exist_ok=True)
results = [
    {"vlm": "qwen3_vl_8b", "method": "llm_input_linear_probe", **agg,
     "dim": X.shape[1], "feature_source": "first_layer_input_hook"},
]
(out_dir / "results_llm_input.json").write_text(json.dumps(results, indent=2))
print(f"\nResults saved to {out_dir / 'results_llm_input.json'}")
print(f"\n*** KEY RESULT: Qwen3-VL visual tower (via LLM input) linear probe F1 = {agg['macro_f1_mean']:.4f} ***")

del model
print("Done!")
