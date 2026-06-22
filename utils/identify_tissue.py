#!/usr/bin/env python
"""Use Qwen3-VL to visually identify the tissue type of each anonymous class."""
import sys, os
sys.path.insert(0, "src")
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "models"
os.environ["HUGGINGFACE_HUB_CACHE"] = "models/hub"
os.chdir("/root/autodl-tmp/ML_2_final")

from histo5.backbones.vlm_runtime import load_vlm, generate_label, GenConfig
from histo5.data.dataset import load_image
from PIL import Image

model, processor, spec = load_vlm("qwen3_vl_8b", device="cuda", four_bit=True)

prompt = ("What type of H&E stained histopathology tissue is shown in this image? "
          "Choose from: adipose tissue, background, debris, lymphocytes, mucus, "
          "smooth muscle, normal colon mucosa, cancer-associated stroma, tumor epithelium. "
          "Answer with just the tissue name.")

results = {}
for cls in range(5):
    cls_name = f"Class_{cls}"
    folder = f"datasets/raw/{cls_name}"
    files = sorted(os.listdir(folder))[:10]  # look at 10 samples
    preds = []
    for fn in files:
        img = load_image(os.path.join(folder, fn))
        img = img.resize((224, 224), Image.BICUBIC)
        txt = generate_label(model, processor, img, prompt, "cuda", GenConfig(max_new_tokens=32))
        preds.append(txt.strip())
    results[cls_name] = preds
    print(f"{cls_name}: {preds}")

import gc, torch
del model; gc.collect(); torch.cuda.empty_cache()
print("\n=== SUMMARY ===")
for cls_name, preds in results.items():
    from collections import Counter
    counts = Counter(preds)
    top = counts.most_common(3)
    print(f"{cls_name} -> {top}")
