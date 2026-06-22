"""Quick smoke: all 5 backbones forward+backward pass."""
import os, sys
os.environ["HF_HOME"] = "/root/autodl-tmp/ML_2_final/models"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, "/root/autodl-tmp/ML_2_final/friend_script_v3")

import torch
from train_lora import LoRAViTClassifier

BACKBONES = ["vitb14", "vits14", "plip", "conch", "biomedclip"]

for bb in BACKBONES:
    try:
        m = LoRAViTClassifier(backbone_key=bb, image_size=224, num_classes=5, lora_r=16, lora_alpha=32)
        m.train()
        x = torch.randn(2, 3, 224, 224)
        logits = m(x)
        loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor([0,1]))
        loss.backward()
        m.eval()
        with torch.no_grad():
            l2 = m(x)
        print("PASS %s feat=%d logits=%s loss=%.4f" % (bb, logits.shape[1], str(logits.shape), loss.item()))
        del m
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    except Exception as e:
        print("FAIL %s: %s" % (bb, e))

print("DONE")
