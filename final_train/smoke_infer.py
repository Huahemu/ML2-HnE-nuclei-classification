"""Smoke test: train_student.py save/load + infer_probs_tta.py reload cycle for all 5 backbones."""
import os, sys
os.environ["HF_HOME"] = "/root/autodl-tmp/ML_2_final/models"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, "/root/autodl-tmp/ML_2_final/friend_script_v3")

import torch
import numpy as np
from train_lora import LoRAViTClassifier, make_eval_tf

BACKBONES = ["vitb14", "vits14", "plip", "conch", "biomedclip"]

for bb in BACKBONES:
    try:
        # Simulate train_student.py save
        LORA_R, LORA_ALPHA = 16, 32
        IMAGE_SIZE = 224
        model = LoRAViTClassifier(backbone_key=bb, image_size=IMAGE_SIZE,
                                   num_classes=5, lora_r=LORA_R, lora_alpha=LORA_ALPHA)
        model.eval()
        cfg = {"backbone": bb, "image_size": IMAGE_SIZE,
               "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_dropout": 0.1,
               "head_dropout": 0.1, "lora_mlp": False, "dora": False, "lora_init": "default"}
        sd = model.state_dict()
        save_dir = "/tmp/smoke_infer_%s" % bb
        os.makedirs(save_dir, exist_ok=True)
        torch.save({"state_dict": sd, "args": cfg}, "%s/ckpt.pt" % save_dir)

        # Simulate infer_probs_tta.py load
        ck = torch.load("%s/ckpt.pt" % save_dir, map_location="cpu", weights_only=False)
        cfg2 = ck["args"]
        model2 = LoRAViTClassifier(
            backbone_key=cfg2["backbone"], image_size=cfg2["image_size"],
            lora_r=cfg2["lora_r"], lora_alpha=cfg2["lora_alpha"],
            lora_dropout=cfg2["lora_dropout"], head_dropout=cfg2["head_dropout"],
            lora_mlp=cfg2.get("lora_mlp", False), use_dora=cfg2.get("dora", False),
            lora_init=cfg2.get("lora_init", "default"))
        model2.load_state_dict(ck["state_dict"], strict=False)
        model2.eval()

        # Forward pass
        x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
        with torch.no_grad():
            import torch.nn.functional as F
            probs = F.softmax(model2(x).float(), -1)

        print("PASS %s save->load infer, probs shape=%s sum=%s" % (bb, probs.shape, [round(s,4) for s in probs.sum(1).tolist()]))
        del model, model2
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("FAIL %s: %s" % (bb, e))

print("DONE")
