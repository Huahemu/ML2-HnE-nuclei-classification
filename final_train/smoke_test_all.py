"""Smoke test: verify all 5 backbones load + LoRA inject + forward pass in train_student.py pipeline."""
import os, sys
os.environ["HF_HOME"] = "/root/autodl-tmp/ML_2_final/models"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import numpy as np

# Add friend_script_v3 to path for local imports
sys.path.insert(0, "/root/autodl-tmp/ML_2_final/friend_script_v3")

from train_lora import LoRAViTClassifier, make_train_tf, make_eval_tf

BACKBONES = ["vitb14", "vits14", "plip", "conch", "biomedclip"]
IMAGE_SIZE = 224
NUM_CLASSES = 5
LORA_R = 16
LORA_ALPHA = 32

results = {}
for bb in BACKBONES:
    tag = f"smoke_{bb}"
    print(f"\n{'='*60}")
    print(f"Testing backbone: {bb}")
    print(f"{'='*60}")
    try:
        # 1. Build model
        model = LoRAViTClassifier(
            backbone_key=bb, image_size=IMAGE_SIZE,
            num_classes=NUM_CLASSES, lora_r=LORA_R, lora_alpha=LORA_ALPHA
        )
        n_params = model.trainable_param_count()
        print(f"  [OK] Model created, trainable params: {n_params:,}")

        # 2. Forward pass
        model.train()
        x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            logits = model(x)
        print(f"  [OK] Forward pass, logits shape: {logits.shape}")

        # 3. Loss + backward
        y = torch.tensor([0, 1])
        loss = torch.nn.functional.cross_entropy(logits.float(), y)
        loss.backward()
        print(f"  [OK] Backward pass, loss: {loss.item():.4f}")

        # 4. Optimizer step
        opt = torch.optim.AdamW(
            model.param_groups(lr_backbone=1e-4, lr_head=1e-3, weight_decay=0.1))
        opt.step()
        print(f"  [OK] Optimizer step")

        # 5. Eval forward
        model.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                logits_eval = model(x)
        probs = torch.softmax(logits_eval.float(), 1)
        print(f"  [OK] Eval forward, probs shape: {probs.shape}, sum: {probs.sum(1).tolist()}")

        # 6. Check state_dict keys pattern
        sd = model.state_dict()
        lora_keys = [k for k in sd if 'lora' in k.lower()]
        print(f"  [OK] State dict keys: {len(sd)}, LoRA keys: {len(lora_keys)}")
        print(f"  LoRA key samples: {lora_keys[:3]}")

        # 7. Simulate train_student.py save/load cycle
        save_dir = f"/tmp/smoke_test_{bb}"
        os.makedirs(save_dir, exist_ok=True)
        cfg = {"backbone": bb, "image_size": IMAGE_SIZE,
               "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_dropout": 0.1,
               "head_dropout": 0.1, "lora_mlp": False, "dora": False, "lora_init": "default"}
        torch.save({"state_dict": sd, "args": cfg}, f"{save_dir}/ckpt.pt")
        print(f"  [OK] Saved ckpt to {save_dir}/ckpt.pt")

        # 8. Reload and verify
        ck = torch.load(f"{save_dir}/ckpt.pt", map_location="cpu", weights_only=False)
        model2 = LoRAViTClassifier(
            backbone_key=bb, image_size=IMAGE_SIZE,
            num_classes=NUM_CLASSES, lora_r=LORA_R, lora_alpha=LORA_ALPHA
        )
        model2.load_state_dict(ck["state_dict"])
        model2.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                logits2 = model2(x)
        max_diff = (logits_eval.cpu() - logits2.cpu()).abs().max().item()
        print(f"  [OK] Reload verify, max diff: {max_diff:.6e}")

        results[bb] = "PASS"
        print(f"  >>> {bb}: ALL CHECKS PASSED <<<")

    except Exception as e:
        import traceback
        print(f"  [FAIL] {bb}: {e}")
        traceback.print_exc()
        results[bb] = f"FAIL: {e}"

    # Cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print(f"\n{'='*60}")
print("SMOKE TEST SUMMARY")
print(f"{'='*60}")
for bb, status in results.items():
    icon = "✅" if status == "PASS" else "❌"
    print(f"  {icon} {bb}: {status}")
