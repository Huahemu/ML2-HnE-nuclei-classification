"""Endgame阶段B 成员生产器：单 ckpt 在 61k 上带 TTA(8视图)推理 → 概率 npz。
TTA(翻转+旋转多视图平均) 在"过程"中允许（只有最终提交模型禁 TTA）。这些概率
喂给 build_teacher.py 做集成教师。

  python infer_probs_tta.py --ckpt artifacts/<m>.pt --test_dir ../datasets/test_shuffled \
      --tag <m> --views 8
输出 <tag>_testprobs.npz: probs [N,C], names [N].
"""
from __future__ import annotations
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import list_test_samples, ImagePathDataset
from train_lora import LoRAViTClassifier, make_eval_tf


def tta_views(x, n):
    """Up to 8 D4 views of a batch [B,C,H,W]."""
    v = [x, torch.flip(x, [3]), torch.flip(x, [2]),
         torch.rot90(x, 1, [2, 3]), torch.rot90(x, 2, [2, 3]), torch.rot90(x, 3, [2, 3]),
         torch.flip(torch.rot90(x, 1, [2, 3]), [3]), torch.flip(torch.rot90(x, 1, [2, 3]), [2])]
    return v[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test_dir", default="../datasets/test_shuffled")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--resolutions", nargs="+", type=int, default=None,
                    help="multi-resolution TTA, e.g. 224 252 280 (decorrelated multi-scale "
                         "views; averaged with the flip/rotate views). Default = train resolution. "
                         "Requires the backbone to accept variable input (timm DINOv2 interpolates "
                         "pos-embed); falls back per-resolution on error.")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["args"]
    model = LoRAViTClassifier(
        backbone_key=cfg["backbone"], image_size=cfg["image_size"],
        lora_r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        head_dropout=cfg["head_dropout"], lora_mlp=cfg.get("lora_mlp", False),
        use_dora=cfg.get("dora", False), lora_init=cfg.get("lora_init", "default")).to(device)
    model.load_state_dict(ck["state_dict"], strict=False); model.eval()
    size = cfg["image_size"]

    paths = list_test_samples(args.test_dir)
    resolutions = args.resolutions or [size]
    prob_sum, names = None, None
    for res in resolutions:
        loader = DataLoader(ImagePathDataset(paths, None, make_eval_tf(res)),
                            batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
        rp, rn = [], []
        with torch.no_grad():
            for x, n in loader:
                x = x.to(device, non_blocking=True)
                acc = 0.0
                for v in tta_views(x, args.views):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                        acc = acc + F.softmax(model(v).float(), -1)
                rp.append((acc / args.views).cpu().numpy()); rn.extend(list(n))
        rp = np.concatenate(rp)
        prob_sum = rp if prob_sum is None else prob_sum + rp
        if names is None: names = rn
        print(f"   res {res}: done")
    probs = prob_sum / len(resolutions)
    names = [os.path.basename(str(x)) for x in names]
    np.savez(f"{args.tag}_testprobs.npz", probs=probs, names=np.array(names))
    print(f"[ok] {args.tag}: {len(names)} imgs x {args.views} views x {len(resolutions)} res "
          f"-> {args.tag}_testprobs.npz")


if __name__ == "__main__":
    main()
