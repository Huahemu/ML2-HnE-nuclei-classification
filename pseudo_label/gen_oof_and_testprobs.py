#!/usr/bin/env python3
"""Generate OOF predictions and 61k test_probs for each checkpoint.

Uses FusionViTClassifier from train_fusion.py to load ckpts.
Produces: <ckpt_dir>/oof_probs.npz and <tag>_testprobs.npz

Usage:
  cd /root/autodl-tmp/ML_2_final
  python friend_script_v3/gen_oof_and_testprobs.py \
      --ckpt_list fusion_results_v7/multiseed_s42/fold0/round_0/ckpt.pt \
                   fusion_results_v7/soup_trimmed/fold0/round_0/ckpt.pt \
      --test_dir datasets/test_shuffled \
      --train_dir datasets/raw \
      --out_dir friend_script_v3/teacher_probs \
      --n_folds 5 \
      --views 8 \
      --batch_size 128
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
from argparse import Namespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as T
from sklearn.model_selection import StratifiedKFold

# Add friend_script_fusion to path so we can import FusionViTClassifier
sys.path.insert(0, str(Path(__file__).parent.parent / "friend_script_fusion"))
from train_fusion import FusionViTClassifier

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
NUM_CLASSES = 5
CLASS_NAMES = [f"Class_{i}" for i in range(NUM_CLASSES)]


def make_eval_tf(image_size):
    return T.Compose([
        T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class SimpleImageDataset(torch.utils.data.Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        from PIL import Image
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


class TestImageDataset(torch.utils.data.Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        from PIL import Image
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), os.path.basename(self.paths[idx])


def tta_views(x, n=8):
    v = [x, torch.flip(x, [3]), torch.flip(x, [2]),
         torch.rot90(x, 1, [2, 3]), torch.rot90(x, 2, [2, 3]), torch.rot90(x, 3, [2, 3]),
         torch.flip(torch.rot90(x, 1, [2, 3]), [3]), torch.flip(torch.rot90(x, 1, [2, 3]), [2])]
    return v[:n]


def load_model(ckpt_path, device="cuda"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ck["args"]
    if isinstance(args, dict):
        args = Namespace(**args)
    model = FusionViTClassifier(args, device=device)
    state_dict = ck.get("state_dict", ck.get("model", {}))
    model.load_state_dict(state_dict)
    model.eval()
    return model, args


def predict_probs(model, loader, device, tta_views_n=0):
    """Predict probabilities for a dataloader. Returns [N, C] numpy array."""
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            imgs = batch[0].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device=="cuda"):
                logits = model(imgs)
            probs = F.softmax(logits.float(), dim=1)
            if tta_views_n > 1:
                for v in tta_views(imgs, tta_views_n)[1:]:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device=="cuda"):
                        lv = model(v)
                    probs += F.softmax(lv.float(), dim=1)
                probs /= tta_views_n
            all_probs.append(probs.cpu().numpy())
    return np.concatenate(all_probs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_list", nargs="+", required=True)
    ap.add_argument("--test_dir", default="datasets/test_shuffled")
    ap.add_argument("--train_dir", default="datasets/raw")
    ap.add_argument("--out_dir", default="friend_script_v3/teacher_probs")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=128)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load training data
    train_paths, train_labels = [], []
    for c in range(NUM_CLASSES):
        cdir = os.path.join(args.train_dir, CLASS_NAMES[c])
        for f in sorted(os.listdir(cdir)):
            if f.endswith(('.png', '.jpg', '.jpeg', '.tif', '.bmp')):
                train_paths.append(os.path.join(cdir, f))
                train_labels.append(c)
    train_paths = np.array(train_paths)
    train_labels = np.array(train_labels)
    print(f"[info] {len(train_paths)} training images, {NUM_CLASSES} classes")

    # Load test data
    test_paths = sorted([
        os.path.join(args.test_dir, f)
        for f in os.listdir(args.test_dir)
        if f.endswith(('.png', '.jpg', '.jpeg', '.tif', '.bmp'))
    ])
    test_names = [os.path.basename(p) for p in test_paths]
    print(f"[info] {len(test_paths)} test images")

    for ckpt_path in args.ckpt_list:
        tag = Path(ckpt_path).parent.parent.parent.name  # e.g., multiseed_s42, soup_trimmed
        print(f"\n{'='*60}")
        print(f"Processing: {tag} ({ckpt_path})")
        print(f"{'='*60}")

        model, ckpt_args = load_model(ckpt_path, device)
        image_size = getattr(ckpt_args, 'image_size', 224)
        eval_tf = make_eval_tf(image_size)

        # === Generate OOF predictions ===
        oof_path = os.path.join(args.out_dir, f"{tag}_oof_probs.npz")
        if os.path.exists(oof_path):
            print(f"  [skip] OOF already exists: {oof_path}")
        else:
            print(f"  Generating {args.n_folds}-fold OOF predictions...")
            skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=42)
            oof_probs = np.zeros((len(train_paths), NUM_CLASSES), dtype=np.float32)

            for fold_i, (train_idx, val_idx) in enumerate(skf.split(train_paths, train_labels)):
                val_paths_fold = train_paths[val_idx]
                val_labels_fold = train_labels[val_idx]
                ds = SimpleImageDataset(val_paths_fold, val_labels_fold, eval_tf)
                loader = DataLoader(ds, batch_size=args.batch_size, num_workers=4, pin_memory=True)
                probs = predict_probs(model, loader, device, tta_views_n=0)  # No TTA for OOF
                oof_probs[val_idx] = probs
                print(f"    Fold {fold_i}: {len(val_idx)} samples")

            np.savez(oof_path, oof_probs=oof_probs, labels=train_labels)
            print(f"  [ok] Saved OOF: {oof_path}")

        # === Generate 61k test predictions (with TTA) ===
        test_path = os.path.join(args.out_dir, f"{tag}_testprobs.npz")
        if os.path.exists(test_path):
            print(f"  [skip] Test probs already exists: {test_path}")
        else:
            print(f"  Generating 61k test predictions (TTA x{args.views})...")
            ds = TestImageDataset(test_paths, eval_tf)
            loader = DataLoader(ds, batch_size=args.batch_size, num_workers=4, pin_memory=True)
            probs = predict_probs(model, loader, device, tta_views_n=args.views)
            np.savez(test_path, probs=probs.astype(np.float32), names=np.array(test_names))
            print(f"  [ok] Saved test probs: {test_path}")

        del model
        torch.cuda.empty_cache()

    print(f"\n{'='*60}")
    print("All done! Now run build_teacher.py:")
    print(f"  cd {args.out_dir} && python ../build_teacher.py \\")
    print(f"    --probs *_testprobs.npz --oofs *_oof_probs.npz \\")
    print(f"    --prior 0.40 0.09 0.15 0.19 0.18 --drop_below 0.05 --out teacher_dry.npz")


if __name__ == "__main__":
    main()
