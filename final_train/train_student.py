"""COMPLETE pipeline trainer: trains one model on a pseudo-label MANIFEST with
the winning recipe + the new hooks the iterative scheme needs:
  * --manifest  filepath,label[,soft_0..soft_{C-1}]   (from curriculum_pseudo.py)
  * KL DISTILLATION on rows that carry teacher soft labels (pseudo rows); CE on
    one-hot rows (the 250 real labels)
  * --fold k    hold out fold k of the REAL labels for a clean OOF (-> oof_probs.npz
    for estimate_grade.py); pseudo rows are ALWAYS in train, never in OOF
  * EMA (0.999) + SWA-raw tail averaging  (the proven low-variance combo)
Saves a ckpt {state_dict, args} that loads in infer_probs_tta / build_teacher /
infer_submit / pseudolabel_61k exactly like any other.

NOTE: this is the ckpt-compatible (LoRAViTClassifier) reference. If your winning
recipe is block-unfreeze inside train_fusion.py, port these same 3 hooks
(manifest reader, KL on soft rows, fold-OOF) into it — the logic is identical.

  python train_student.py --manifest train_plus_pseudo_R2.csv --backbone vitb14 \
      --fold 0 --seed 0 --epochs 40 --distill_T 2.0 --tag iter2_vitb14_s0_f0
"""
from __future__ import annotations
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.model_selection import StratifiedKFold

from train_lora import LoRAViTClassifier, make_train_tf, make_eval_tf
from data import list_train_samples


def read_manifest(path, C):
    rows = []
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        for r in rd:
            soft = [float(r.get(f"soft_{k}", 0)) for k in range(C)]
            if sum(soft) == 0:                      # no soft cols -> one-hot from label
                soft = [1.0 if k == int(r["label"]) else 0.0 for k in range(C)]
            rows.append((r["filepath"], int(r["label"]), soft))
    return rows


class ManifestDS(Dataset):
    def __init__(self, rows, tf):
        self.rows = rows; self.tf = tf
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        p, y, soft = self.rows[i]
        x = self.tf(Image.open(p).convert("RGB"))
        return x, y, torch.tensor(soft, dtype=torch.float32)


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}
    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=None, help="if None, uses --train_dir real labels only")
    ap.add_argument("--train_dir", default="../dev_few_shot")
    ap.add_argument("--backbone", default="vitb14")
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--num_classes", type=int, default=5)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--fold", type=int, default=-1, help="hold out this fold of REAL labels for OOF (-1=none)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--enc_lr", type=float, default=1e-4)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--distill_T", type=float, default=2.0, help="KL temperature for soft (pseudo) rows")
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--swa_tail", type=int, default=10, help="avg raw weights over last K epochs")
    ap.add_argument("--use_ema", action="store_true", help="save EMA weights instead of SWA-raw")
    ap.add_argument("--tag", default="student")
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    C = args.num_classes

    rows = read_manifest(args.manifest, C) if args.manifest else \
        [(str(p), int(y), [1.0 if k == int(y) else 0.0 for k in range(C)])
         for p, y in zip(*list_train_samples(args.train_dir))]
    is_real = np.array([max(s) == 1.0 for _, _, s in rows])
    real_idx = np.where(is_real)[0]
    real_y = np.array([rows[i][1] for i in real_idx])

    oof_idx = np.array([], int)
    if args.fold >= 0:
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=0)
        splits = list(skf.split(real_idx, real_y))
        oof_local = splits[args.fold][1]
        oof_idx = real_idx[oof_local]                  # held-out REAL rows (clean OOF)
    train_rows = [rows[i] for i in range(len(rows)) if i not in set(oof_idx.tolist())]
    print(f"[info] manifest={args.manifest} train={len(train_rows)} (real {is_real.sum()}, "
          f"pseudo {len(rows)-is_real.sum()}), OOF={len(oof_idx)} fold={args.fold}")

    model = LoRAViTClassifier(backbone_key=args.backbone, image_size=args.image_size,
                              num_classes=C, lora_r=args.lora_r, lora_alpha=args.lora_alpha).to(device)
    opt = torch.optim.AdamW(model.param_groups(args.enc_lr, args.head_lr, args.wd))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    ema = EMA(model, args.ema_decay)

    loader = DataLoader(ManifestDS(train_rows, make_train_tf(args.image_size)),
                        batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.num_workers, pin_memory=True)
    swa_acc, swa_n = None, 0
    for ep in range(args.epochs):
        model.train()
        for x, y, soft in loader:
            x, y, soft = x.to(device), y.to(device), soft.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(x)
                hard = (soft.max(1).values == 1.0)         # one-hot rows -> CE
                loss = 0.0
                if hard.any():
                    loss = loss + F.cross_entropy(logits[hard].float(), y[hard])
                if (~hard).any():                          # soft rows -> KL distillation
                    T = args.distill_T
                    ls = F.log_softmax(logits[~hard].float() / T, dim=1)
                    loss = loss + F.kl_div(ls, soft[~hard], reduction="batchmean") * (T * T)
            opt.zero_grad(); loss.backward(); opt.step(); ema.update(model)
        sched.step()
        if ep >= args.epochs - args.swa_tail:              # SWA-raw tail averaging
            sd = {k: v.detach().clone().double() for k, v in model.state_dict().items()
                  if v.dtype.is_floating_point}
            if swa_acc is None: swa_acc = sd
            else:
                for k in swa_acc: swa_acc[k] += sd[k]
            swa_n += 1

    # choose final weights: SWA-raw (default) or EMA
    final = model.state_dict()
    if args.use_ema:
        for k, v in ema.shadow.items(): final[k] = v
    elif swa_acc is not None:
        for k in swa_acc: final[k] = (swa_acc[k] / swa_n).to(final[k].dtype)
    model.load_state_dict(final)

    cfg = {"backbone": args.backbone, "image_size": args.image_size,
           "lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "lora_dropout": 0.1,
           "head_dropout": 0.1, "lora_mlp": False, "dora": False, "lora_init": "default"}
    os.makedirs(f"ckpt_{args.tag}", exist_ok=True)
    torch.save({"state_dict": final, "args": cfg}, f"ckpt_{args.tag}/ckpt.pt")

    # clean OOF on held-out REAL fold
    if len(oof_idx):
        model.eval()
        probs, labels = [], []
        ev = make_eval_tf(args.image_size)
        with torch.no_grad():
            for i in oof_idx:
                p, y, _ = rows[i]
                x = ev(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    probs.append(F.softmax(model(x).float(), 1).cpu().numpy()[0])
                labels.append(y)
        np.savez(f"ckpt_{args.tag}/oof_probs.npz",
                 oof_probs=np.array(probs), labels=np.array(labels))
        print(f"[ok] saved ckpt + oof_probs.npz under ckpt_{args.tag}/")
    else:
        print(f"[ok] saved ckpt under ckpt_{args.tag}/ (no fold OOF)")


if __name__ == "__main__":
    main()
