"""N1: self-supervised CONTINUATION (DINO self-distillation) of the DINOv2 ViT-B
backbone on the 61,881 UNLABELED test images, to domain-adapt features to H&E
nuclei BEFORE the few-shot readout. Compliant: single model, no labels, no TTA;
uses only the unlabeled pool (transductive). This attacks the feature bottleneck
(frozen probe is only 0.47 because ImageNet features mismatch the domain) and is
the highest-potential new module.

Reference: Caron et al. "Emerging Properties in Self-Supervised ViTs" (DINO, 2021).

Output: `dino_backbone.pt` = a timm-compatible state_dict for the adapted ViT-B.
INTEGRATION (downstream, 2 lines in train_lora._build_backbone, after create_model):
    if backbone_ckpt: m.load_state_dict(torch.load(backbone_ckpt, map_location='cpu'), strict=False)
then train the winning recipe with --backbone_ckpt dino_backbone.pt.

Relative paths. Run from friend_script_complete:
  python ssl_continue.py --backbone dinov2_vitb14_reg --pool_dir ../datasets/test_shuffled \
      --epochs 30 --batch_size 64 --out dino_backbone.pt
"""
from __future__ import annotations
import argparse
import math
import os
import glob

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
import timm

from train_lora import TIMM_MODEL_NAMES


# ----------------------------- multi-crop aug -----------------------------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DataAugmentationDINO:
    """2 global crops + `n_local` local crops. Gentle photometric aug (H&E:
    strong color jitter is harmful, so jitter is kept mild and hue=0)."""
    def __init__(self, global_size=224, local_size=98, n_local=6,
                 global_scale=(0.4, 1.0), local_scale=(0.05, 0.4)):
        self.n_local = n_local
        flip_jit = T.Compose([
            T.RandomHorizontalFlip(0.5),
            T.RandomApply([T.ColorJitter(0.2, 0.2, 0.2, 0.0)], p=0.6),
            T.RandomGrayscale(p=0.1),
        ])
        norm = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        self.global1 = T.Compose([
            T.RandomResizedCrop(global_size, scale=global_scale, interpolation=T.InterpolationMode.BICUBIC),
            flip_jit, T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=1.0), norm])
        self.global2 = T.Compose([
            T.RandomResizedCrop(global_size, scale=global_scale, interpolation=T.InterpolationMode.BICUBIC),
            flip_jit, T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.1), norm])
        self.local = T.Compose([
            T.RandomResizedCrop(local_size, scale=local_scale, interpolation=T.InterpolationMode.BICUBIC),
            flip_jit, T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.5), norm])

    def __call__(self, img):
        crops = [self.global1(img), self.global2(img)]
        crops += [self.local(img) for _ in range(self.n_local)]
        return crops


class PoolDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths; self.transform = transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB"))


def collate_crops(batch):
    """batch: list of [crop0..cropN] -> list over crops of stacked tensors,
    grouped so same-resolution crops can be forwarded together."""
    n_crops = len(batch[0])
    return [torch.stack([b[i] for b in batch]) for i in range(n_crops)]


# ----------------------------- DINO modules -----------------------------
class DINOHead(nn.Module):
    def __init__(self, in_dim, out_dim=8192, hidden=2048, bottleneck=256, nlayers=3):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden), nn.GELU()]
        for _ in range(nlayers - 2):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        layers += [nn.Linear(hidden, bottleneck)]
        self.mlp = nn.Sequential(*layers)
        self.last = nn.utils.weight_norm(nn.Linear(bottleneck, out_dim, bias=False))
        self.last.weight_g.data.fill_(1); self.last.weight_g.requires_grad = False

    def forward(self, x):
        x = self.mlp(x)
        x = F.normalize(x, dim=-1, p=2)
        return self.last(x)


class MultiCropWrapper(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head
    def forward(self, crops):
        # group consecutive crops of equal resolution into one forward pass
        idx, out = 0, []
        sizes = torch.tensor([c.shape[-1] for c in crops])
        uniq = torch.unique_consecutive(sizes, return_counts=True)[1]
        start = 0
        for cnt in uniq:
            cnt = int(cnt)
            batch = torch.cat(crops[start:start + cnt], dim=0)
            out.append(self.backbone(batch))
            start += cnt
        feats = torch.cat(out, dim=0)
        return self.head(feats)


class DINOLoss(nn.Module):
    def __init__(self, out_dim, n_crops, warmup_teacher_temp=0.04, teacher_temp=0.04,
                 warmup_epochs=10, n_epochs=30, student_temp=0.1, center_mom=0.9):
        super().__init__()
        self.student_temp = student_temp
        self.center_mom = center_mom
        self.n_crops = n_crops
        self.register_buffer("center", torch.zeros(1, out_dim))
        self.teacher_temp_schedule = np.concatenate((
            np.linspace(warmup_teacher_temp, teacher_temp, warmup_epochs),
            np.ones(max(0, n_epochs - warmup_epochs)) * teacher_temp))

    def forward(self, student_out, teacher_out, epoch):
        s = (student_out / self.student_temp).chunk(self.n_crops)
        tt = self.teacher_temp_schedule[min(epoch, len(self.teacher_temp_schedule) - 1)]
        t = F.softmax((teacher_out - self.center) / tt, dim=-1).detach().chunk(2)  # 2 global
        total, n = 0.0, 0
        for ti, tq in enumerate(t):
            for si, sq in enumerate(s):
                if si == ti:
                    continue
                total += torch.sum(-tq * F.log_softmax(sq, dim=-1), dim=-1).mean()
                n += 1
        self._update_center(teacher_out)
        return total / max(n, 1)

    @torch.no_grad()
    def _update_center(self, teacher_out):
        c = teacher_out.mean(dim=0, keepdim=True)
        self.center = self.center * self.center_mom + c * (1 - self.center_mom)


def cosine_sched(base, final, epochs, niter, warmup=0):
    warm = np.linspace(0, base, warmup * niter) if warmup else np.array([])
    iters = np.arange((epochs - warmup) * niter)
    cos = final + 0.5 * (base - final) * (1 + np.cos(np.pi * iters / len(iters)))
    return np.concatenate((warm, cos))


def build_backbone(key, img_size):
    m = timm.create_model(TIMM_MODEL_NAMES[key], pretrained=True, num_classes=0,
                          img_size=img_size, dynamic_img_size=True)
    return m, m.num_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="vitb14",
                    help="timm key: vitb14 / vits14 / vitl14 (the actual keys in features.py)")
    ap.add_argument("--pool_dir", default="../datasets/test_shuffled")
    ap.add_argument("--extra_dir", default="../dev_few_shot",
                    help="also include the 250 train imgs in the SSL pool (no labels used)")
    ap.add_argument("--global_size", type=int, default=224)
    ap.add_argument("--local_size", type=int, default=98)
    ap.add_argument("--n_local", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--warmup_epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--final_lr", type=float, default=1e-6)
    ap.add_argument("--wd", type=float, default=0.04)
    ap.add_argument("--out_dim", type=int, default=8192)
    ap.add_argument("--momentum_teacher", type=float, default=0.996)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--out", default="dino_backbone.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = sorted(glob.glob(os.path.join(args.pool_dir, "**", "*.png"), recursive=True))
    if args.extra_dir:
        paths += sorted(glob.glob(os.path.join(args.extra_dir, "**", "*.png"), recursive=True))
    print(f"[info] SSL pool = {len(paths)} unlabeled images, backbone={args.backbone}")

    aug = DataAugmentationDINO(args.global_size, args.local_size, args.n_local)
    loader = DataLoader(PoolDataset(paths, aug), batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True, drop_last=True,
                        collate_fn=collate_crops)

    sb, feat_dim = build_backbone(args.backbone, args.global_size)
    tb, _ = build_backbone(args.backbone, args.global_size)
    student = MultiCropWrapper(sb, DINOHead(feat_dim, args.out_dim)).to(device)
    teacher = MultiCropWrapper(tb, DINOHead(feat_dim, args.out_dim)).to(device)
    teacher.load_state_dict(student.state_dict())
    for p in teacher.parameters():
        p.requires_grad = False

    n_crops = 2 + args.n_local
    dino_loss = DINOLoss(args.out_dim, n_crops, warmup_epochs=args.warmup_epochs,
                         n_epochs=args.epochs).to(device)
    opt = torch.optim.AdamW(student.parameters(), weight_decay=args.wd)
    niter = len(loader)
    lr_sched = cosine_sched(args.lr, args.final_lr, args.epochs, niter, args.warmup_epochs)
    mom_sched = cosine_sched(args.momentum_teacher, 1.0, args.epochs, niter)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    step = 0
    for epoch in range(args.epochs):
        student.train()
        run = 0.0
        for crops in loader:
            for g in opt.param_groups:
                g["lr"] = lr_sched[min(step, len(lr_sched) - 1)]
            crops = [c.to(device, non_blocking=True) for c in crops]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                s_out = student(crops)
                with torch.no_grad():
                    t_out = teacher(crops[:2])          # global crops only
                loss = dino_loss(s_out, t_out, epoch)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0)
            scaler.step(opt); scaler.update()
            with torch.no_grad():                       # EMA teacher update
                m = mom_sched[min(step, len(mom_sched) - 1)]
                for ps, pt in zip(student.parameters(), teacher.parameters()):
                    pt.mul_(m).add_((1 - m) * ps.detach())
            run += float(loss); step += 1
        print(f"[epoch {epoch+1}/{args.epochs}] loss={run/niter:.4f} lr={lr_sched[min(step-1,len(lr_sched)-1)]:.2e}")

    # save the adapted backbone (student) in timm-loadable form
    torch.save(student.backbone.state_dict(), args.out)
    print(f"[ok] saved domain-adapted backbone -> {args.out}\n"
          f"      load it in train_lora._build_backbone via --backbone_ckpt (strict=False).")


if __name__ == "__main__":
    main()
