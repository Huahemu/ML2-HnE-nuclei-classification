#!/usr/bin/env python
"""Encoder fine-tune + head — the accuracy centerpiece of the LLM/multimodal path.

Evidence (this project): the 5 classes are highly separable, but the signal is
LOW-LEVEL (stain colour / texture) — frozen high-level features + a probe top
out ~0.4, while the DINOv2 path reaches ~1.0 by fine-tuning early+late layers + a
head. This script applies that exact recipe to *large pretrained multimodal
encoders*, staying in the LLM/multimodal lane:

  * ``--encoder`` an **open_clip CLIP** id (clip_vitl14 / quiltnet_b32 /
    biomedclip — pathology-matched), OR
  * ``--encoder`` a **VLM id** (qwen3_vl_8b) -> fine-tune its *vision tower*
    (~0.6B, the 8B LLM is not used here).

We freeze the encoder, then unfreeze its first ``--first-blocks`` and last
``--last-blocks`` transformer blocks (+ the patch embedding with
``--unfreeze-embed``) and train a 5-way linear head on the pooled features, with
label-preserving geometric augmentation, 5-fold CV, OOF + submission.

Smoke first (loads encoder, 1 train step, 1 eval) before the full run:
    python experiments/mllm_07_encoder_finetune.py --encoder quiltnet_b32 --smoke
    python experiments/mllm_07_encoder_finetune.py --encoder qwen3_vl_8b   --smoke

Full runs:
    python experiments/mllm_07_encoder_finetune.py --encoder quiltnet_b32 \
        --first-blocks 1 --last-blocks 3 --unfreeze-embed --epochs 30 --write-oof
    python experiments/mllm_07_encoder_finetune.py --encoder qwen3_vl_8b \
        --last-blocks 4 --epochs 20 --folds 0 --write-oof
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from histo5 import config                                              # noqa: E402
from histo5.utils import set_seed                                      # noqa: E402
from histo5.data import load_splits                                    # noqa: E402
from histo5.data.dataset import load_image, scan_test_dir            # noqa: E402
from histo5.data.splits import default_split_path                     # noqa: E402
from histo5.data.transforms import build_train_transform, build_eval_transform  # noqa: E402
from histo5.backbones.clip import CLIP_REGISTRY                       # noqa: E402
from histo5.backbones.vlm import VLM_REGISTRY                         # noqa: E402
from histo5.backbones.dinov2 import BACKBONE_REGISTRY                 # noqa: E402
from histo5.eval import compute_metrics, aggregate_cv, format_report  # noqa: E402
from histo5.eval.oof import save_oof                                  # noqa: E402
from histo5.eval.submission import write_submission                  # noqa: E402


_STAIN = None  # ReinhardStainNorm instance, set by main() when --stain-norm


# --------------------------------------------------------------------------- #
# Unfreezing (model-agnostic, via the largest ModuleList = transformer blocks)
# --------------------------------------------------------------------------- #
def setup_unfreeze(tower, first_k, last_k, embed):
    from histo5.backbones.vlm_runtime import find_block_list
    for p in tower.parameters():
        p.requires_grad_(False)
    blocks = find_block_list(tower)
    nblk = len(blocks) if blocks is not None else 0
    if blocks is not None:
        idxs = set(range(min(first_k, nblk)))
        idxs |= set(range(max(0, nblk - last_k), nblk))
        for i in idxs:
            for p in blocks[i].parameters():
                p.requires_grad_(True)
    if embed:
        in_block = set()
        if blocks is not None:
            for blk in blocks:
                for p in blk.parameters():
                    in_block.add(id(p))
        for p in tower.parameters():           # patch embed / pos emb / pre-ln / proj
            if id(p) not in in_block:
                p.requires_grad_(True)
    n = sum(p.numel() for p in tower.parameters() if p.requires_grad)
    return n, nblk


def apply_lora(tower, lora_r, lora_alpha):
    """PEFT alternative to block-unfreezing: inject LoRA into the encoder's
    Linear layers. Far fewer trainable params => strong regularizer, which is
    the fix for UNI / ViT-L overfitting on 250 images. LoRA is injected IN PLACE
    so the encoder's normal forward uses it. Returns (n_trainable, n_blocks)."""
    from peft import LoraConfig, get_peft_model
    from histo5.backbones.vlm_runtime import find_block_list
    for p in tower.parameters():
        p.requires_grad_(False)
    # broad target list; PEFT matches whichever Linear names exist on this tower
    # (DINOv2/timm: qkv,proj,fc1,fc2 ; open_clip: c_fc,c_proj ; Qwen-VL: q/k/v/o_proj...)
    targets = ["qkv", "proj", "fc1", "fc2", "c_fc", "c_proj",
               "q_proj", "k_proj", "v_proj", "o_proj",
               "gate_proj", "up_proj", "down_proj"]
    cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05,
                     bias="none", target_modules=targets)
    get_peft_model(tower, cfg)
    n = sum(p.numel() for p in tower.parameters() if p.requires_grad)
    blocks = find_block_list(tower)
    return n, (len(blocks) if blocks is not None else 0)


def _run_tag(args):
    """Unique OOF/json name per config so diverse runs don't overwrite each
    other (the bug that made the diversity ensemble see only the last run)."""
    t = f"{args.encoder}_f{args.first_blocks}l{args.last_blocks}"
    if args.full_finetune:
        t += "_full"
    if args.lora_r and args.lora_r > 0:
        t += f"_lora{args.lora_r}"
    if args.unfreeze_embed:
        t += "_emb"
    if args.stain_norm:
        t += "_stain"
    if args.seed:
        t += f"_s{args.seed}"
    return t


def setup_strategy(tower, first_k, last_k, embed, lora_r, lora_alpha):
    """Composable PEFT strategy: LoRA + block-unfreezing are additive.

    When ``lora_r > 0`` AND ``first_k + last_k > 0`` (or ``embed``):
      1. LoRA is injected into ALL blocks (low-rank adapters on Linear layers).
      2. The specified early/late blocks are **additionally** fully unfrozen
         (their original weights are trainable too, on top of the LoRA adapters).
      3. The patch embedding is unfrozen if ``embed=True``.

    This gives the model both the regularisation of LoRA (in the middle layers)
    and the full capacity of unfrozen early/late layers — the best of both
    worlds for few-shot where LoRA alone is too restrictive (0.63) and
    block-unfreeze alone peaks at 0.69.

    When only one of LoRA / block-unfreeze is specified, falls back to the
    standalone version.
    """
    if lora_r and lora_r > 0:
        # Step 1: inject LoRA into all blocks
        n_lora, nblk = apply_lora(tower, lora_r, lora_alpha)

        # Step 2: if early/late unfreeze is also requested, add full gradients
        # on top of LoRA for those specific blocks
        if first_k > 0 or last_k > 0 or embed:
            from histo5.backbones.vlm_runtime import find_block_list
            blocks = find_block_list(tower)
            nblk2 = len(blocks) if blocks is not None else 0
            if blocks is not None:
                idxs = set(range(min(first_k, nblk2)))
                idxs |= set(range(max(0, nblk2 - last_k), nblk2))
                for i in idxs:
                    for p in blocks[i].parameters():
                        p.requires_grad_(True)
            if embed:
                in_block = set()
                if blocks is not None:
                    for blk in blocks:
                        for p in blk.parameters():
                            in_block.add(id(p))
                for p in tower.parameters():
                    if id(p) not in in_block:
                        p.requires_grad_(True)
            n = sum(p.numel() for p in tower.parameters() if p.requires_grad)
            return n, nblk2
        return n_lora, nblk
    return setup_unfreeze(tower, first_k, last_k, embed)


# --------------------------------------------------------------------------- #
# Encoder adapters: pooled(pil_list, train) -> [B, D] features (grad-capable)
# --------------------------------------------------------------------------- #
class CLIPEncoder:
    """Fine-tune a CLIP-family image encoder + head. Handles open_clip, CONCH
    (encode_image trunk features) and MUSK (masked-modeling, ~SSL — the most
    promising non-open_clip shot; use --image-size 384 for MUSK, 224 for CONCH)."""

    def __init__(self, clip_id, device, first_k, last_k, embed, image_size, aug,
                 lora_r=0, lora_alpha=16):
        from histo5.backbones.clip import load_clip
        self.wrap = load_clip(clip_id, device=device)
        self.backend = self.wrap.spec.backend
        # submodule holding the transformer blocks we (un)freeze:
        self.tower = self.wrap.model.visual if self.backend == "open_clip" else self.wrap.model
        self.device = device
        self.dtype = next(self.tower.parameters()).dtype
        self.image_size = image_size
        self.train_tf = build_train_transform(image_size, aug,
                                              self.wrap.image_mean, self.wrap.image_std,
                                              stain=_STAIN)
        self.eval_tf = build_eval_transform(image_size,
                                            self.wrap.image_mean, self.wrap.image_std,
                                            stain=_STAIN)
        self.n_trainable, self.n_blocks = setup_strategy(self.tower, first_k, last_k, embed, lora_r, lora_alpha)
        self.dim = self.wrap.dim
        self.micro_bs = None                       # one batched graph is fine

    def pooled(self, pil_list, train):
        import torch
        tf = self.train_tf if train else self.eval_tf
        x = torch.stack([tf(im) for im in pil_list]).to(self.device, self.dtype)
        if self.backend == "open_clip":
            return self.wrap.model.visual(x)                              # [B, dim]
        if self.backend == "conch":  # trunk features (better for probing/FT)
            return self.wrap.model.encode_image(x, proj_contrast=False, normalize=False)
        if self.backend == "musk":   # grad-capable (no inference_mode), single-scale
            return self.wrap.model(image=x, with_head=False, out_norm=False,
                                   ms_aug=False, return_global=True)[0]
        raise NotImplementedError(f"finetune backend {self.backend!r} not supported")

    def enc_params(self):
        return [p for p in self.tower.parameters() if p.requires_grad]

    def set_train(self, flag):
        self.tower.train(flag)


class VLMEncoder:
    def __init__(self, vlm_id, device, first_k, last_k, embed, image_size, micro_bs,
                 lora_r=0, lora_alpha=16):
        from histo5.backbones.vlm_runtime import (load_vlm, _find_vision_tower,
                                                  vlm_pooled_features)
        self._pool = vlm_pooled_features
        model, processor, _ = load_vlm(vlm_id, device=device, four_bit=False)
        self._model = model
        self.processor = processor
        self.tower = _find_vision_tower(model)
        # FIX: the model loads in bf16; AdamW at lr~1e-5 on bf16 params rounds
        # updates to zero (silent non-learning). Cast the *whole vision tower* to
        # fp32 master weights (~2-3GB, the 8B LLM is untouched) so it trains.
        self.tower.float()
        self.device = device
        self.image_size = image_size
        self.micro_bs = max(1, int(micro_bs))      # per-image accum -> no OOM
        self.n_trainable, self.n_blocks = setup_strategy(self.tower, first_k, last_k, embed, lora_r, lora_alpha)
        # discover feature dim with one frozen forward on a grey patch
        from PIL import Image
        dummy = Image.new("RGB", (image_size, image_size), (200, 180, 200))
        self.dim = self._pool(self.tower, processor, [dummy], device,
                              image_size, requires_grad=False).shape[1]

    def pooled(self, pil_list, train):
        return self._pool(self.tower, self.processor, pil_list, self.device,
                          self.image_size, requires_grad=train)

    def enc_params(self):
        return [p for p in self.tower.parameters() if p.requires_grad]

    def set_train(self, flag):
        self.tower.train(flag)


class DINOv2Encoder:
    """Fine-tune a DINOv2 (general or pathology: UNI / Phikon-v2 / Virchow2)
    ViT + head. This is the SSL family whose self-supervised features RETAIN the
    low-level stain/texture signal, so unfreezing the patch-embed + early blocks
    (``--first-blocks --unfreeze-embed``) actually helps here — the recipe that
    reaches ~1.0. cls_mean pooling matches the project's best frozen-probe runs."""

    def __init__(self, bb_id, device, first_k, last_k, embed, image_size, aug,
                 feature="cls_mean", lora_r=0, lora_alpha=16):
        from histo5.backbones.dinov2 import load_backbone
        self.wrap = load_backbone(bb_id, device=device, feature=feature,
                                  img_size=image_size)
        self.tower = self.wrap.model                 # timm ViT (.blocks, .patch_embed)
        self.device = device
        self.dtype = next(self.tower.parameters()).dtype
        self.image_size = image_size
        self.train_tf = build_train_transform(image_size, aug,
                                              config.IMAGENET_MEAN, config.IMAGENET_STD,
                                              stain=_STAIN)
        self.eval_tf = build_eval_transform(image_size,
                                            config.IMAGENET_MEAN, config.IMAGENET_STD,
                                            stain=_STAIN)
        self.n_trainable, self.n_blocks = setup_strategy(self.tower, first_k, last_k, embed, lora_r, lora_alpha)
        self.dim = self.wrap.dim
        self.micro_bs = None

    def pooled(self, pil_list, train):
        import torch
        tf = self.train_tf if train else self.eval_tf
        x = torch.stack([tf(im) for im in pil_list]).to(self.device, self.dtype)
        return self.wrap.embed(x)                     # [B, dim] (cls / mean / cls_mean)

    def enc_params(self):
        return [p for p in self.tower.parameters() if p.requires_grad]

    def set_train(self, flag):
        self.tower.train(flag)


def build_encoder(args, device):
    # --full-finetune unfreezes every block + the embedding (use for the small
    # open_clip ViTs; for the VLM tower prefer --last-blocks to stay in memory).
    first_k = 9999 if args.full_finetune else args.first_blocks
    last_k = 9999 if args.full_finetune else args.last_blocks
    embed = True if args.full_finetune else args.unfreeze_embed
    if args.encoder in BACKBONE_REGISTRY:
        return DINOv2Encoder(args.encoder, device, first_k, last_k, embed,
                             args.image_size, args.aug, args.dino_feature,
                             args.lora_r, args.lora_alpha)
    if args.encoder in CLIP_REGISTRY:
        return CLIPEncoder(args.encoder, device, first_k, last_k,
                           embed, args.image_size, args.aug,
                           args.lora_r, args.lora_alpha)
    if args.encoder in VLM_REGISTRY:
        return VLMEncoder(args.encoder, device, first_k, last_k,
                          embed, args.image_size, args.vlm_micro_bs,
                          args.lora_r, args.lora_alpha)
    raise KeyError(f"unknown encoder {args.encoder!r} (not in CLIP or VLM registry)")


# --------------------------------------------------------------------------- #
# Train one fold
# --------------------------------------------------------------------------- #
def train_fold(args, device, samples, y, tr, va, fold, test_paths=None):
    import torch
    import torch.nn as nn

    enc = build_encoder(args, device)
    print(f"  encoder dim={enc.dim}  trainable_enc_params={enc.n_trainable/1e6:.2f}M "
          f"(of {enc.n_blocks} blocks)")
    import math
    head = nn.Linear(enc.dim, config.NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(
        [{"params": enc.enc_params(), "lr": args.enc_lr},
         {"params": head.parameters(), "lr": args.head_lr}],
        weight_decay=args.weight_decay)
    # Linear warmup -> cosine decay (the schedule that made the DINOv2 PEFT runs
    # work). Without it, a high enc-lr destabilizes and a low one under-trains.
    warm = max(1, int(args.warmup_frac * args.epochs))

    def lr_scale(ep):
        if ep < warm:
            return (ep + 1) / warm
        prog = (ep - warm) / max(1, args.epochs - warm)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    rng = np.random.default_rng(config.DEFAULT_SEED + args.seed * 997 + fold)
    paths = [s.path for s in samples]

    def tta_variants(im):
        from PIL import Image
        return [im, im.transpose(Image.FLIP_LEFT_RIGHT),
                im.transpose(Image.FLIP_TOP_BOTTOM), im.transpose(Image.ROTATE_180)]

    def run_epoch(idxs, train):
        enc.set_train(train); head.train(train)
        probs = np.zeros((len(idxs), config.NUM_CLASSES), dtype=np.float32)
        order = rng.permutation(len(idxs)) if train else np.arange(len(idxs))
        tot = 0.0
        for b in range(0, len(order), args.batch_size):
            sel = order[b:b + args.batch_size]
            gi = [idxs[j] for j in sel]
            pil = [load_image(paths[g]) for g in gi]
            yb = torch.tensor(y[gi], dtype=torch.long, device=device)
            if train:
                # Gradient accumulation in micro-chunks so only one autograd
                # graph is live at a time (open_clip: one chunk; VLM: small) —
                # avoids OOM from retaining many per-image vision-tower graphs.
                opt.zero_grad()
                micro = enc.micro_bs or len(sel)
                for ms in range(0, len(sel), micro):
                    cp = pil[ms:ms + micro]
                    cy = yb[ms:ms + micro]
                    feats = enc.pooled(cp, train=True)
                    loss = ce(head(feats.float()), cy) * (len(cp) / len(sel))
                    loss.backward()
                    tot += float(loss.item())
                torch.nn.utils.clip_grad_norm_(
                    list(head.parameters()) + enc.enc_params(), 1.0)
                opt.step(); opt.zero_grad()
            else:
                with torch.no_grad():
                    if args.tta:
                        variants_per = [tta_variants(im) for im in pil]
                        nv = len(variants_per[0])
                        p = np.zeros((len(pil), config.NUM_CLASSES), dtype=np.float32)
                        for vi in range(nv):
                            bv = [vp[vi] for vp in variants_per]
                            feats = enc.pooled(bv, train=False)
                            p += torch.softmax(head(feats.float()), 1).cpu().numpy()
                        p /= nv
                    else:
                        feats = enc.pooled(pil, train=False)
                        p = torch.softmax(head(feats.float()), 1).cpu().numpy()
                for r, j in enumerate(sel):
                    probs[j] = p[r]
        return tot, probs

    best = {"f1": -1.0, "probs": None}
    for ep in range(args.epochs):
        loss, _ = run_epoch(list(tr), train=True)
        sched.step()
        _, vprobs = run_epoch(list(va), train=False)
        m = compute_metrics(y[va], vprobs.argmax(1))["macro_f1"]
        if m > best["f1"]:
            best = {"f1": m, "probs": vprobs}
        print(f"    fold{fold} ep{ep+1}/{args.epochs} loss={loss/max(1,len(tr)//args.batch_size):.4f} "
              f"val_macroF1={m:.4f} (best {best['f1']:.4f})")
    # --- predict the released test set with THIS fold's model (reuses the same
    #     TTA eval path as validation); caller averages test_probs over folds ---
    test_probs = None
    if test_paths is not None:
        enc.set_train(False); head.train(False)
        test_probs = np.zeros((len(test_paths), config.NUM_CLASSES), dtype=np.float32)
        with torch.no_grad():
            for b in range(0, len(test_paths), args.batch_size):
                pil = [load_image(p) for p in test_paths[b:b + args.batch_size]]
                if args.test_tta:
                    vper = [tta_variants(im) for im in pil]; nv = len(vper[0])
                    p = np.zeros((len(pil), config.NUM_CLASSES), dtype=np.float32)
                    for vi in range(nv):
                        feats = enc.pooled([vp[vi] for vp in vper], train=False)
                        p += torch.softmax(head(feats.float()), 1).cpu().numpy()
                    p /= nv
                else:
                    feats = enc.pooled(pil, train=False)
                    p = torch.softmax(head(feats.float()), 1).cpu().numpy()
                test_probs[b:b + len(pil)] = p
    del enc, head, opt
    import gc; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best["f1"], best["probs"], test_probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True,
                    help="open_clip CLIP id (quiltnet_b32/clip_vitl14/biomedclip) or VLM id (qwen3_vl_8b)")
    ap.add_argument("--first-blocks", type=int, default=0)
    ap.add_argument("--last-blocks", type=int, default=3)
    ap.add_argument("--unfreeze-embed", action="store_true",
                    help="also tune the patch embedding / pos-emb (captures low-level stain signal)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16,
                    help="effective batch (CLIP runs it in one graph; VLM accumulates)")
    ap.add_argument("--vlm-micro-bs", type=int, default=2,
                    help="VLM per-step micro-batch for grad accumulation (keep small to fit 32GB)")
    ap.add_argument("--enc-lr", type=float, default=5e-5,
                    help="encoder LR; try 1e-4 for partial unfreeze, ~3e-5 for --full-finetune")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.1)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--lora-r", type=int, default=0,
                    help="if >0, inject LoRA (PEFT) into all blocks; can be "
                         "combined with --first-blocks/--last-blocks/--unfreeze-embed "
                         "for composable LoRA+block-unfreeze")
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--full-finetune", action="store_true",
                    help="unfreeze ALL blocks + embedding (small open_clip ViTs only)")
    ap.add_argument("--tta", action="store_true",
                    help="test-time augmentation (flips + 180deg) averaged at eval")
    ap.add_argument("--stain-norm", action="store_true",
                    help="Reinhard H&E stain normalization preprocessing (DINOv2/CLIP encoders)")
    ap.add_argument("--aug", default="light", choices=["none", "light", "medium"])
    ap.add_argument("--dino-feature", default="cls_mean",
                    choices=["cls", "mean", "cls_mean"],
                    help="DINOv2 pooling (cls_mean matches the best frozen-probe runs)")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--folds", default="all", help="'0' single fold or 'all'")
    ap.add_argument("--seed", type=int, default=0,
                    help="seed offset for seed-ensembling (run with 0,1,2 then fuse the distinct OOFs)")
    ap.add_argument("--run-name", default=None,
                    help="override OOF/json name (default: auto config tag so runs don't collide)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--write-oof", action="store_true")
    ap.add_argument("--test-dir", default=None)
    ap.add_argument("--test-tta", action="store_true",
                    help="TTA on the 61k test too (4x slower); OFF by default — "
                         "val OOF still uses --tta, only the big test set skips TTA")
    ap.add_argument("--submit", default=None)
    ap.add_argument("--pseudo-csv", default=None,
                    help="CSV (test_filename,label) from select_pseudo.py; these test "
                         "imgs are added to TRAIN folds ONLY (never validation / OOF)")
    args = ap.parse_args()

    set_seed(config.DEFAULT_SEED + args.seed)
    config.ensure_dirs()
    samples, splits, _ = load_splits(
        default_split_path(config.DEFAULT_N_SPLITS, config.DEFAULT_SEED))
    y = np.array([s.label for s in samples])
    filenames = [s.filename for s in samples]
    n_orig = len(samples)                       # the clean 250 (val/OOF use ONLY these)

    # accepted pseudo-labels -> EXTRA TRAIN-only samples (never in any fold's val/OOF)
    pseudo_idx = np.array([], dtype=int)
    if args.pseudo_csv:
        import csv as _csv
        troot = Path(args.test_dir) if args.test_dir else config.TEST_DIR
        tmap = {s.filename: s for s in scan_test_dir(troot)}
        ps_s, ps_y = [], []
        for r in _csv.DictReader