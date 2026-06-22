#!/usr/bin/env python
"""Generative-VLM QLoRA instruction tuning (core generative method, plan §4-§6).

Fine-tunes a chat VLM (default Qwen3-VL-8B-Instruct) with 4-bit QLoRA so it
classifies an H&E patch. Each training example is one chat turn:

    <image> + "<classification instruction>"  ->  assistant: "Class_3"

Key choices (all wired up here, no manual edits needed):
  * 4-bit NF4 + bf16 compute; LoRA on the LLM attention/MLP projections (r=16).
  * One example per step + gradient accumulation — robust across VLM families
    (no cross-sample image-token padding bugs); 200 imgs/fold is fast on a 5090.
  * The instruction embeds the de-anonymized class meanings (run
    ``mllm_01 --identify`` first) for a big SFT/zero-shot boost.
  * **Classification readout = multiple-choice scoring**, not free generation:
    we read the model's log-prob for each ``Class_X`` answer -> softmax -> argmax.
    This never fails to parse and yields probabilities for the ensemble.
    (``--gen-demos N`` additionally prints N free-text answers for the report.)

Typical runs:
    # 0) smoke-test the whole pipeline on a handful of images (do this first!)
    HF_ENDPOINT=https://hf-mirror.com python experiments/mllm_03_vlm_qlora.py \
        --vlm qwen3_vl_8b --smoke

    # 1) one-fold validation
    python experiments/mllm_03_vlm_qlora.py --vlm qwen3_vl_8b --epochs 3 --lora-r 16

    # 2) full 5-fold OOF for the ensemble
    python experiments/mllm_03_vlm_qlora.py --vlm qwen3_vl_8b --folds all --write-oof

    # 3) final model on all 250 imgs -> test submission
    python experiments/mllm_03_vlm_qlora.py --vlm qwen3_vl_8b --train-all \
        --test-dir datasets/test --submit submissions/qlora_qwen3vl8b.csv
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
from histo5.data.dataset import load_image, scan_test_dir             # noqa: E402
from histo5.data.splits import default_split_path                     # noqa: E402
from histo5.backbones.vlm import get_vlm_spec                         # noqa: E402
from histo5.eval import compute_metrics, aggregate_cv, format_report  # noqa: E402
from histo5.eval.oof import save_oof                                  # noqa: E402
from histo5.eval.submission import write_submission                  # noqa: E402
from histo5.text import semantic_names                                # noqa: E402


def build_semantic_instruction(sem):
    """Instruction that names each class + its de-anonymized tissue meaning."""
    lines = "; ".join(f"{config.CLASS_NAMES[i]} = {sem[i]}"
                      for i in range(config.NUM_CLASSES))
    return (
        "You are an expert histopathology image classifier. Each H&E-stained "
        "patch belongs to exactly one of 5 tissue categories: " + lines + ". "
        "Look at the image and answer with exactly one label from "
        + ", ".join(config.CLASS_NAMES) + " and nothing else.")


def load_img(path, size):
    from PIL import Image
    im = load_image(path)
    if size:
        im = im.resize((size, size), Image.BICUBIC)
    return im


def build_records(samples):
    return [{"image": s.path, "answer": s.class_name, "filename": s.filename}
            for s in samples]


def evaluate(model, processor, records, instruction, device, image_size):
    """Multiple-choice scoring -> softmax probs [N, C]."""
    from histo5.backbones.vlm_runtime import score_choices, softmax_np
    probs = np.zeros((len(records), config.NUM_CLASSES), dtype=np.float32)
    for i, r in enumerate(records):
        img = load_img(r["image"], image_size)
        s = score_choices(model, processor, img, instruction,
                          config.CLASS_NAMES, device)
        probs[i] = softmax_np(s)
    return probs


def train_fold(model, processor, train_records, args, device, instruction, seed):
    import torch
    from histo5.backbones.vlm_runtime import build_sft_inputs

    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    print(f"  trainable params: {n_train/1e6:.2f}M")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng(seed)

    model.train()
    opt.zero_grad()
    for epoch in range(args.epochs):
        order = rng.permutation(len(train_records))
        running = 0.0
        for k, idx in enumerate(order):
            r = train_records[idx]
            img = load_img(r["image"], args.image_size)
            inputs = build_sft_inputs(processor, [img], instruction, r["answer"], device)
            out = model(**inputs)
            (out.loss / args.grad_accum).backward()
            running += float(out.loss.item())
            if (k + 1) % args.grad_accum == 0 or (k + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()
        print(f"  epoch {epoch+1}/{args.epochs}  mean loss {running/len(order):.4f}")
    return model


def free(model):
    import gc
    import torch
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def maybe_demo(model, processor, records, instruction, device, image_size, n):
    if n <= 0:
        return
    from histo5.backbones.vlm_runtime import generate_label, GenConfig
    from histo5.backbones.vlm import parse_label
    print("  --- free-text generation demos (interpretability) ---")
    for r in records[:n]:
        img = load_img(r["image"], image_size)
        txt = generate_label(model, processor, img,
                             instruction + " First name the tissue, then give the label.",
                             device, GenConfig(max_new_tokens=64))
        print(f"    gt={r['answer']}  parsed={parse_label(txt)}  raw={txt!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", default="qwen3_vl_8b")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--target-modules", nargs="*", default=None,
                    help="LoRA targets (default: LLM attn+MLP proj); 'all-linear' to adapt all")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-four-bit", action="store_true",
                    help="load in bf16 instead of 4-bit (needs more VRAM)")
    ap.add_argument("--folds", default="0",
                    help="'0' (single), '0,2' (subset), or 'all' (5-fold OOF)")
    ap.add_argument("--train-all", action="store_true",
                    help="train on all 250 imgs (no val) for the final test model")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run (6 train / 6 val, 1 epoch) to validate the pipeline")
    ap.add_argument("--gen-demos", type=int, default=0)
    ap.add_argument("--write-oof", action="store_true")
    ap.add_argument("--test-dir", default=None)
    ap.add_argument("--submit", default=None)
    ap.add_argument("--save-name", default=None)
    args = ap.parse_args()

    set_seed(config.DEFAULT_SEED)
    config.ensure_dirs()
    spec = get_vlm_spec(args.vlm)
    sem = semantic_names()
    instruction = build_semantic_instruction(sem)
    print(f"VLM: {spec.display_name}  ({spec.params_b:.1f}B, {spec.license})")
    print(f"Semantic class map: " +
          ", ".join(f"{config.CLASS_NAMES[i]}={sem[i]}" for i in range(config.NUM_CLASSES)))
    print("Instruction:\n  " + instruction)

    samples, splits, _ = load_splits(
        default_split_path(config.DEFAULT_N_SPLITS, config.DEFAULT_SEED))
    y = np.array([s.label for s in samples])
    filenames = [s.filename for s in samples]
    records = build_records(samples)

    four_bit = not args.no_four_bit
    target_modules = args.target_modules
    if target_modules and len(target_modules) == 1 and target_modules[0] == "all-linear":
        target_modules = "all-linear"

    from histo5.backbones.vlm_runtime import load_vlm, attach_qlora, save_adapter

    test_samples = scan_test_dir(Path(args.test_dir)) if args.test_dir else None
    save_name = args.save_name or f"qlora_{args.vlm}"

    # ---- choose what to run ------------------------------------------------ #
    if args.smoke:
        fold_ids = [0]
    elif args.train_all:
        fold_ids = ["all"]
    elif args.folds == "all":
        fold_ids = list(range(len(splits)))
    else:
        fold_ids = [int(x) for x in args.folds.split(",") if x.strip() != ""]

    oof = np.full((len(y), config.NUM_CLASSES), 1.0 / config.NUM_CLASSES, dtype=np.float32)
    test_prob_accum = None
    fold_metrics = []

    for fid in fold_ids:
        if fid == "all":
            tr_idx = np.arange(len(samples))
            va_idx = np.array([], dtype=int)
        else:
            tr_idx, va_idx = splits[fid]
        if args.smoke:
            tr_idx = tr_idx[:6]
            va_idx = (va_idx[:6] if len(va_idx) else tr_idx[:6])
        tr_records = [records[i] for i in tr_idx]
        va_records = [records[i] for i in va_idx]
        print(f"\n=== fold {fid}: train={len(tr_records)} val={len(va_records)} ===")

        model, processor, _ = load_vlm(args.vlm, device=args.device, four_bit=four_bit)
        model = attach_qlora(model, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                             lora_dropout=args.lora_dropout, target_modules=target_modules)
        epochs = 1 if args.smoke else args.epochs
        args.epochs = epochs
        train_fold(model, processor, tr_records, args, args.device, instruction,
                   seed=config.DEFAULT_SEED + (0 if fid == "all" else fid))

        if len(va_records):
            probs = evaluate(model, processor, va_records, instruction,
                             args.device, args.image_size)
            oof[va_idx] = probs
            m = compute_metrics(y[va_idx], probs.argmax(1))
            fold_metrics.append(m)
            print(format_report(m, title=f"fold {fid} val"))
        maybe_demo(model, processor, va_records or tr_records, instruction,
                   args.device, args.image_size, args.gen_demos)

        if test_samples is not None:
            tprobs = evaluate(model, processor,
                              build_records(test_samples), instruction,
                              args.device, args.image_size)
            test_prob_accum = tprobs if test_prob_accum is None else test_prob_accum + tprobs

        save_adapter(model, save_name if fid in ("all", fold_ids[0]) else f"{save_name}_fold{fid}")
        free(model)

    if fold_metrics:
        agg = aggregate_cv(fold_metrics)
        print(f"\n[{args.vlm}] CV macro-F1={agg['macro_f1_mean']:.4f}"
              f"+-{agg['macro_f1_std']:.3f} bal-acc={agg['balanced_accuracy_mean']:.4f}")

    test_probs = test_fn = None
    if test_prob_accum is not None:
        test_probs = test_prob_accum / len(fold_ids)
        test_fn = [s.filename for s in test_samples]

    if args.write_oof and not args.smoke:
        save_oof(f"qlora_{args.vlm}", oof_probs=oof, labels=y, filenames=filenames,
                 test_probs=test_probs, test_filenames=test_fn,
                 meta={"method": "vlm_qlora", "vlm": args.vlm,
                       "epochs": args.epochs, "lora_r": args.lora_r,
                       "macro_f1": (aggregate_cv(fold_metrics)["macro_f1_mean"]
                                    if fold_metrics else None)})

    if args.submit and test_probs is not None:
        write_submission(test_fn, [config.CLASS_NAMES[i] for i in test_probs.argmax(1)],
                         args.submit)
        print(f"wrote submission -> {args.submit}")

    out = config.OUTPUTS_DIR / "mllm_03_qlora"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.vlm}.json").write_text(json.dumps(
        {"vlm": args.vlm, "folds": [str(f) for f in fold_ids],
         "metrics": (aggregate_cv(fold_metrics) if fold_metrics else {}),
         "semantics": sem}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
