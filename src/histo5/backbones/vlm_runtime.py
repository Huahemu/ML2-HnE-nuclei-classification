"""Torch-dependent runtime for generative VLMs (load / generate / QLoRA SFT).

``histo5.backbones.vlm`` stays torch-free (registry + prompt builder + label
parser, all unit-tested). *This* module holds the heavy GPU bits used by the
experiment scripts:

* :func:`load_vlm`          — load a chat VLM (optionally 4-bit NF4) + processor,
  robust across Qwen2.5-VL / Qwen3-VL / InternVL3 / LLaVA-OneVision.
* :func:`attach_qlora`      — wrap with LoRA for parameter-efficient fine-tuning.
* :func:`build_messages`    — assemble a (multi-image) chat turn.
* :func:`build_sft_inputs`  — tokenize one training example with the answer
  supervised and the prompt masked (``labels = -100`` on the prompt span).
* :func:`generate_label`    — greedy-decode the model's class answer for an image
  (or a few in-context exemplars + a query, for the RAG/ICL route).

Design notes
------------
We deliberately process **one example at a time** (the scripts use batch size 1
with gradient accumulation). Different VLMs pack image tokens differently
(``pixel_values`` + ``image_grid_thw`` for Qwen-VL, pre-tiled patches for
InternVL, ...), and cross-sample padding of those tensors is the usual source of
shape bugs. Letting the model's own ``AutoProcessor`` handle each sample
independently keeps this code correct across families; with only 200 training
images per fold, 1-sample steps are plenty fast on a single RTX 5090.

Everything here lazy-imports torch / transformers / peft so importing the module
never fails in the torch-free test environment.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

from .. import config
from .vlm import VLMSpec, get_vlm_spec

# Default LoRA targets: the LLM's attention + MLP projections. These names cover
# Qwen2/Qwen3/InternLM/LLaMA/Vicuna decoder blocks and keep LoRA on the language
# model (not the frozen vision tower), exactly as the plan prescribes. Pass
# target_modules="all-linear" to also adapt the connector / vision linears.
DEFAULT_LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def _resolve_dtype():
    import torch
    return torch.bfloat16 if torch.cuda.is_available() and \
        torch.cuda.is_bf16_supported() else torch.float16


def load_vlm(
    vlm: Union[str, VLMSpec],
    *,
    device: str = "cuda",
    four_bit: bool = False,
    attn_impl: Optional[str] = None,
):
    """Load a generative VLM + its processor.

    Parameters
    ----------
    vlm:        registry id (e.g. ``"qwen3_vl_8b"``) or a :class:`VLMSpec`.
    four_bit:   load with 4-bit NF4 quantization (QLoRA). Needs bitsandbytes.
    attn_impl:  optionally ``"flash_attention_2"`` / ``"sdpa"`` / ``"eager"``.

    Returns ``(model, processor, spec)``.
    """
    import torch
    import transformers
    from transformers import AutoProcessor

    config.setup_hf_cache()
    spec = vlm if isinstance(vlm, VLMSpec) else get_vlm_spec(vlm)
    dtype = _resolve_dtype()

    processor = AutoProcessor.from_pretrained(spec.source, trust_remote_code=True)
    _ensure_pad_token(processor)

    quant_cfg = None
    if four_bit:
        from transformers import BitsAndBytesConfig
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    common = dict(trust_remote_code=True, low_cpu_mem_usage=True)
    if attn_impl:
        common["attn_implementation"] = attn_impl
    if quant_cfg is not None:
        common["quantization_config"] = quant_cfg
        common["device_map"] = {"": 0}
        common["torch_dtype"] = dtype
    else:
        common["torch_dtype"] = dtype

    # Try the modern generic VLM class first, then older / family-specific ones.
    last_err: Optional[Exception] = None
    model = None
    for cls_name in ("AutoModelForImageTextToText",
                     "AutoModelForVision2Seq",
                     "AutoModelForCausalLM"):
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(spec.source, **common)
            break
        except Exception as e:  # noqa: BLE001 - try the next loader class
            last_err = e
            model = None
    if model is None:
        raise RuntimeError(
            f"Could not load VLM {spec.source!r} with any Auto* class. "
            f"Last error: {type(last_err).__name__}: {last_err}")

    if quant_cfg is None:
        model = model.to(device)
    model.eval()
    return model, processor, spec


def _ensure_pad_token(processor) -> None:
    tok = getattr(processor, "tokenizer", processor)
    if getattr(tok, "pad_token", None) is None and \
            getattr(tok, "eos_token", None) is not None:
        tok.pad_token = tok.eos_token


def attach_qlora(
    model,
    *,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[Sequence[str]] = None,
    gradient_checkpointing: bool = True,
):
    """Prepare a (4-bit) model for QLoRA training and attach LoRA adapters."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=gradient_checkpointing)

    targets = list(target_modules) if target_modules is not None else DEFAULT_LORA_TARGETS
    lcfg = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        bias="none", task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(model, lcfg)
    if hasattr(model, "config"):
        model.config.use_cache = False
    return model


# --------------------------------------------------------------------------- #
# Chat assembly + tokenization
# --------------------------------------------------------------------------- #
def build_messages(prompt: str, *, n_images: int = 1,
                   answer: Optional[str] = None,
                   system: Optional[str] = None) -> List[dict]:
    """One user turn with ``n_images`` images then the text; optional answer.

    The image placeholders come first so retrieved in-context exemplars line up
    with the text that references them.
    """
    content = [{"type": "image"} for _ in range(n_images)]
    content.append({"type": "text", "text": prompt})
    msgs: List[dict] = []
    if system:
        msgs.append({"role": "system", "content": [{"type": "text", "text": system}]})
    msgs.append({"role": "user", "content": content})
    if answer is not None:
        msgs.append({"role": "assistant",
                     "content": [{"type": "text", "text": answer}]})
    return msgs


def _render(processor, messages, add_generation_prompt: bool) -> str:
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def build_sft_inputs(processor, images, prompt: str, answer: str, device: str,
                     system: Optional[str] = None):
    """Tokenize one training example; supervise only the assistant answer.

    Returns a dict ready for ``model(**inputs)`` with a ``labels`` tensor whose
    prompt span is ``-100`` (ignored by the loss). Image tokens expand
    identically in the prompt-only and full renders, so the prompt length
    measured with the images present is a valid prefix length to mask.
    """
    import torch

    images = list(images)
    msgs_full = build_messages(prompt, n_images=len(images), answer=answer,
                               system=system)
    msgs_prompt = build_messages(prompt, n_images=len(images), answer=None,
                                 system=system)
    full_text = _render(processor, msgs_full, add_generation_prompt=False)
    prompt_text = _render(processor, msgs_prompt, add_generation_prompt=True)

    full = processor(text=[full_text], images=images, return_tensors="pt")
    prompt_only = processor(text=[prompt_text], images=images, return_tensors="pt")
    prompt_len = prompt_only["input_ids"].shape[1]

    labels = full["input_ids"].clone()
    labels[:, :prompt_len] = -100
    tok = getattr(processor, "tokenizer", processor)
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is not None:
        labels[full["input_ids"] == pad_id] = -100
    full["labels"] = labels
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in full.items()}


@dataclass
class GenConfig:
    max_new_tokens: int = 24
    do_sample: bool = False
    temperature: float = 0.0


def generate_label(model, processor, images, prompt: str, device: str,
                   gen: Optional[GenConfig] = None,
                   system: Optional[str] = None) -> str:
    """Greedy-generate the model's textual answer for ``images`` + ``prompt``.

    ``images`` is a single PIL image or a list (for in-context exemplars). Only
    the newly generated tokens are decoded (the prompt is stripped).
    """
    import torch

    gen = gen or GenConfig()
    if not isinstance(images, (list, tuple)):
        images = [images]
    images = list(images)
    msgs = build_messages(prompt, n_images=len(images), answer=None, system=system)
    text = _render(processor, msgs, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, return_tensors="pt")
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    in_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=gen.max_new_tokens,
            do_sample=gen.do_sample,
            temperature=(gen.temperature if gen.do_sample else None),
            pad_token_id=getattr(getattr(processor, "tokenizer", processor),
                                 "pad_token_id", None),
        )
    new_tokens = out[:, in_len:]
    tok = getattr(processor, "tokenizer", processor)
    return tok.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def score_choices(model, processor, images, prompt: str,
                  choices: Sequence[str], device: str,
                  system: Optional[str] = None):
    """Rank fixed answer ``choices`` by the model's total log-probability.

    For each candidate label we build ``prompt -> assistant: <choice>`` and read
    off the summed log-prob of the answer tokens (everything else is masked).
    Returns a numpy ``[len(choices)]`` array of log-probs (higher = more likely).

    This *discriminative readout* is far more robust for classification than free
    generation: it never fails to parse and yields a probability per class (just
    softmax the returned scores), which the ensemble can fuse. Works on the base
    model (VLM zero-shot) or the QLoRA-tuned model alike.
    """
    import numpy as np
    import torch

    if not isinstance(images, (list, tuple)):
        images = [images]
    was_training = model.training
    model.eval()
    scores = []
    with torch.no_grad():
        for ans in choices:
            inputs = build_sft_inputs(processor, images, prompt, ans, device,
                                      system=system)
            labels = inputs["labels"]
            out = model(**inputs)
            n_ans = int((labels != -100).sum().item())
            # HF returns mean NLL over supervised tokens; total log-prob = -loss*n.
            scores.append(-float(out.loss.item()) * max(n_ans, 1))
    if was_training:
        model.train()
    return np.asarray(scores, dtype=np.float32)


def softmax_np(z, axis=-1):
    import numpy as np
    z = np.asarray(z, dtype=np.float32)
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def save_adapter(model, run_name: str, base_dir: Optional[Path] = None) -> Path:
    """Save LoRA adapter weights under ``models/finetuned/<run_name>``."""
    base = Path(base_dir) if base_dir is not None else config.FINETUNED_DIR
    out = base / run_name
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    return out


def _find_vision_tower(model):
    """Locate the VLM's vision encoder module across common layouts."""
    for attr in ("visual", "vision_tower", "vision_model"):
        m = getattr(model, attr, None)
        if m is not None:
            return m
        inner = getattr(model, "model", None)
        if inner is not None:
            m = getattr(inner, attr, None)
            if m is not None:
                return m
    raise AttributeError(
        "could not find the vision tower (tried .visual/.vision_tower/"
        ".vision_model on model and model.model). Print model to inspect.")


def find_block_list(module):
    """Return the largest ``nn.ModuleList`` or ``nn.Sequential`` inside ``module``
    (its transformer blocks), model-agnostically — works for open_clip ViTs,
    VLM towers, and timm DINOv2 ViTs (which use Sequential, not ModuleList)."""
    import torch.nn as nn
    best, best_len = None, -1
    for _, sub in module.named_modules():
        if isinstance(sub, (nn.ModuleList, nn.Sequential)) and len(sub) > best_len:
            # Skip trivial Sequentials (e.g. single-layer norm/head)
            best, best_len = sub, len(sub)
    return best


def set_finetune_last_blocks(tower, k: int):
    """Freeze ``tower`` then unfreeze its last ``k`` transformer blocks.

    Returns ``(n_trainable_params, n_blocks_total)``. ``k<=0`` keeps the tower
    fully frozen (head-only / linear-probe style training).
    """
    for p in tower.parameters():
        p.requires_grad_(False)
    blocks = find_block_list(tower)
    n = 0
    total = len(blocks) if blocks is not None else 0
    if blocks is not None and k > 0:
        for blk in list(blocks)[-k:]:
            for p in blk.parameters():
                p.requires_grad_(True)
                n += p.numel()
    return n, total


def vlm_pooled_features(tower, processor, pil_images, device,
                        image_size: int = 224, requires_grad: bool = False):
    """Forward PIL images through a VLM vision ``tower`` -> pooled ``[B, D]``.

    Mirrors :func:`extract_vlm_vision_features` but (a) returns a torch tensor
    (so a head can backprop into the tower when ``requires_grad=True``) and
    (b) processes the given mini-batch. Mean-pools the patch tokens.
    """
    import torch
    from PIL import Image

    image_proc = getattr(processor, "image_processor", processor)
    dtype = next(tower.parameters()).dtype
    ctx = torch.enable_grad() if requires_grad else torch.no_grad()
    outs = []
    with ctx:
        for im in pil_images:
            if image_size:
                im = im.resize((image_size, image_size), Image.BICUBIC)
            batch = image_proc(images=[im], return_tensors="pt")
            pv = batch["pixel_values"].to(device, dtype=dtype)
            grid = batch.get("image_grid_thw", None)
            out = tower(pv, grid_thw=grid.to(device)) if grid is not None else tower(pv)
            out = out[0] if isinstance(out, (tuple, list)) else out
            if hasattr(out, "last_hidden_state"):
                out = out.last_hidden_state
            outs.append(out.reshape(-1, out.shape[-1]).mean(0))
    return torch.stack(outs, dim=0)


def extract_vlm_vision_features(model, processor, images, device,
                                image_size: int = 224, pool: str = "mean"):
    """Extract pooled vision-encoder embeddings for ``images`` (list of PIL).

    This is the **G1** method: read the VLM's *visual* features and probe them,
    bypassing the language head entirely. It typically recovers most of the
    encoder's discriminative power even when free-form generation fails — so it
    is the cleanest, most reliable way to measure what Qwen3-VL "sees".

    Returns a numpy ``[N, D]`` matrix. Works with the Qwen2.5-VL / Qwen3-VL
    visual tower (``pixel_values`` + ``image_grid_thw``) and degrades to a plain
    ``visual(pixel_values)`` call for SigLIP/CLIP-style towers. Run with a couple
    of images first (the script's --smoke) to confirm the call shape on your
    transformers version before the full extraction.
    """
    import numpy as np
    import torch
    from PIL import Image

    visual = _find_vision_tower(model)
    image_proc = getattr(processor, "image_processor", processor)
    dtype = next(model.parameters()).dtype
    feats = []
    model.eval()
    with torch.no_grad():
        for im in images:
            if image_size:
                im = im.resize((image_size, image_size), Image.BICUBIC)
            batch = image_proc(images=[im], return_tensors="pt")
            pv = batch["pixel_values"].to(device, dtype=dtype)
            grid = batch.get("image_grid_thw", None)
            if grid is not None:
                out = visual(pv, grid_thw=grid.to(device))
            else:
                out = visual(pv)
            out = out[0] if isinstance(out, (tuple, list)) else out
            if hasattr(out, "last_hidden_state"):
                out = out.last_hidden_state
            t = out.reshape(-1, out.shape[-1]).float()         # [tokens, D]
            v = t.mean(0) if pool == "mean" else t.amax(0)
            feats.append(v.cpu().numpy())
    return np.stack(feats, axis=0)
