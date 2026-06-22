"""Generative VLM (LLaVA / Qwen-VL / InternVL ...) registry + prompt/parse helpers.

The generative route fine-tunes a vision-language *chat* model (QLoRA) to emit
the class name for an image, or uses it zero/few-shot. Actually loading and
QLoRA-training a 7B+ model is heavy and lives in an experiment script
(``experiments/mllm_03_vlm_qlora.py``) — this module stays **torch-free** and ships:

* a provenance/parameter/license **registry** (for the report's large-model table);
* a **prompt builder** that frames the 5-way choice as an instruction; and
* a **robust label parser** that maps free-form model output back to ``Class_X``.

The parser and prompt builder are unit-tested (no GPU needed). See
``docs/MLLM_plan.md`` §4-§6.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .. import config


@dataclass(frozen=True)
class VLMSpec:
    """Provenance + size + license metadata for one generative VLM (torch-free)."""

    id: str
    display_name: str
    family: str                 # "Qwen2.5-VL" | "InternVL2.5" | "LLaVA" | ...
    params_b: float             # total parameters, billions
    vision_encoder: str
    llm: str
    source: str                 # HF id
    license: str
    requires_auth: bool
    kind: str                   # "vlm_general" | "vlm_pathology"
    notes: str = ""


VLM_REGISTRY: Dict[str, VLMSpec] = {
    # ---- General instruction-tuned VLMs ------------------------------------
    # --- Qwen2.5-VL (legacy, still strong) ---
    "qwen25_vl_7b": VLMSpec(
        "qwen25_vl_7b", "Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL", 8.3,
        "ViT (SwiGLU/RMSNorm, ~675M)", "Qwen2.5-7B",
        "Qwen/Qwen2.5-VL-7B-Instruct", "Apache-2.0", False, "vlm_general",
        "best 7B sweet spot for QLoRA on 2x4090; Apache-2.0 (commercial OK)"),
    "qwen25_vl_72b": VLMSpec(
        "qwen25_vl_72b", "Qwen2.5-VL-72B-Instruct", "Qwen2.5-VL", 73.0,
        "ViT (~675M)", "Qwen2.5-72B",
        "Qwen/Qwen2.5-VL-72B-Instruct", "Qwen license (non-commercial-ish)", False,
        "vlm_general", "needs 4-bit + offload even on 2x4090; heaviest option"),
    # --- Qwen3-VL (2025-09, recommended upgrade over Qwen2.5-VL) ---
    "qwen3_vl_4b": VLMSpec(
        "qwen3_vl_4b", "Qwen3-VL-4B-Instruct", "Qwen3-VL", 4.3,
        "ViT (DeepStack multi-level fusion)", "Qwen3-4B",
        "Qwen/Qwen3-VL-4B-Instruct", "Apache-2.0", False, "vlm_general",
        "Qwen3-VL dense 4B; fits single 4090 for QLoRA; thinking mode available"),
    "qwen3_vl_8b": VLMSpec(
        "qwen3_vl_8b", "Qwen3-VL-8B-Instruct", "Qwen3-VL", 8.3,
        "ViT (DeepStack multi-level fusion)", "Qwen3-8B",
        "Qwen/Qwen3-VL-8B-Instruct", "Apache-2.0", False, "vlm_general",
        "Qwen3-VL dense 8B; recommended upgrade over qwen25_vl_7b; "
        "Apache-2.0; thinking mode; 2x4090 QLoRA sweet spot"),
    "qwen3_vl_30b_a3b": VLMSpec(
        "qwen3_vl_30b_a3b", "Qwen3-VL-30B-A3B-Instruct", "Qwen3-VL", 30.0,
        "ViT (DeepStack)", "Qwen3-30B-A3B (MoE, 3B active)",
        "Qwen/Qwen3-VL-30B-A3B-Instruct", "Apache-2.0", False, "vlm_general",
        "MoE: 30B total but only ~3B active per token; may fit 2x4090 with 4-bit"),
    # --- InternVL2.5 (legacy) ---
    "internvl25_8b": VLMSpec(
        "internvl25_8b", "InternVL2.5-8B", "InternVL2.5", 8.1,
        "InternViT-300M", "InternLM2.5-7B / Qwen2.5-7B",
        "OpenGVLab/InternVL2_5-8B", "MIT (code) + base-LLM license", False,
        "vlm_general", "2-layer MLP projector; strong open VLM"),
    "internvl25_78b": VLMSpec(
        "internvl25_78b", "InternVL2.5-78B", "InternVL2.5", 78.0,
        "InternViT-6B", "Qwen2.5-72B",
        "OpenGVLab/InternVL2_5-78B", "MIT (code) + base-LLM license", False,
        "vlm_general", "top open accuracy; very heavy"),
    # --- InternVL3 (2025-04, recommended upgrade over InternVL2.5) ---
    "internvl3_8b": VLMSpec(
        "internvl3_8b", "InternVL3-8B", "InternVL3", 8.1,
        "InternViT-300M", "InternLM3 / Qwen2.5-7B",
        "OpenGVLab/InternVL3-8B", "MIT (code) + base-LLM license", False,
        "vlm_general",
        "Unified multimodal+text pretraining; stronger than InternVL2.5-8B; "
        "same 2-layer MLP projector; recommended 8B VLM alternative to Qwen3-VL-8B"),
    # --- LLaVA-OneVision ---
    "llava_ov_7b": VLMSpec(
        "llava_ov_7b", "LLaVA-OneVision-7B", "LLaVA-OneVision", 8.0,
        "SigLIP-so400m", "Qwen2-7B",
        "lmms-lab/llava-onevision-qwen2-7b-ov", "Apache-2.0 (Qwen2) + data ToU",
        False, "vlm_general", "LLaVA-NeXT line; 0.5B/7B/72B sizes"),

    # ---- Pathology / biomedical generative VLMs ----------------------------
    "quilt_llava_7b": VLMSpec(
        "quilt_llava_7b", "Quilt-LLaVA-v1.5-7B", "LLaVA-1.5", 7.0,
        "CLIP ViT-L/14", "Vicuna-7B",
        "wisdomik/Quilt-Llava-v1.5-7b", "see HF card (research)", False,
        "vlm_pathology", "instruction-tuned on QUILT-INSTRUCT (107K histo QA)"),
    "llava_med": VLMSpec(
        "llava_med", "LLaVA-Med", "LLaVA", 7.0,
        "CLIP/BiomedCLIP ViT", "LLaMA/Vicuna-7B",
        "microsoft/llava-med-v1.5-mistral-7b", "see repo (research)", False,
        "vlm_pathology", "biomedical instruction tuning from PMC-15M via GPT-4"),
}


def list_vlm(kind: Optional[str] = None) -> List[str]:
    return [k for k, v in VLM_REGISTRY.items() if kind is None or v.kind == kind]


def get_vlm_spec(vlm_id: str) -> VLMSpec:
    if vlm_id not in VLM_REGISTRY:
        raise KeyError(f"unknown VLM {vlm_id!r}. Known: {list(VLM_REGISTRY)}")
    return VLM_REGISTRY[vlm_id]


# --------------------------------------------------------------------------- #
# Prompt building + label parsing (torch-free, tested)
# --------------------------------------------------------------------------- #
_DEFAULT_INSTRUCTION = (
    "You are a histopathology image classifier. Look at the H&E patch and decide "
    "which of these {k} categories it belongs to: {names}. "
    "Answer with exactly one category name and nothing else."
)


def build_classification_prompt(
    class_names: Sequence[str] = config.CLASS_NAMES,
    instruction: str = _DEFAULT_INSTRUCTION,
) -> str:
    """Frame the 5-way decision as a single-answer instruction.

    With anonymized labels the model can only echo ``Class_X``; if you have
    identified semantic names (see ``histo5.text.identify_classes_by_concepts``)
    substitute them here for a far stronger zero/few-shot prompt.
    """
    names = ", ".join(class_names)
    return instruction.format(k=len(class_names), names=names)


def parse_label(
    text: str,
    class_names: Sequence[str] = config.CLASS_NAMES,
) -> Optional[str]:
    """Map free-form model output back to a canonical ``Class_X`` name.

    Handles ``"Class_3"``, ``"class 3"``, ``"Class-3"``, a bare index ``"3"``,
    and answers that merely contain the class name in a sentence. Returns the
    canonical name from ``class_names`` or ``None`` if nothing matches.
    """
    if not text:
        return None
    canon = {n.lower(): n for n in class_names}
    low = text.strip().lower()

    # 1) exact canonical name appears verbatim
    for n in class_names:
        if n.lower() in low:
            return n

    # 2) "class" followed by an index with any/no separator: class_3 / class 3 / class-3
    m = re.search(r"class[\s_\-]*([0-9]+)", low)
    if m:
        cand = f"class_{m.group(1)}"
        if cand in canon:
            return canon[cand]

    # 3) a bare integer index anywhere (last resort)
    m = re.search(r"\b([0-9]+)\b", low)
    if m:
        cand = f"class_{m.group(1)}"
        if cand in canon:
            return canon[cand]
    return None
