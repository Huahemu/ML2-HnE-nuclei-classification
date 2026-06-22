"""CLIP-family (contrastive vision-language) registry + loaders.

This mirrors ``histo5.backbones.dinov2`` but for **two-tower contrastive**
models (CLIP / OpenCLIP and the pathology-specialized PLIP / CONCH / QuiltNet /
BiomedCLIP). The registry metadata is torch-free; loading lazy-imports the
backend library and returns a wrapper that:

* satisfies ``histo5.features.FeatureExtractor`` — ``.embed(images) -> [B, D]``
  returns the **L2-normalized projected image embedding** (joint space), so the
  same frozen-feature cache + linear-probe pipeline as the DINOv2 route works
  unchanged; and
* adds ``.encode_text(texts) -> [B, D]`` and ``.build_zeroshot_classifier(...)``
  for **zero-shot** classification and CoOp-style prompt learning.

Why image-text contrastive models are allowed by the assignment: they are
pretrained on **image-caption pairs** (weak/self-supervision), not on external
*labeled classification datasets*. We only ever use the 250 provided images as
labeled supervision. See ``docs/MLLM_plan.md`` §1 / §7.

Backends:
    "open_clip"  open_clip.create_model_and_transforms + get_tokenizer
    "hf_clip"    transformers.CLIPModel + AutoProcessor (get_image/text_features)
    "conch"      conch.open_clip_custom.create_model_from_pretrained (gated)
    "musk"       MUSK unified masked model (timm + musk package, gated)

Feature note: ``embed`` returns the *projected* joint embedding (dim = embed_dim)
so zero-shot and linear-probe share one space. For a few extra linear-probe
points you can instead use pre-projection encoder features; see plan §3.2.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .. import config


@dataclass(frozen=True)
class CLIPSpec:
    """Provenance + loading metadata for one CLIP-family model (torch-free)."""

    id: str
    display_name: str
    backend: str                # "open_clip" | "hf_clip" | "conch" | "musk"
    arch: str                   # e.g. "ViT-B/16"
    embed_dim: int              # joint (projected) embedding dim D
    kind: str                   # "clip_general" | "pathology_clip" | "biomed_clip"
    source: str                 # repo / HF id
    license: str
    requires_auth: bool
    load_kwargs: Dict = field(default_factory=dict)
    image_mean: tuple = config.CLIP_MEAN
    image_std: tuple = config.CLIP_STD
    context_length: int = 77
    notes: str = ""

    def feature_dim(self, feature: str = "embed") -> int:
        # CLIP exposes a single joint embedding; "embed" is the only feature.
        return self.embed_dim


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
CLIP_REGISTRY: Dict[str, CLIPSpec] = {
    # ---- General CLIP / OpenCLIP -------------------------------------------
    "clip_vitb16": CLIPSpec(
        "clip_vitb16", "CLIP ViT-B/16 (OpenAI)", "open_clip", "ViT-B/16",
        512, "clip_general", "openai/clip-vit-base-patch16", "MIT", False,
        {"model_name": "ViT-B-16", "pretrained": "openai"},
        notes="OpenAI WIT-400M image-text; smallest sane CLIP baseline"),
    "clip_vitl14": CLIPSpec(
        "clip_vitl14", "CLIP ViT-L/14 (OpenAI)", "open_clip", "ViT-L/14",
        768, "clip_general", "openai/clip-vit-large-patch14", "MIT", False,
        {"model_name": "ViT-L-14", "pretrained": "openai"},
        notes="main-line general starting point (per backbone preference)"),
    "openclip_vitl14_laion2b": CLIPSpec(
        "openclip_vitl14_laion2b", "OpenCLIP ViT-L/14 (LAION-2B)", "open_clip",
        "ViT-L/14", 768, "clip_general", "laion/CLIP-ViT-L-14-laion2B-s32B-b82K",
        "MIT", False,
        {"model_name": "ViT-L-14", "pretrained": "laion2b_s32b_b82k"},
        notes="stronger general CLIP; LAION-2B image-text"),

    # ---- Pathology / biomedical CLIP (image-text contrastive; allowed) -----
    "plip": CLIPSpec(
        "plip", "PLIP (pathology CLIP)", "hf_clip", "ViT-B/32",
        512, "pathology_clip", "vinid/plip", "see HF card", False,
        {"hf_id": "vinid/plip"},
        notes="CLIP fine-tuned on OpenPath (208K H&E Twitter image-text pairs)"),
    "quiltnet_b32": CLIPSpec(
        "quiltnet_b32", "QuiltNet-B/32 (pathology CLIP)", "open_clip", "ViT-B/32",
        512, "pathology_clip", "wisdomik/QuiltNet-B-32", "see HF card", False,
        {"model_name": "hf-hub:wisdomik/QuiltNet-B-32"},
        notes="CLIP on Quilt-1M (1M histo image-text from educational videos)"),
    "biomedclip": CLIPSpec(
        "biomedclip", "BiomedCLIP (Microsoft)", "open_clip", "ViT-B/16",
        512, "biomed_clip",
        "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        "see HF card (research)", False,
        {"model_name":
         "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"},
        context_length=256,
        notes="ViT-B/16 + PubMedBERT on PMC-15M (broad biomedical, not pure H&E)"),
    "conch": CLIPSpec(
        "conch", "CONCH (MahmoodLab)", "conch", "ViT-B/16",
        512, "pathology_clip", "hf_hub:MahmoodLab/CONCH",
        "CC-BY-NC-ND-4.0", True,
        {"hf_id": "hf_hub:MahmoodLab/CONCH"},
        notes="SOTA histo VL model (1.17M image-caption); gated + non-commercial; "
              "needs `pip install conch`"),
    # ---- MUSK (Stanford/Harvard, Nature 2025) --------------------------------
    # Hybrid contrastive + masked-modeling; supports zero-shot AND feature extraction.
    # Input resolution 384 (not 224); pip install git+https://github.com/lilab-stanford/MUSK.git
    "musk": CLIPSpec(
        "musk", "MUSK (Stanford/Harvard, Nature 2025)", "musk", "ViT-L/16",
        1024, "pathology_clip", "hf_hub:xiangjx/musk",
        "CC-BY-NC-ND-4.0", True,
        {"timm_model": "musk_large_patch16_384", "hf_id": "hf_hub:xiangjx/musk"},
        image_mean=(0.485, 0.456, 0.406),   # ImageNet stats (MUSK uses standard IN norms)
        image_std=(0.229, 0.224, 0.225),
        context_length=100,
        notes="Unified masked modeling on 50M path images + 1B text tokens; "
              "zero-shot (with_head=True) + linear-probe (with_head=False); "
              "input 384x384; needs `pip install git+https://github.com/lilab-stanford/MUSK.git`"),
}


def list_clip(kind: Optional[str] = None) -> List[str]:
    """List registered CLIP-family ids, optionally filtered by ``kind``."""
    return [k for k, v in CLIP_REGISTRY.items() if kind is None or v.kind == kind]


def get_clip_spec(clip_id: str) -> CLIPSpec:
    if clip_id not in CLIP_REGISTRY:
        raise KeyError(f"unknown CLIP model {clip_id!r}. Known: {list(CLIP_REGISTRY)}")
    return CLIP_REGISTRY[clip_id]


# --------------------------------------------------------------------------- #
# Loading (lazy torch)
# --------------------------------------------------------------------------- #
def load_clip(clip_id: str, device: str = "cuda", conch_trunk: bool = False):
    """Load a CLIP-family model and wrap it for image+text embedding.

    ``conch_trunk=True`` makes CONCH's ``.embed`` return the **pre-projection
    trunk** features (``proj_contrast=False``, the MahmoodLab linear-probe
    protocol) instead of the lossy 512-d contrastive-projection head — use this
    for probing / Mahalanobis. Keep the default (False) for zero-shot, which
    needs the image embed in the shared text space.

    Returns an ``nn.Module`` wrapper exposing:
        ``.embed(images) -> [B, D]``         L2-normalized image embeddings
        ``.encode_text(list[str]) -> [B, D]``L2-normalized text embeddings
        ``.build_zeroshot_classifier(prompts_per_class) -> [C, D]``
        ``.logit_scale`` (scalar tensor), ``.dim``, ``.spec``,
        ``.image_mean``/``.image_std`` (for building the eval transform).
    Lazy-imports torch and the backend library.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    spec = get_clip_spec(clip_id)

    tokenizer = None
    if spec.backend == "open_clip":
        import open_clip
        model, _, _ = open_clip.create_model_and_transforms(
            spec.load_kwargs["model_name"],
            pretrained=spec.load_kwargs.get("pretrained"))
        tokenizer = open_clip.get_tokenizer(spec.load_kwargs["model_name"])
    elif spec.backend == "hf_clip":
        from transformers import AutoProcessor, CLIPModel
        model = CLIPModel.from_pretrained(spec.load_kwargs["hf_id"])
        tokenizer = AutoProcessor.from_pretrained(spec.load_kwargs["hf_id"])
    elif spec.backend == "conch":
        # pip install conch ; requires accepting HF terms + login
        from conch.open_clip_custom import create_model_from_pretrained
        from conch.open_clip_custom import get_tokenizer as conch_tok
        model, _ = create_model_from_pretrained("conch_ViT-B-16",
                                                 spec.load_kwargs["hf_id"])
        tokenizer = conch_tok()
    elif spec.backend == "musk":
        # pip install git+https://github.com/lilab-stanford/MUSK.git
        from musk import utils as musk_utils, modeling as musk_modeling  # noqa: F401
        from timm.models import create_model as timm_create
        from transformers import XLMRobertaTokenizer
        model = timm_create(spec.load_kwargs["timm_model"])
        musk_utils.load_model_and_may_interpolate(
            spec.load_kwargs["hf_id"], model, "model|module", "")
        # MUSK ships its own sentencepiece tokenizer; locate it via the package
        import musk as _musk_pkg
        _tokenizer_path = Path(_musk_pkg.__file__).parent / "models" / "tokenizer.spm"
        tokenizer = XLMRobertaTokenizer(str(_tokenizer_path))
    else:  # pragma: no cover
        raise ValueError(f"unknown CLIP backend {spec.backend!r}")

    backend = spec.backend
    ctx_len = spec.context_length

    class _CLIPWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.tokenizer = tokenizer
            self.spec = spec
            self.dim = spec.embed_dim
            self.image_mean = spec.image_mean
            self.image_std = spec.image_std
            ls = getattr(model, "logit_scale", None)
            self.logit_scale = (ls.exp().detach() if ls is not None
                                else torch.tensor(100.0))

        # ---- image tower (FeatureExtractor.embed) -------------------------
        def embed(self, images):
            if backend == "hf_clip":
                feats = self.model.get_image_features(pixel_values=images)
            elif backend == "conch":
                feats = self.model.encode_image(images, proj_contrast=not conch_trunk,
                                                normalize=False)
            elif backend == "musk":
                # MUSK: feature extraction mode (with_head=False for linear probe,
                # with_head=True for zero-shot). Default to feature extraction.
                with torch.inference_mode():
                    feats = self.model(
                        image=images,
                        with_head=False,
                        out_norm=False,
                        ms_aug=True,
                        return_global=True,
                    )[0]
            else:  # open_clip
                feats = self.model.encode_image(images)
            return F.normalize(feats, dim=-1)

        # ---- text tower ---------------------------------------------------
        def _tokenize(self, texts: Sequence[str], dev):
            if backend == "hf_clip":
                t = self.tokenizer(text=list(texts), return_tensors="pt",
                                   padding=True, truncation=True)
                return {k: v.to(dev) for k, v in t.items()}
            if backend == "conch":
                # CONCH uses HF tokenizer but encode_text expects input_ids tensor
                t = self.tokenizer(text=list(texts), return_tensors="pt",
                                   padding=True, truncation=True)
                return {k: v.to(dev) for k, v in t.items()}
            if backend == "musk":
                # MUSK uses XLMRoberta; custom tokenization with padding mask
                from musk import utils as musk_utils
                all_ids, all_masks = [], []
                for txt in texts:
                    ids, mask = musk_utils.xlm_tokenizer(
                        txt, self.tokenizer, max_len=ctx_len)
                    all_ids.append(ids)
                    all_masks.append(mask)
                return {
                    "text_description": torch.nn.utils.rnn.pad_sequence(
                        all_ids, batch_first=True).to(dev),
                    "padding_mask": torch.nn.utils.rnn.pad_sequence(
                        all_masks, batch_first=True).to(dev),
                }
            toks = self.tokenizer(list(texts), context_length=ctx_len) \
                if backend == "open_clip" else self.tokenizer(list(texts))
            return toks.to(dev)

        def encode_text(self, texts: Sequence[str]):
            dev = next(self.model.parameters()).device
            toks = self._tokenize(texts, dev)
            if backend == "hf_clip":
                feats = self.model.get_text_features(**toks)
            elif backend == "conch":
                # CONCH's encode_text expects input_ids tensor
                feats = self.model.encode_text(toks["input_ids"], normalize=False)
            elif backend == "musk":
                with torch.inference_mode():
                    feats = self.model(
                        text_description=toks["text_description"],
                        padding_mask=toks["padding_mask"],
                        with_head=True,
                        out_norm=True,
                        ms_aug=False,
                        return_global=True,
                    )[1]
            else:
                feats = self.model.encode_text(toks)
            return F.normalize(feats, dim=-1)

        @torch.no_grad()
        def build_zeroshot_classifier(self, prompts_per_class: List[List[str]]):
            """Prompt-ensembled zero-shot weights -> ``[num_classes, D]``.

            ``prompts_per_class[c]`` is a list of text prompts describing class
            ``c``; their embeddings are averaged then L2-normalized.
            """
            weights = []
            for prompts in prompts_per_class:
                te = self.encode_text(prompts)          # [P, D] (normalized)
                mean = F.normalize(te.mean(dim=0, keepdim=True), dim=-1)
                weights.append(mean)
            return torch.cat(weights, dim=0)            # [C, D]

        def forward(self, x):
            return self.embed(x)

    return _CLIPWrapper().to(device).eval()
