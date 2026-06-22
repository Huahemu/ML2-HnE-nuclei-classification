"""Backbone registry/loaders (DINOv2 general + pathology foundation models).

The registry (metadata) is importable without torch; `load_backbone` and the
wrapper's forward pass lazy-import torch / timm / huggingface_hub on use.

Submodules:
    dinov2   DINOv2 (general + pathology) backbone registry + loader
    clip     CLIP-family (contrastive) model registry + image/text loaders
    vlm      Generative VLM registry + prompt/parse helpers
"""
from .dinov2 import (
    BackboneSpec,
    BACKBONE_REGISTRY,
    list_backbones,
    get_spec,
    load_backbone,
)
from .clip import (
    CLIPSpec,
    CLIP_REGISTRY,
    list_clip,
    get_clip_spec,
)
from .vlm import (
    VLMSpec,
    VLM_REGISTRY,
    list_vlm,
    get_vlm_spec,
)

__all__ = [
    "BackboneSpec",
    "BACKBONE_REGISTRY",
    "list_backbones",
    "get_spec",
    "load_backbone",
    "CLIPSpec",
    "CLIP_REGISTRY",
    "list_clip",
    "get_clip_spec",
    "VLMSpec",
    "VLM_REGISTRY",
    "list_vlm",
    "get_vlm_spec",
]
