"""DINOv2 backbone registry + loaders (general and pathology-specialized).

The **registry metadata** (specs) imports without torch, so you can list models
and read their provenance/licence anywhere. **Loading** a backbone lazy-imports
torch / timm / transformers and downloads weights, returning a wrapper that
implements the ``histo5.features.FeatureExtractor`` protocol
(``.embed(images) -> [B, D]`` and ``.dim``).

Supported backends:
    "dinov2_hub"      torch.hub.load('facebookresearch/dinov2', entry)
    "timm"            timm.create_model(model_name, pretrained=True, num_classes=0)
    "hf_transformers" transformers.AutoModel.from_pretrained(hf_id)

Feature types (``feature`` arg):
    "cls"       CLS token                         -> dim = base_dim
    "mean"      mean of patch tokens              -> dim = base_dim
    "cls_mean"  concat(CLS, mean patch)           -> dim = 2 * base_dim

NOTE: pathology foundation models (UNI, Virchow, ...) are *self-supervised*
(no labels) so they are allowed by the assignment, but most are **gated** on
Hugging Face and carry **non-commercial academic** licences — request access
and accept the terms first. See plan §2.5 / §9.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass(frozen=True)
class BackboneSpec:
    """Provenance + loading metadata for one backbone (torch-free)."""

    id: str
    display_name: str
    backend: str               # "dinov2_hub" | "timm" | "hf_transformers"
    arch: str                  # e.g. "ViT-L/14"
    base_dim: int              # token embedding dim D
    kind: str                  # "dinov2_general" | "pathology"
    source: str                # repo / HF id
    license: str
    requires_auth: bool
    load_kwargs: Dict = field(default_factory=dict)
    notes: str = ""

    def feature_dim(self, feature: str = "cls") -> int:
        return self.base_dim * (2 if feature == "cls_mean" else 1)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def _dinov2_timm(model_name: str, dim: int) -> Dict:
    """TIMM-based DINOv2 config (avoids torch.hub -> GitHub dependency)."""
    return {"model_name": model_name}


BACKBONE_REGISTRY: Dict[str, BackboneSpec] = {
    # ---- General DINOv2 (Meta), Apache-2.0, no auth (via timm) ---------------
    "dinov2_vits14_reg": BackboneSpec(
        "dinov2_vits14_reg", "DINOv2 ViT-S/14 (reg)", "timm", "ViT-S/14",
        384, "dinov2_general", "timm/vit_small_patch14_reg4_dinov2", "Apache-2.0", False,
        _dinov2_timm("vit_small_patch14_reg4_dinov2.lvd142m", 384), "with registers"),
    "dinov2_vitb14_reg": BackboneSpec(
        "dinov2_vitb14_reg", "DINOv2 ViT-B/14 (reg)", "timm", "ViT-B/14",
        768, "dinov2_general", "timm/vit_base_patch14_reg4_dinov2", "Apache-2.0", False,
        _dinov2_timm("vit_base_patch14_reg4_dinov2.lvd142m", 768), "with registers"),
    "dinov2_vitl14_reg": BackboneSpec(
        "dinov2_vitl14_reg", "DINOv2 ViT-L/14 (reg)", "timm", "ViT-L/14",
        1024, "dinov2_general", "timm/vit_large_patch14_reg4_dinov2", "Apache-2.0", False,
        _dinov2_timm("vit_large_patch14_reg4_dinov2.lvd142m", 1024), "main-line starting point"),
    "dinov2_vitg14_reg": BackboneSpec(
        "dinov2_vitg14_reg", "DINOv2 ViT-g/14 (reg)", "timm", "ViT-g/14",
        1536, "dinov2_general", "timm/vit_giant_patch14_reg4_dinov2", "Apache-2.0", False,
        _dinov2_timm("vit_giant_patch14_reg4_dinov2.lvd142m", 1536), "SwiGLU; heaviest"),
    # non-reg variants (kept for completeness / ablation)
    "dinov2_vitl14": BackboneSpec(
        "dinov2_vitl14", "DINOv2 ViT-L/14", "timm", "ViT-L/14",
        1024, "dinov2_general", "timm/vit_large_patch14_dinov2", "Apache-2.0", False,
        _dinov2_timm("vit_large_patch14_dinov2.lvd142m", 1024), "no registers"),

    # ---- Pathology DINOv2 foundation models (self-supervised; gated) --------
    "uni": BackboneSpec(
        "uni", "UNI (MahmoodLab)", "timm", "ViT-L/16",
        1024, "pathology", "MahmoodLab/UNI", "CC-BY-NC-ND-4.0", True,
        {"model_name": "hf-hub:MahmoodLab/UNI", "init_values": 1e-5,
         "dynamic_img_size": True},
        "DINOv2 SSL on ~100k H&E slides; request HF access"),
    "uni2_h": BackboneSpec(
        "uni2_h", "UNI2-h (MahmoodLab)", "timm", "ViT-H/14",
        1536, "pathology", "MahmoodLab/UNI2-h", "CC-BY-NC-ND-4.0", True,
        {"model_name": "hf-hub:MahmoodLab/UNI2-h", "init_values": 1e-5,
         "dynamic_img_size": True},
        "larger UNI; request HF access"),
    "phikon": BackboneSpec(
        "phikon", "Phikon (Owkin)", "hf_transformers", "ViT-B/16",
        768, "pathology", "owkin/phikon", "see HF card", False,
        {"hf_id": "owkin/phikon"},
        "iBOT SSL on TCGA; CLS = last_hidden_state[:,0]"),
    "phikon_v2": BackboneSpec(
        "phikon_v2", "Phikon-v2 (Owkin)", "hf_transformers", "ViT-L/16",
        1024, "pathology", "owkin/phikon-v2", "see HF card", False,
        {"hf_id": "owkin/phikon-v2"},
        "DINOv2 SSL on PANCAN-XL"),
    "virchow2": BackboneSpec(
        "virchow2", "Virchow2 (Paige)", "timm", "ViT-H/14",
        1280, "pathology", "paige-ai/Virchow2", "see HF card (gated)", True,
        {"model_name": "hf-hub:paige-ai/Virchow2", "mlp_layer_swiglu": True},
        "DINOv2 SSL; official feature = concat(CLS, mean patch) -> 2560"),
}


def list_backbones(kind: str = None) -> List[str]:
    """List registered backbone ids, optionally filtered by ``kind``."""
    return [k for k, v in BACKBONE_REGISTRY.items() if kind is None or v.kind == kind]


def get_spec(backbone_id: str) -> BackboneSpec:
    if backbone_id not in BACKBONE_REGISTRY:
        raise KeyError(
            f"unknown backbone {backbone_id!r}. Known: {list(BACKBONE_REGISTRY)}")
    return BACKBONE_REGISTRY[backbone_id]


def _try_hf_login():
    """Try to authenticate with HuggingFace using cached token.

    Checks ``~/.cache/huggingface/token`` (default ``huggingface-cli login``
    location). If found, sets ``HF_TOKEN`` env var so timm / transformers
    can access gated models.

    Also calls ``huggingface_hub.login()`` to properly register the token
    with the library's internal auth mechanism.
    """
    # Already set?
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return
    # Check default cache locations
    for token_path in [
        Path.home() / ".cache" / "huggingface" / "token",
        Path.home() / ".huggingface" / "token",
    ]:
        if token_path.exists():
            token = token_path.read_text().strip()
            if token:
                os.environ["HF_TOKEN"] = token
                os.environ["HUGGING_FACE_HUB_TOKEN"] = token
                # Also register with huggingface_hub directly
                try:
                    from huggingface_hub import login
                    login(token=token, add_to_git_credential=False,
                          write_permission=False)
                except Exception:
                    pass  # login() may fail offline; env var is the fallback
                return


def _get_local_models_dir() -> Path | None:
    """Return the project ``models/`` dir if it exists and has HF caches."""
    proj_root = Path(__file__).resolve().parents[3]
    local_models = proj_root / "models"
    if not local_models.exists():
        return None
    has_hf_cache = any(
        d.is_dir() and d.name.startswith("models--")
        for d in local_models.iterdir()
    )
    return local_models if has_hf_cache else None


def _is_model_locally_cached(model_name: str, hf_home: str) -> bool:
    """Check whether a timm model_name is already in the local HF cache."""
    # timm hf-hub models are stored as models--org--repo
    # e.g. hf-hub:MahmoodLab/UNI -> models--MahmoodLab--UNI
    import re
    hub_dir = Path(hf_home) / "hub"
    if not hub_dir.exists():
        return False
    if model_name.startswith("hf-hub:"):
        repo_id = model_name[len("hf-hub:"):]
        cache_name = "models--" + repo_id.replace("/", "--")
    else:
        # timm default models use models--timm--<model_name>
        cache_name = "models--timm--" + model_name
    return (hub_dir / cache_name).exists() or (Path(hf_home) / cache_name).exists()


def _setup_local_hf_cache(required_model_name: str | None = None):
    """If project root has a ``models/`` dir with HF Hub caches, wire them in.

    HF Hub expects ``${HF_HOME}/hub/models--org--repo/``.
    When users upload caches to ``<project>/models/models--*`` directly
    (no ``hub/`` sub-dir), we create symlinks so ``hf_hub_download`` finds
    them offline.

    If ``required_model_name`` is given and NOT in the local cache, we skip
    setting ``HF_HUB_OFFLINE=1`` so the model can be downloaded from HF.
    """
    local_models = _get_local_models_dir()
    if local_models is None:
        return

    # HF Hub caches live under ${HF_HOME}/hub/
    hub_dir = local_models / "hub"
    if not hub_dir.exists():
        hub_dir.mkdir(exist_ok=True)
        for d in local_models.iterdir():
            if d.is_dir() and d.name.startswith("models--"):
                link = hub_dir / d.name
                if not link.exists():
                    try:
                        link.symlink_to(d, target_is_directory=True)
                    except (OSError, NotImplementedError):
                        # Windows may need admin for symlinks; fall back to copy
                        import shutil
                        shutil.copytree(d, link, dirs_exist_ok=True)

    os.environ.setdefault("HF_HOME", str(local_models))

    # Only go offline if all requested models are already cached locally
    if required_model_name and not _is_model_locally_cached(required_model_name, str(local_models)):
        # Model not cached — allow online download
        return

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


# --------------------------------------------------------------------------- #
# Loading (lazy torch)
# --------------------------------------------------------------------------- #
def load_backbone(backbone_id: str, device: str = "cuda", feature: str = "cls",
                  img_size: int | None = None, hf_token: str | None = None):
    """Load a backbone and wrap it as a FeatureExtractor.

    Returns an ``nn.Module`` wrapper with ``.embed(images)->[B,D]``, ``.dim``,
    ``.spec`` and ``.feature``. Lazy-imports torch and the backend library.

    Parameters
    ----------
    img_size : int | None
        Override the model's default input resolution.  Must be a multiple of
        the patch size (14 for DINOv2).  When *None*, the pretrained default
        is used (e.g. 518 for DINOv2-reg models via timm).
    hf_token : str | None
        HuggingFace token for gated models (e.g. UNI, UNI2-h).  If *None*,
        falls back to the cached token from ``huggingface-cli login``.
    """
    import torch
    import torch.nn as nn

    spec = get_spec(backbone_id)
    if feature not in ("cls", "mean", "cls_mean"):
        raise ValueError(f"feature must be cls|mean|cls_mean, got {feature!r}")

    # Wire local HF cache, but only go offline if model is already cached
    _setup_local_hf_cache(required_model_name=spec.load_kwargs.get("model_name"))

    # Set HF token for gated models
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token

    # For gated models, ensure token is available
    if spec.requires_auth and not hf_token:
        # Try to read cached token
        _try_hf_login()

    # ---- construct the underlying model per backend -----------------------
    if spec.backend == "dinov2_hub":
        model = torch.hub.load(spec.load_kwargs["repo"], spec.load_kwargs["entry"])
    elif spec.backend == "timm":
        import timm
        kw = {k: v for k, v in spec.load_kwargs.items() if k != "model_name"}
        if img_size is not None:
            kw["img_size"] = img_size
        model = timm.create_model(spec.load_kwargs["model_name"],
                                  pretrained=True, num_classes=0, **kw)
    elif spec.backend == "hf_transformers":
        from transformers import AutoModel
        model = AutoModel.from_pretrained(spec.load_kwargs["hf_id"])
    else:  # pragma: no cover
        raise ValueError(f"unknown backend {spec.backend!r}")

    backend = spec.backend

    class _Wrapper(nn.Module):
        """Unifies token extraction across backends into cls/mean/cls_mean."""

        def __init__(self):
            super().__init__()
            self.model = model
            self.spec = spec
            self.feature = feature
            self.dim = spec.feature_dim(feature)

        def _tokens(self, x):
            """Return (cls_vec [B,D], patch_tokens [B,N,D])."""
            if backend == "dinov2_hub":
                out = self.model.forward_features(x)
                return out["x_norm_clstoken"], out["x_norm_patchtokens"]
            if backend == "timm":
                tok = self.model.forward_features(x)        # [B, T, D] or [B, D]
                if tok.dim() == 2:
                    return tok, tok.unsqueeze(1)
                npref = int(getattr(self.model, "num_prefix_tokens", 1))
                cls = tok[:, 0] if npref >= 1 else tok.mean(1)
                patch = tok[:, npref:]
                return cls, patch
            # hf_transformers
            out = self.model(pixel_values=x)
            hs = out.last_hidden_state                       # [B, 1+N, D]
            return hs[:, 0], hs[:, 1:]

        def embed(self, x):
            cls, patch = self._tokens(x)
            if self.feature == "cls":
                return cls
            mean = patch.mean(dim=1)
            if self.feature == "mean":
                return mean
            return torch.cat([cls, mean], dim=1)

        def forward(self, x):
            return self.embed(x)

    wrapper = _Wrapper().to(device).eval()
    return wrapper
