#!/usr/bin/env python
"""Download all multimodal-route model weights to ``<repo>/models/``.

This script pre-downloads every model registered in the CLIP and VLM registries
so that experiment scripts can run offline. It uses ``HF_HOME`` / ``HUGGINGFACE_HUB_CACHE``
to point the HuggingFace cache at ``<repo>/models/`` (matching the existing
DINOv2 model cache layout).

Usage:
    # Download ALL models (contrastive + VLM; ~100 GB total)
    python scripts/download_mllm_models.py

    # Download only contrastive (CLIP-family) models — much smaller
    python scripts/download_mllm_models.py --contrastive-only

    # Download only a specific model
    python scripts/download_mllm_models.py --clip-ids clip_vitl14 conch musk

    # Download VLM models (7B-8B each; needs disk space + HF login for gated)
    python scripts/download_mllm_models.py --vlm-ids qwen3_vl_8b internvl3_8b

    # Skip gated models (CONCH, MUSK) if you don't have HF auth
    python scripts/download_mllm_models.py --skip-gated

Notes:
    * Set ``HF_ENDPOINT=https://hf-mirror.com`` for China mirror.
    * For gated models (CONCH, MUSK), run ``huggingface-cli login`` first
      and accept the model terms on the HuggingFace website.
    * VLM models (7B-8B) are large (~15-20 GB each). Download on a stable connection.
    * MUSK requires ``pip install git+https://github.com/lilab-stanford/MUSK.git``
      and is downloaded via timm, not the standard HF cache.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure project src is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from histo5 import config
from histo5.backbones.clip import CLIP_REGISTRY, get_clip_spec
from histo5.backbones.vlm import VLM_REGISTRY, get_vlm_spec


# A sensible default set: pathology + general contrastive encoders that the
# zero-shot / probe / RAG routes use, plus the two recommended generative VLMs.
RECOMMENDED_CLIP = ["clip_vitl14", "plip", "quiltnet_b32", "biomedclip", "conch", "musk"]
RECOMMENDED_VLM = ["qwen3_vl_8b", "qwen25_vl_7b"]


def _ensure_hf_token():
    """Make sure HF_TOKEN is set from cached credentials.

    When ``HF_HOME`` is overridden (pointed at <repo>/models), the
    huggingface_hub library looks for the token at ``${HF_HOME}/token``
    instead of the default ``~/.cache/huggingface/token``.  This function
    reads the token from the default location and sets the ``HF_TOKEN``
    environment variable so that all downstream libraries (timm, transformers,
    conch, etc.) can authenticate for gated models.
    """
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return
    for token_path in [
        Path.home() / ".cache" / "huggingface" / "token",
        Path.home() / ".huggingface" / "token",
    ]:
        if token_path.exists():
            token = token_path.read_text().strip()
            if token:
                os.environ["HF_TOKEN"] = token
                os.environ["HUGGING_FACE_HUB_TOKEN"] = token
                try:
                    from huggingface_hub import login
                    login(token=token, add_to_git_credential=False)
                except Exception:
                    pass
                return


def setup_cache_dir() -> Path:
    """Point the HF cache at the repo-relative ``models/`` dir; default to the
    China mirror if the user has not set ``HF_ENDPOINT`` themselves."""
    cache_dir = config.setup_hf_cache()             # HF_HOME -> <repo>/models
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    _ensure_hf_token()                              # fix gated-model auth
    return cache_dir


def download_clip_models(model_ids: list[str], skip_gated: bool = False):
    """Download CLIP-family model weights."""
    from huggingface_hub import snapshot_download

    for mid in model_ids:
        spec = get_clip_spec(mid)
        if skip_gated and spec.requires_auth:
            print(f"  [SKIP] {mid} (gated; --skip-gated)")
            continue

        print(f"\n=== CLIP: {spec.display_name} ({mid}) ===")
        print(f"  backend={spec.backend}  arch={spec.arch}  dim={spec.embed_dim}")
        print(f"  license={spec.license}  source={spec.source}")

        try:
            if spec.backend == "open_clip":
                import open_clip
                print(f"  Downloading via open_clip ({spec.load_kwargs['model_name']})...")
                _, _, _ = open_clip.create_model_and_transforms(
                    spec.load_kwargs["model_name"],
                    pretrained=spec.load_kwargs.get("pretrained"))
                print(f"  [OK] {mid}")

            elif spec.backend == "hf_clip":
                from transformers import AutoModel, AutoProcessor
                hf_id = spec.load_kwargs["hf_id"]
                print(f"  Downloading via transformers ({hf_id})...")
                AutoModel.from_pretrained(hf_id)
                AutoProcessor.from_pretrained(hf_id)
                print(f"  [OK] {mid}")

            elif spec.backend == "conch":
                print(f"  Downloading via conch (gated model)...")
                # HF_TOKEN env var is already set by _ensure_hf_token();
                # conch's create_model_from_pretrained reads it automatically.
                from conch.open_clip_custom import create_model_from_pretrained
                create_model_from_pretrained("conch_ViT-B-16",
                                            spec.load_kwargs["hf_id"])
                print(f"  [OK] {mid}")

            elif spec.backend == "musk":
                print(f"  Downloading MUSK via timm + huggingface_hub...")
                # Import musk.modeling first so it registers its custom timm
                # models (musk_large_patch16_384) with the timm model registry.
                import musk.modeling  # noqa: F401 — registers custom timm models
                from musk import utils as musk_utils
                from timm.models import create_model as timm_create
                model = timm_create(spec.load_kwargs["timm_model"])
                musk_utils.load_model_and_may_interpolate(
                    spec.load_kwargs["hf_id"], model, "model|module", "")
                print(f"  [OK] {mid}")

        except Exception as e:
            print(f"  [FAIL] {mid}: {type(e).__name__}: {e}")
            print(f"         Install missing deps or check HF auth.")


def download_vlm_models(model_ids: list[str], skip_gated: bool = False):
    """Download VLM model weights (large — 7B+ models)."""
    for mid in model_ids:
        spec = get_vlm_spec(mid)
        if skip_gated and spec.requires_auth:
            print(f"  [SKIP] {mid} (gated; --skip-gated)")
            continue

        print(f"\n=== VLM: {spec.display_name} ({mid}) ===")
        print(f"  params={spec.params_b:.1f}B  family={spec.family}")
        print(f"  license={spec.license}  source={spec.source}")
        print(f"  vision_encoder={spec.vision_encoder}  llm={spec.llm}")

        try:
            from huggingface_hub import snapshot_download
            from transformers import AutoProcessor
            print(f"  Downloading via transformers ({spec.source})...")
            print(f"  WARNING: this may take a while (~{spec.params_b:.0f}B params)...")
            try:
                AutoProcessor.from_pretrained(spec.source)
            except Exception as proc_err:
                print(f"  [WARN] AutoProcessor failed ({proc_err}); "
                      "skipping processor, downloading weights only")
            # Don't load the full model here (too much RAM); just download weights
            snapshot_download(spec.source)
            print(f"  [OK] {mid}")

        except Exception as e:
            print(f"  [FAIL] {mid}: {type(e).__name__}: {e}")
            print(f"         Install missing deps or check HF auth.")


def main():
    ap = argparse.ArgumentParser(
        description="Download multimodal model weights to <repo>/models/")
    ap.add_argument("--clip-ids", nargs="*", default=None,
                    help="Specific CLIP model IDs to download (default: all)")
    ap.add_argument("--vlm-ids", nargs="*", default=None,
                    help="Specific VLM model IDs to download (default: none)")
    ap.add_argument("--contrastive-only", action="store_true",
                    help="Only download CLIP-family (contrastive) models")
    ap.add_argument("--recommended", action="store_true",
                    help="Download the recommended set (path+general CLIP + "
                         "Qwen3-VL-8B + Qwen2.5-VL-7B)")
    ap.add_argument("--skip-gated", action="store_true",
                    help="Skip models requiring HF authentication (CONCH, MUSK)")
    ap.add_argument("--list", action="store_true",
                    help="List all registered models and exit")
    args = ap.parse_args()
    if args.recommended:
        if args.clip_ids is None:
            args.clip_ids = list(RECOMMENDED_CLIP)
        if args.vlm_ids is None and not args.contrastive_only:
            args.vlm_ids = list(RECOMMENDED_VLM)

    cache_dir = setup_cache_dir()

    if args.list:
        print("=== CLIP-family models ===")
        for mid, spec in CLIP_REGISTRY.items():
            auth = " [GATED]" if spec.requires_auth else ""
            print(f"  {mid:<28} {spec.display_name:<42} dim={spec.embed_dim}{auth}")
        print(f"\n=== VLM models ===")
        for mid, spec in VLM_REGISTRY.items():
            auth = " [GATED]" if spec.requires_auth else ""
            print(f"  {mid:<28} {spec.display_name:<42} {spec.params_b:.1f}B{auth}")
        return

    print(f"HF cache dir: {cache_dir}")
    if os.environ.get("HF_ENDPOINT"):
        print(f"HF mirror:    {os.environ['HF_ENDPOINT']}")

    # CLIP-family (contrastive) models
    clip_ids = args.clip_ids if args.clip_ids is not None else list(CLIP_REGISTRY.keys())
    download_clip_models(clip_ids, skip_gated=args.skip_gated)

    # VLM (generative) models
    if not args.contrastive_only:
        vlm_ids = args.vlm_ids if args.vlm_ids is not None else []
        if vlm_ids:
            download_vlm_models(vlm_ids, skip_gated=args.skip_gated)
        else:
            print("\n(No VLM models requested. Use --vlm-ids to download VLMs, "
                  "e.g. --vlm-ids qwen3_vl_8b internvl3_8b)")

    print("\nDone! Models are cached in:", cache_dir)


if __name__ == "__main__":
    main()
