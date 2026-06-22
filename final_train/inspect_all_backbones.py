"""Inspect BiomedCLIP and CONCH model structures on server."""
import os, sys, glob, torch
os.environ["HF_HOME"] = "/root/autodl-tmp/ML_2_final/models"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Check biomedclip cache paths
biomed_paths = glob.glob("/root/autodl-tmp/ML_2_final/models/hub/*biomed*", recursive=True) + \
               glob.glob("/root/autodl-tmp/ML_2_final/models/hub/**/*biomed*", recursive=True)
print("biomedclip paths:", biomed_paths[:10])

# Try loading biomedclip
try:
    import open_clip
    m, _, _ = open_clip.create_model_and_transforms(
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    print("BiomedCLIP: LOADED OK")
    visual = m.visual
    print("Visual type:", type(visual))
    for name, mod in visual.named_children():
        print("  %s: %s" % (name, type(mod).__name__))
    # Check blocks
    if hasattr(visual, 'transformer'):
        for name, mod in visual.transformer.named_children():
            if hasattr(mod, 'named_children'):
                sub = [n for n, _ in mod.named_children()]
                print("  transformer.%s: %s -> %s" % (name, type(mod).__name__, sub[:8]))
    elif hasattr(visual, 'blocks'):
        blk = visual.blocks[0]
        print("Block[0] children:")
        for name, mod in blk.named_children():
            print("  %s: %s" % (name, type(mod).__name__))
    # feat dim
    print("Visual embed_dim:", getattr(visual, 'embed_dim', '?'))
    # Get all Linear layer names in visual
    print("\nBiomedCLIP visual Linear layers:")
    for name, mod in visual.named_modules():
        if isinstance(mod, torch.nn.Linear):
            print("  %s: %d->%d" % (name, mod.in_features, mod.out_features))
except Exception as e:
    print("BiomedCLIP: FAILED -", e)

# Check conch trunk
try:
    from conch.open_clip_custom import create_model_from_pretrained
    conch_model, _ = create_model_from_pretrained("conch_ViT-B-16", "hf_hub:MahmoodLab/CONCH")
    trunk = conch_model.visual.trunk
    print("\nCONCH trunk type:", type(trunk))
    print("CONCH trunk embed_dim:", trunk.embed_dim)
    blk = trunk.blocks[0]
    print("CONCH Block[0] Linear layers:")
    for name, mod in blk.named_modules():
        if isinstance(mod, torch.nn.Linear):
            print("  %s: %d->%d" % (name, mod.in_features, mod.out_features))
    # Check feat dim from encode_image
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        feat = conch_model.encode_image(x, proj_contrast=False, normalize=False)
    print("CONCH encode_image feat_dim:", feat.shape)
except Exception as e:
    print("CONCH: FAILED -", e)
