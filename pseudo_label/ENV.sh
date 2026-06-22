# Source this on every server/shell:  source ENV.sh
# Points the existing histo5 scripts at the existing data/splits/models (no copying,
# no path guessing). fake_label holds only CODE; data stays where it is.
export ML2_DATA_RAW=/root/autodl-tmp/ML_2_final/datasets/raw            # 250 train (Class_0..4)
export ML2_TEST_DIR=/root/autodl-tmp/ML_2_final/datasets/test_shuffled  # 61881 test
export ML2_ARTIFACTS=/root/autodl-tmp/ML_2_final/artifacts             # EXISTING 5-fold splits + outputs/oof
export ML2_MODELS=/root/autodl-tmp/ML_2_final/models
export HF_HOME=/root/autodl-tmp/ML_2_final/models
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PY=/root/miniconda3/bin/python
