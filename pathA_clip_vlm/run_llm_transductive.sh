#!/bin/bash
# LLM路径 Transductive读出实验启动脚本
# 在服务器上运行: bash run_llm_transductive.sh

set -e
cd /root/autodl-tmp/ML_2_final

echo "=== LLM Transductive Experiments ==="
echo "Start time: $(date)"

# T1-1: CONCH trunk特征 (768-d) → transductive
echo ""
echo "=== T1-1a: CONCH trunk ==="
python experiments/mllm_14_llm_transductive.py \
    --encoder conch --conch-trunk --image-size 224 \
    2>&1 | tee -a artifacts/outputs/mllm_14_llm_transductive/conch_trunk.log

# T1-1b: CONCH projection (512-d, 对比) → transductive (对比)
echo ""
echo "=== T1-1b: CONCH projection (baseline) ==="
python experiments/mllm_14_llm_transductive.py \
    --encoder conch --image-size 224 \
    2>&1 | tee -a artifacts/outputs/mllm_14_llm_transductive/conch_proj.log

# T1-2: MUSK@384 → transductive
echo ""
echo "=== T1-2: MUSK@384 ==="
python experiments/mllm_14_llm_transductive.py \
    --encoder musk --image-size 384 \
    2>&1 | tee -a artifacts/outputs/mllm_14_llm_transductive/musk_384.log

# T1-3: MUSK@224 (对比baseline)
echo ""
echo "=== T1-3: MUSK@224 (baseline) ==="
python experiments/mllm_14_llm_transductive.py \
    --encoder musk --image-size 224 \
    2>&1 | tee -a artifacts/outputs/mllm_14_llm_transductive/musk_224.log

# T1-4: biomedclip → transductive
echo ""
echo "=== T1-4: biomedclip ==="
python experiments/mllm_14_llm_transductive.py \
    --encoder biomedclip --image-size 224 \
    2>&1 | tee -a artifacts/outputs/mllm_14_llm_transductive/biomedclip.log

# T1-5: plip → transductive
echo ""
echo "=== T1-5: PLIP ==="
python experiments/mllm_14_llm_transductive.py \
    --encoder plip --image-size 224 \
    2>&1 | tee -a artifacts/outputs/mllm_14_llm_transductive/plip.log

# T1-6: quiltnet_b32 → transductive
echo ""
echo "=== T1-6: quiltnet_b32 ==="
python experiments/mllm_14_llm_transductive.py \
    --encoder quiltnet_b32 --image-size 224 \
    2>&1 | tee -a artifacts/outputs/mllm_14_llm_transductive/quiltnet_b32.log

# T1-7: Qwen3-VL-8B vision tower → transductive
echo ""
echo "=== T1-7: Qwen3-VL-8B ==="
python experiments/mllm_14_llm_transductive.py \
    --encoder qwen3_vl_8b --image-size 224 \
    2>&1 | tee -a artifacts/outputs/mllm_14_llm_transductive/qwen3_vl_8b.log

echo ""
echo "=== All experiments complete! ==="
echo "End time: $(date)"
