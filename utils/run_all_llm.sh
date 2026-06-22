#!/usr/bin/env bash
# =============================================================================
# run_all_llm.sh — 大语言模型(VLM/LLM)路线全流程编排
# 在云端 GPU（RTX 5090, 32GB）上串行跑完 去匿名 -> 零样本 -> 检索/RAG ->
# CoOp -> (可选)VLM QLoRA / VLM-ICL -> 集成+提交。所有路径相对、可移植。
#
# 用法：
#   cd <项目根>            # 含本脚本的仓库根目录
#   bash scripts/run_all_llm.sh
#
# 环境开关（按需 export）：
#   RUN_VLM=1            也跑生成式 VLM（QLoRA + 多图ICL，较慢，默认关闭）
#   SKIP_DOWNLOAD=1      跳过模型下载（已下好权重）
#   TEST_DIR=datasets/test   指定测试集目录则额外产出 submission.csv
# =============================================================================
set -euo pipefail

# 项目根 = 脚本上一级目录（相对、可移植）
HERE="$(cd "$(dirname "$0")" && pwd)"
PROJ_DIR="$(cd "$HERE/.." && pwd)"
cd "$PROJ_DIR"
echo "[$(date)] PROJ_DIR=$PROJ_DIR"

# 国内 HF 镜像 + 把所有权重缓存进 ./models（相对路径）
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="$PROJ_DIR/models"
export HUGGINGFACE_HUB_CACHE="$PROJ_DIR/models/hub"
export PYTHONUNBUFFERED=1
mkdir -p models/hub artifacts/outputs submissions

# 对比式编码器（去匿名/零样本/检索/集成用；CONCH、MUSK 为 gated，需已接受许可）
CLIP_BB="conch musk plip biomedclip quiltnet_b32 clip_vitl14"
# CoOp 只支持 open_clip 文本塔
COOP_BB="clip_vitl14 quiltnet_b32 biomedclip"
SUBMIT_ARGS=()
if [ -n "${TEST_DIR:-}" ]; then SUBMIT_ARGS=(--test-dir "$TEST_DIR"); fi

echo "[$(date)] [0/8] torch-free 冒烟测试 + 生成 5 折划分"
python tests/test_smoke.py
python scripts/make_splits.py

if [ "${SKIP_DOWNLOAD:-0}" != "1" ]; then
  echo "[$(date)] [1/8] 下载推荐模型权重到 ./models"
  python scripts/download_mllm_models.py --recommended || \
    echo "  (部分模型下载失败，检查 HF 登录/许可后可重试)"
fi

echo "[$(date)] [2/8] CLIP 线性探针 + 概念去匿名（写语义到 artifacts/outputs/semantics.json）"
python experiments/mllm_01_clip_probe.py --backbones $CLIP_BB --identify --write-oof "${SUBMIT_ARGS[@]}"

echo "[$(date)] [3/8] CLIP 零样本（用去匿名语义构造 prompt）"
python experiments/mllm_00_zeroshot.py --backbones $CLIP_BB --write-oof "${SUBMIT_ARGS[@]}"

echo "[$(date)] [4/8] 检索/RAG（kNN + 原型；这是最稳的主力）"
python experiments/mllm_04_rag_icl.py --backbones $CLIP_BB --ks 1 3 5 9 --write-oof "${SUBMIT_ARGS[@]}"

echo "[$(date)] [5/8] CoOp 提示学习（open_clip 文本塔）"
for bb in $COOP_BB; do
  python experiments/mllm_02_coop_prompt.py --backbone "$bb" --n-ctx 16 --epochs 80 --write-oof
done

# 生成式 VLM 列表（默认只用 qwen3_vl_8b，省硬盘；如需追加： VLM_IDS="qwen3_vl_8b qwen25_vl_7b"）
VLM_IDS="${VLM_IDS:-qwen3_vl_8b}"
FIRST_VLM="${VLM_IDS%% *}"
if [ "${RUN_VLM:-0}" = "1" ]; then
  echo "[$(date)] [6/8] 生成式 VLM：先冒烟，再 5 折 QLoRA（$VLM_IDS）"
  python experiments/mllm_03_vlm_qlora.py --vlm "$FIRST_VLM" --smoke
  for v in $VLM_IDS; do
    python experiments/mllm_03_vlm_qlora.py --vlm "$v" --folds all --epochs 3 --write-oof "${SUBMIT_ARGS[@]}"
  done
  echo "[$(date)] [7/8] VLM 多图上下文(RAG-ICL)"
  python experiments/mllm_04_rag_icl.py --backbones conch --ks 5 --vlm "$FIRST_VLM" --shots 4 --write-oof
else
  echo "[$(date)] [6-7/8] 跳过生成式 VLM（设 RUN_VLM=1 开启）"
fi

echo "[$(date)] [8/8] 跨方法集成 + 误差分析 + 提交"
python experiments/mllm_05_ensemble.py --weight f1 --greedy --submit submissions/ensemble.csv

echo "[$(date)] 全流程完成。结果见 artifacts/outputs/，提交见 submissions/。"
