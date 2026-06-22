# 路径 A — CLIP / VLM 多模态实验

在 250 张小样本上探索"视觉-语言"路线的下界与上限：训练无关的零样本 / 线性探针，到
轻量提示学习（CoOp）、生成式 VLM QLoRA、RAG-ICL，最后到 BiomedCLIP 编码器微调（路径 A
主力方案）。

## 脚本说明

| 文件 | 用途 |
|---|---|
| `01_zeroshot.py` | CLIP 家族（CLIP / OpenCLIP / BiomedCLIP / PLIP / CONCH）零样本分类，训练无关下界 |
| `02_linear_probe.py` | CLIP 家族视觉塔冻结特征 + 线性探针 + 概念识别 |
| `03_coop.py` | CoOp 风格提示学习（仅训练 prompt embedding） |
| `04_vlm_qlora.py` | 生成式 VLM（Qwen2.5-VL 等）QLoRA 指令微调 |
| `05_rag_icl.py` | LLM + RAG few-shot 推理（作业"大语言模型 + RAG"路径） |
| `06_vlm_feature_probe.py` | VLM 视觉塔特征探针 + kNN |
| `07_biomedclip_finetune.py` | BiomedCLIP 编码器微调（路径 A 主力，最强多模态方案） |
| `08_ensemble.py` | 跨方法集成 + 误差分析（**仅内部分析，不作最终提交**，受项目约束限制） |
| `run_biomedclip.py` | BiomedCLIP 运行封装 |
| `read_biomedclip.py` | BiomedCLIP 模型结构检查 |
| `run_llm_transductive.sh` | LLM transductive 读出实验 shell |

## 依赖

- `open_clip_torch`（CLIP / BiomedCLIP）
- `transformers`（Qwen2.5-VL / Phikon）
- `peft` + `bitsandbytes` + `trl` + `accelerate`（QLoRA 路线）
- 共享库 `src/histo5/backbones/clip.py`、`vlm.py`、`vlm_runtime.py`

## 运行

```bash
# 从 Github 根目录运行，确保 src/ 在 PYTHONPATH
export PYTHONPATH=$(pwd)/src:$PYTHONPATH
cd pathA_clip_vlm
python 01_zeroshot.py --backbone biomedclip
python 07_biomedclip_finetune.py --epochs 50 --lr 1e-4
```

## 结论

- 零样本 / 线性探针在 250 张上 macro-F1 ≈ 0.27–0.47（下界）。
- BiomedCLIP 微调为路径 A 最强，但弱于 DINOv2 块解冻（路径 B）。
- 生成式 VLM QLoRA 在小样本上易过拟合，未进入最终方案。
