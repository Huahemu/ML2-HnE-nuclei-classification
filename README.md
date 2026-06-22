# H&E 病理图像 5 分类（C0–C4）
本项目为机器学习课程期末项目：在仅有 **250 张标注 H&E 病理图像**（5 类均衡，每类 50 张）的
极端小样本条件下，对 **61881 张未标注测试图像** 进行 5 分类（C0–C4），评价指标为 macro-F1。

仓库整理了课程报告中提到的全部实验代码与最终 pipeline，按"路径 A → B → C → 伪标签迭代 →
最终方案"的探索顺序组织。

## 最终结果

| 指标 | 数值 |
|---|---|
| 5-fold OOF macro-F1（250 张 dev） | **0.786** |
| 测试集（61881 张，类别不平衡）macro-F1 | **0.5275** |

最终方案为单模型管线（合规，无多模型集成、无 TTA）：
**UNI 病理基础模型 5-fold 训练 + 靶向反例训练 + Model Soup（多种子权重平均）**。

## 目录结构

```
Github/
├── README.md                      # 本文件
├── requirements.txt               # Python 依赖
├── configs/
│   └── cv_5fold_seed42.json       # 5 折分层 CV 划分（seed=42，250 样本）
├── src/histo5/                    # 共享库：backbones / data / eval / features / text / utils
├── data/
│   └── prepare_data.py            # 数据准备：dev/test 划分
├── pathA_clip_vlm/                # 路径 A：CLIP / VLM / RAG-ICL / BiomedCLIP 微调
├── pathB_dinov2/                  # 路径 B：DINOv2 冻结探针 / LoRA / VPT / BitFit / 块解冻
├── pathC_friend/                  # 路径 C：朋友方案 ViT-S LoRA 复现 + 自训练
├── pseudo_label/                  # 伪标签迭代 R0–R4：教师构建 / 聚合 / 挖掘 / 部署
├── final_train/                   # 最终方案：UNI 5-fold + 靶向反例 + Model Soup
└── utils/                         # 辅助工具（split / tissue / SSH / 下载）
```

## 环境要求

- Python 3.10+
- CUDA 12.x（GPU 训练，建议 ≥ 24GB 显存用于 ViT-B/UNI）
- 主要依赖（见 `requirements.txt`）：
  - `torch>=2.1`, `torchvision>=0.16`
  - `timm>=1.0.3`（DINOv2 / UNI / Virchow 等病理模型）
  - `transformers>=4.49`（Phikon / PLIP / Qwen2.5-VL）
  - `peft>=0.11`（LoRA / QLoRA）
  - `open_clip_torch>=2.24`（CLIP / BiomedCLIP）
  - `scikit-learn>=1.3`, `numpy`, `pandas`, `pillow`, `tqdm`, `matplotlib`
  - 可选：`bitsandbytes`, `accelerate`, `trl`（生成式 VLM QLoRA 路线）
  - 可选：`umap-learn`（特征可视化）

安装：
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

部分病理模型为 gated（UNI / CONCH / BiomedCLIP / Phikon），需先在 HuggingFace / 各官方页面
申请权限并 `huggingface-cli login`。

## 数据准备

数据集需自行放置（仓库不含任何图像 / 标签 / 权重 / 结果文件）：

```
datasets/
├── train_few_shot/          # 250 张标注图像（5 类 × 50）
│   ├── Class_0/
│   ├── Class_1/
│   ├── Class_2/
│   ├── Class_3/
│   └── Class_4/
└── test/                    # 61881 张未标注测试图像
```

生成 dev / frozen_test 划分：
```bash
cd final_train
python make_splits.py --src ../datasets/train_few_shot \
    --dev_out ../dev_few_shot --test_out ../frozen_test --seed 42
```

5 折 CV 划分已预先固化在 `configs/cv_5fold_seed42.json`（seed=42，250 样本），保证各实验
可复现同一 OOF 评估。

## 复现步骤

### 1. 路径 A — CLIP / VLM 多模态实验（`pathA_clip_vlm/`）

训练无关 / 轻量微调的下界探索：
```bash
python 01_zeroshot.py            # CLIP 家族零样本（下界）
python 02_linear_probe.py        # CLIP 线性探针
python 03_coop.py                # CoOp 提示学习
python 04_vlm_qlora.py           # 生成式 VLM QLoRA 指令微调
python 05_rag_icl.py             # LLM + RAG few-shot
python 06_vlm_feature_probe.py   # VLM 视觉塔特征探针 + kNN
python 07_biomedclip_finetune.py # BiomedCLIP 编码器微调（路径 A 主力）
python 08_ensemble.py            # 跨方法集成（仅分析，不作最终提交）
```

### 2. 路径 B — DINOv2 精调（`pathB_dinov2/`）

```bash
python 01_linear_probe.py        # 冻结 DINOv2 + 线性探针
python 02_heads.py               # 冻结特征 + 轻量可训练头
python 03_peft_lora.py           # LoRA PEFT
python 04_peft_vpt.py            # Visual Prompt Tuning
python 05_peft_bitfit_ln.py      # BitFit / LayerNorm / 末 N 块解冻
# 最强单模型：ViT-B first4+last6+embed 块解冻 = 5-fold 0.699
```

### 3. 路径 C — 朋友方案复现（`pathC_friend/`）

ViT-S/14 LoRA + 自训练 + Mahalanobis：
```bash
python make_splits.py            # 生成 dev / frozen_test
python train_lora.py             # LoRA 微调 DINOv2 ViT-S
python self_train.py             # 伪标签自训练（transductive）
python transductive.py           # Tukey + 中心化 + L2 + Mahalanobis
python infer_lora.py             # 推理生成 submission.csv
python run_5fold.py              # 5 折 CV
python run_tune.py               # 超参搜索
```

### 4. 伪标签迭代 R0–R4（`pseudo_label/`）

从 61881 张未标注测试集中按类平衡策略采集伪标签，迭代 5 轮：
```bash
python build_teacher.py          # 构建教师集成（各模型 TTA 概率加权）
python aggregate_round.py        # 单轮聚合器（本地收 OOF + test_probs）
python pseudolabel_61k.py        # 一次性类平衡伪标签采集
python mine_hard.py              # 靶向反例挖掘（系统错误样本）
python select_pseudo.py          # 伪标签质量门控
python accept_pseudo.py          # 严格接受准则
python curriculum_pseudo.py      # 置信度课程并入训练池
python iterate_dispatch.py       # 多机分发迭代轮次
python deploy_uni_5fold.py       # UNI 5-fold 多机部署
python deploy_soup.py            # 多机 soup 收集 + 最终 CSV
```

### 5. 最终方案（`final_train/`）

UNI 5-fold + 靶向反例训练 + Model Soup：
```bash
python train_student.py          # 单 fold 训练（伪标签 manifest）
python soup.py                   # 多种子权重平均 → 单模型
python infer_lora.py             # LoRA 推理
python infer_probs_tta.py        # 带 TTA 概率推理（仅分析用）
python infer_submit.py           # 最终 61k 提交推理
python frozen_fm_transductive.py # 冻结 FM + transductive 读出
python label_prop.py             # 大规模标签传播
python metric_opt.py             # macro-F1 后处理
python estimate_test_prior.py    # 测试集类先验估计
python estimate_grade.py         # 真实 61k 不平衡 F1 估计
# 一键流程（多机）：
bash GO.sh                       # 完整 pipeline
bash run_all.sh                  # 全量运行
```

## 项目约束（评分硬性要求）

- **禁止多模型集成**：最终方案为单模型 / 单管线。
- **禁止 TTA**：评估 / 推理不做翻转旋转等多视图平均。
- **允许**：EMA、SWA、多种子权重平均（model soup）、自训练 / 伪标签（transductive）、
  特征后处理（Tukey / 中心化 / L2）、Mahalanobis 等单模型内部技巧。

## 探索结论（经验事实）

- 真实 5 折天花板（250 张，所有方法）≈ 0.65–0.70；0.84 级别数字来自单折波动。
- 冻结特征探针 0.47；原始像素 0.27。
- DINOv2 ViT-B `first4+last6+embed` 块解冻 = 5-fold 0.699（最稳单模型）。
- 朋友全套 ViT-S 管线 5 折 ~0.63（折间方差大）。
- **伪标签自训练是强额外模块**；最终方案换用 UNI 病理 FM + 5-fold + soup + 靶向反例
  → OOF 0.786，测试 0.5275。

## 说明

- 仓库仅含代码与配置，**不含**图像数据、模型权重、OOF/提交结果（.png / .npz / .csv / .pt）。
- 各子目录有独立 README 说明实验内容。
- 原始脚本逻辑完整保留，未做改写；脚本间 import 关系保持原状（多依赖 `src/histo5/` 或
  同目录模块）。
