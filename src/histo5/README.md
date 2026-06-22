# src/histo5 — 共享库

项目共享库，提供骨干加载、数据集、评估、特征提取、文本工具与可复现性工具。所有路径的
实验脚本均依赖此库（`from histo5.backbones import ...` 等）。

## 模块

### backbones/
- `dinov2.py` — DINOv2 骨干注册与加载（通用 + 病理专用：UNI / Phikon / Virchow）
- `clip.py` — CLIP 家族（对比视觉-语言）注册与加载（CLIP / OpenCLIP / BiomedCLIP / PLIP / CONCH）
- `vlm.py` — 生成式 VLM（LLaVA / Qwen-VL / InternVL）注册与 prompt/parse 辅助
- `vlm_runtime.py` — 生成式 VLM 的 torch 依赖运行时（加载 / generate / QLoRA SFT）

### data/
- `dataset.py` — 数据集扫描与加载
- `splits.py` — 250 图小样本集的分层 CV 划分
- `transforms.py` — 图像变换 / 增强预设（torchvision，lazy-import）

### eval/
- `metrics.py` — 5 类任务评估指标（macro-F1 / balanced accuracy）
- `oof.py` — OOF + test 概率存储（跨方法集成用）
- `submission.py` — `submission.csv` 写入与校验

### features/
- `extract.py` — 冻结特征提取接口与磁盘缓存

### text/
- `prompts.py` — 提示、病理概念库、零样本数学（torch-free / numpy）
- `semantics.py` — 每个 `Class_X` 的去匿名化语义名持久化

### utils/
- `seed.py` — 可复现性辅助

### 顶层
- `config.py` — 全局配置
- `heads.py` — 分类头

## 使用

```python
from histo5.backbones.dinov2 import load_dinov2
from histo5.data.splits import load_splits
from histo5.eval.metrics import macro_f1
```

确保 `src/` 在 `PYTHONPATH`：
```bash
export PYTHONPATH=$(pwd)/src:$PYTHONPATH
```
