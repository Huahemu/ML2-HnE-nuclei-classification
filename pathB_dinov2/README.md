# 路径 B — DINOv2 精调

在 DINOv2 自监督视觉骨架上系统对比冻结探针、PEFT（LoRA / VPT / BitFit）与块解冻策略，
找到最强合规单模型配置。

## 脚本说明

| 文件 | 用途 |
|---|---|
| `01_linear_probe.py` | L0 基线：冻结 DINOv2 特征 + 线性探针 |
| `02_heads.py` | L1：冻结特征 + 轻量可训练头（kNN / MLP / logic-regression 等） |
| `03_peft_lora.py` | L2-1：LoRA PEFT（qkv + proj，r=32 α=64） |
| `04_peft_vpt.py` | L2-2：Visual Prompt Tuning |
| `05_peft_bitfit_ln.py` | L2-3：BitFit / LayerNorm / 末 N 块解冻（**含最强配置**） |
| `lora_dinov2/run_lora.py` | LoRA 独立运行封装 |

## 最强配置

**DINOv2 ViT-B/14，`first4 + last6 + patch-embed` 块解冻**：
- 5-fold OOF macro-F1 = **0.699 ± 0.016**（最稳单模型）
- 远优于纯 LoRA-attn 与 ViT-S，ViT-L 过拟合

## 依赖

- `timm>=1.0.3`（DINOv2 ViT-S/B/L）
- `peft`（LoRA）
- 共享库 `src/histo5/backbones/dinov2.py`、`features/extract.py`

## 运行

```bash
export PYTHONPATH=$(pwd)/src:$PYTHONPATH
cd pathB_dinov2
python 01_linear_probe.py --backbone vit_small_patch14_dinov2_lvd142m
python 05_peft_bitfit_ln.py --backbone vit_base_patch14_dinov2_lvd142m \
    --unfreeze first4_last6_embed --epochs 100
```

## 结论

- 冻结特征探针 0.47；块解冻早+晚层+patch-embed > LoRA-attn；ViT-B > ViT-S。
- stain-norm、HED、强 ColorJitter → 有害；伪标签自训练 → 强额外增益。
- 该配置进入伪标签迭代作为 R0 教师。
