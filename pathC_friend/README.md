# 路径 C — 朋友方案 ViT-S LoRA 复现 + 自训练

复现朋友提供的强基线管线（frozen_test macro-F1 0.835 单切分 / 5 折 ~0.63）：
**DINOv2 ViT-S/14 LoRA + 自训练（transductive 伪标签）+ Tukey 特征变换 + Mahalanobis**。

## 脚本说明

| 文件 | 用途 |
|---|---|
| `make_splits.py` | dev（40/类）+ frozen_test（10/类）划分 |
| `data.py` | 数据集工具（被多个脚本 import） |
| `features.py` | 骨干加载 + 特征提取 |
| `stain_aug.py` | HED 染色增强 |
| `train_lora.py` | LoRA 微调 DINOv2 ViT-S（r=32, α=64，仅 attn.qkv+proj，~9万可训练参数） |
| `self_train.py` | 自训练（伪标签 conf>0.9，transductive，3 轮） |
| `self_train_fusion.py` | 自训练融合版（reg4 DINOv2 + EMA） |
| `transductive.py` | Transductive 推理：[CLS] 384-d → Tukey β=0.5 → 中心化 → L2 → Mahalanobis（类原型 + 共享协方差 shrink=0.3） |
| `infer_lora.py` | LoRA 推理 → submission.csv |
| `run_5fold.py` | 5 折 CV 自训练实验 |
| `run_tune.py` | 系统超参搜索 |
| `run_fusion.py` | 4 骨干配方融合自训练 |
| `train_fusion.py` | reg4 DINOv2 + 朋友自训练框架融合训练 |
| `soup_block_unfreeze.py` | block-unfreeze FusionViT 检查点 model soup |
| `claude_experiments.py` | T1：metric_opt 后处理 + 多层 CLS + PT-MAP |
| `run_dino_next.py` | DINO Next 综合实验 |
| `run_t1_t3_experiments.py` | T1-T3 未完成实验综合执行 |
| `run_t1_t3_fix.py` | 修复并重跑失败的 T2-6/7/8、T3-11 |
| `run_v2_tune.py` | 完整版 self_train.py 多配置 5 折调参 |
| `run_v2_tune_r2.py` | 第 2 轮调参（B_ema 扩展到 5 折 + 新配置） |
| `remote_launcher.py` | 远程实验启动器（SSH 断开后持续运行） |
| `ssh_helper.py` | 远程 GPU 服务器 SSH 工具 |
| `run_fusion_v2.sh` | 融合 v2 shell |

## 复现流程

```bash
cd pathC_friend
python make_splits.py --src ../datasets/train_few_shot --seed 42
python train_lora.py --backbone vit_small_patch14_dinov2_lvd142m --lora-r 32 --lora-alpha 64
python self_train.py --rounds 3 --conf 0.9
python transductive.py --tukey 0.5 --shrink 0.3
python infer_lora.py --ckpt best.pt --out submission.csv
# 5 折：
python run_5fold.py
# 超参搜索：
python run_tune.py
```

## 结论

- 单一切分 frozen_test 0.835 是乐观数字；5 折均值仅 ~0.63，折间方差大（±0.05–0.12）。
- 全套管线（ViT-S LoRA + EMA + SupCon + HED + 伪标签 + Tukey + Maha）5 折 0.63。
- 弱于 DINOv2 ViT-B 块解冻（0.699），因此最终方案改用 UNI。
- 但"自训练 + Tukey + Maha"作为单模型内部技巧保留至最终方案。
