# 最终方案 — UNI 5-fold + 靶向反例训练 + Model Soup

最终提交的单模型管线（合规：无多模型集成、无 TTA）：
1. **UNI** 病理基础模型（ViT-H，H&E 预训练）作为骨干
2. **5-fold** 分层 CV（seed=42，configs/cv_5fold_seed42.json）
3. **靶向反例训练**：将伪标签迭代中挖掘的硬反例加入训练池
4. **Model Soup**：多种子权重平均 → 单一模型

## 结果

- 5-fold OOF macro-F1 = **0.786**
- 测试集（61881 张，类别不平衡）macro-F1 = **0.5275**

## 脚本说明

### 核心训练与推理
| 文件 | 用途 |
|---|---|
| `train_student.py` | 完整 pipeline 训练器：单模型在伪标签 manifest 上训练 |
| `soup.py` | 多种子权重平均（model soup）→ 单模型 |
| `infer_lora.py` | LoRA 微调 ckpt 推理 → submission.csv |
| `infer_submit.py` | 最终 61k 不平衡测试集推理 + 提交 |
| `infer_probs_tta.py` | 单 ckpt 61k 带 TTA（8 视图）→ 概率 npz（**仅分析用，最终方案不使用 TTA**） |

### 数据与特征
| 文件 | 用途 |
|---|---|
| `data.py` | 数据集工具（CLASS_NAMES 等，被多脚本 import） |
| `features.py` | 骨干加载 + 特征提取 |
| `make_splits.py` | dev（40/类）+ frozen_test（10/类）划分 |
| `stain_aug.py` | HED 染色增强 |

### 训练变体
| 文件 | 用途 |
|---|---|
| `train_lora.py` | LoRA 微调 DINOv2 / Phikon ViT 5 类小样本 |
| `self_train.py` | 自训练（伪标签，transductive） |
| `transductive.py` | Transductive 小样本推理 |
| `frozen_fm_transductive.py` | B1/B2：冻结病理 FM + transductive 读出 |
| `label_prop.py` | C1/C2：250 标注 + 61k 未标注大规模标签传播 |
| `tta_adapt.py` | D3：先验感知 TTA（SHOT/TENT，仅分析） |
| `ssl_continue.py` | N1：DINOv2 ViT-B 自监督继续训练（DINO 自蒸馏） |

### 后处理与评估
| 文件 | 用途 |
|---|---|
| `metric_opt.py` | macro-F1 后处理（类不平衡测试集） |
| `estimate_grade.py` | 仅用 250 平衡标签估计 61k 不平衡真实 F1 |
| `estimate_test_prior.py` | 测试集类先验（5 类比例）估计 |
| `eval_proxy.py` | 61k 不平衡 F1 的诚实本地代理 |

### 调参与验证
| 文件 | 用途 |
|---|---|
| `run_v2_tune.py` | 完整版 self_train.py 多配置 5 折调参 |
| `run_v2_tune_r2.py` | 第 2 轮调参（B_ema 扩 5 折 + 新配置） |
| `quick_smoke.py` | 5 骨干前向 + 反向冒烟测试 |
| `smoke_test_all.py` | 5 骨干加载 + LoRA 注入 + 前向冒烟 |
| `smoke_infer.py` | train_student 保存/加载 + infer_probs_tta 重载循环冒烟 |
| `inspect_all_backbones.py` | BiomedCLIP / CONCH 模型结构检查 |

### Shell（多机一键流程）
| 文件 | 用途 |
|---|---|
| `GO.sh` | 完整 pipeline 一键运行 |
| `run_all.sh` | 全量运行 |
| `run_shard.py` 相关 `run_shard.sh` | 分片运行 |
| `bootstrap.sh` | 环境引导 |
| `preflight.sh` | 预检 |
| `finalize.sh` | 收尾 |
| `detect_paths.sh` | 路径检测 |
| `sync.sh` | 同步 |
| `teacher_dryrun.sh` | 教师试运行 |

### 子脚本
| 文件 | 用途 |
|---|---|
| `scripts/upload_to_servers.py` | 上传到多 GPU 服务器 |

## 复现流程

```bash
export PYTHONPATH=$(pwd)/src:$PYTHONPATH
cd final_train

# 1. 数据划分
python make_splits.py --src ../datasets/train_few_shot --seed 42

# 2. 5-fold 训练（多机或单机）
bash GO.sh
# 或手动：
python train_student.py --fold 0 --backbone UNI --epochs 50 --seed 42
python train_student.py --fold 1 --backbone UNI --epochs 50 --seed 42
# ... fold 0-4

# 3. Model Soup（多种子权重平均）
python soup.py --ckpts fold0.pt fold1.pt fold2.pt fold3.pt fold4.pt --out soup.pt

# 4. 最终推理
python infer_submit.py --ckpt soup.pt --test ../datasets/test --out submission.csv

# 5. 评估
python estimate_grade.py --oof oof.npz
```

## 关键设计

- **UNI 骨干**： pathology 专用预训练 ViT-H，远优于通用 DINOv2。
- **5-fold**：固定 seed=42 划分，确保 OOF 评估可复现。
- **靶向反例**：从 R0–R3 OOF 集成中挖掘系统错误样本，强制学生学习。
- **Model Soup**：多种子权重平均降方差，仍是单模型（合规）。
- **不做 TTA / 不做多模型集成**：遵守项目约束。
