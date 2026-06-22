# 伪标签迭代 R0–R4

从 61881 张未标注测试集中，按类平衡策略迭代采集伪标签，逐步扩充训练池，构建越来越强的
教师 → 学生链。共迭代 5 轮（R0–R4）。

R0 教师为路径 B 最强配置（DINOv2 ViT-B 块解冻，5-fold 0.699）。每轮：
1. 教师在 61k 上产 TTA 概率
2. 类平衡采集 + 置信度门控 + 靶向反例挖掘
3. 学生训练（伪标签并入）
4. 学生 → 新教师

## 脚本说明

### 教师构建与聚合
| 文件 | 用途 |
|---|---|
| `build_teacher.py` | Endgame 阶段 B：各模型 61k TTA 概率加权集成成强教师 |
| `aggregate_round.py` | 单轮聚合器（本地收 OOF + test_probs） |
| `gen_oof_and_testprobs.py` | 每个 ckpt 生成 OOF 预测 + 61k test_probs |
| `collect_results.py` | 收集多机结果 |
| `check_oof.py` | 验证 oof_probs.npz 是否真 OOF（防 in-sample 膨胀） |
| `verify_pipeline.py` | 数值验证伪标签方案的核心声明 |

### 伪标签采集与门控
| 文件 | 用途 |
|---|---|
| `pseudolabel_61k.py` | N5：一次性类平衡伪标签采集（61k 未标注测试） |
| `select_pseudo.py` | 伪标签选择门（质量防火墙） |
| `accept_pseudo.py` | 严格接受准则（MASTERPLAN §5） |
| `curriculum_pseudo.py` | 置信度课程：从教师软标签挑伪标签并入训练池 |

### 靶向反例挖掘
| 文件 | 用途 |
|---|---|
| `mine_hard.py` | 从 R0–R3 全部 OOF 集成中挖掘可学习的硬反例 |
| `counterexamples/collect_counterexamples.py` | 反例收集与系统错误分析 |

### 多机部署
| 文件 | 用途 |
|---|---|
| `iterate_dispatch.py` | 分发 round-N 教师训练到 5 台服务器（paramiko） |
| `deploy_uni_5fold.py` | UNI 5-fold 训练部署到 5 台服务器 |
| `deploy_soup.py` | UNI 5-seed 部署 → 收集 soup → 最终 CSV |
| `start_uni_5fold.py` | UNI 5-fold nohup 启动 |
| `soup_and_submit.py` | 5 fold ckpt → soup → 测试推理 → CSV |
| `run_soup_s6.py` | s6 上收集 5 fold → soup → 61k 预测 → CSV |
| `launch_all.py` | 5 服务器训练启动（paramiko） |

### 监控与分析
| 文件 | 用途 |
|---|---|
| `monitor.py` | 训练监控 |
| `monitor_round1.py` | R1 监控：每 10 分钟检查，OOF 齐全则下载 |
| `full_audit_r0r4.py` | R0–R4 全审计 |
| `estimate_grade.py` | 仅用 250 平衡标签估计 61k 不平衡真实 macro-F1 |
| `eval_all_models.py` | 全模型评估 |
| `list_all_metrics.py` | 列出所有指标 |
| `analyze_oof.py` / `analyze_oof_v2.py` / `analyze_r2_oof.py` | OOF 分析 |
| `check_oof_keys.py` | OOF 键检查 |
| `compare_uni_fold_vs_final.py` | UNI fold vs 最终方案对比 |
| `make_confusion_viz.py` | 混淆可视化（错分样本 vs 正确样本） |
| `npz_to_csv.py` | mllm_07 OOF npz（含 61k test_probs）转 submission |
| `patch_mllm07.py` | 给 mllm_07 加 SDPA attention + chunk_size |
| `vlm_batched_opt.py` | VLM 批量特征提取优化 |
| `vlm_runtime_patched.py` | vlm_runtime.py 补丁（VLM 推理批量化） |

### Shell
| 文件 | 用途 |
|---|---|
| `iterate_round.sh` | 迭代轮次 shell |
| `qwen_optimized_r2.sh` | Qwen 优化 R2 |
| `run_teachers.sh` | 教师运行 |
| `ENV.sh` | 环境变量 |

## 运行流程

```bash
export PYTHONPATH=$(pwd)/src:$PYTHONPATH
cd pseudo_label

# R0：教师 = 路径 B 最强配置
python gen_oof_and_testprobs.py --ckpt ../pathB_dinov2/best_vitb.pth
python build_teacher.py --round 0

# 迭代 R1–R4
python iterate_dispatch.py --round 1
python aggregate_round.py --round 1
python pseudolabel_61k.py --round 1
python select_pseudo.py --round 1
python accept_pseudo.py --round 1
python curriculum_pseudo.py --round 1
# 重复至 R4

# 靶向反例挖掘（贯穿各轮）
python mine_hard.py --rounds 0,1,2,3
python counterexamples/collect_counterexamples.py

# UNI 5-fold 多机部署（最终轮）
python deploy_uni_5fold.py
python deploy_soup.py
```

## 结论

- 伪标签自训练是强额外增益模块。
- 靶向反例挖掘显著降低系统错误（C2/C3/C4 混淆）。
- R4 教师进入最终方案作为 UNI 5-fold 的初始化与伪标签源。
