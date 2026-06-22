# utils — 辅助工具

跨路径共享的辅助脚本（数据划分、组织识别、外部 OOF 导入、SSH、模型下载等）。

## 脚本说明

| 文件 | 用途 |
|---|---|
| `make_splits.py` | 5 折分层 CV 划分（生成 configs/cv_5fold_seed42.json） |
| `identify_tissue.py` | 组织区域识别 |
| `import_external_oof.py` | 导入外部 OOF 结果 |
| `probe_llm_input.py` | LLM 输入探查 |
| `probe_merger.py` | 合并器探查 |
| `ssh_helper.py` | 远程 GPU 服务器 SSH 工具 |
| `download_mllm_models.py` | 下载多模态 LLM 模型 |
| `fix_semantics.py` | 语义修复 |
| `run_all_llm.sh` | LLM 全量运行 shell |

## 说明

- `make_splits.py` 生成的 5 折划分固化在 `configs/cv_5fold_seed42.json`，所有实验共用。
- SSH 工具用于多机训练部署（5 台 GPU 服务器）。
