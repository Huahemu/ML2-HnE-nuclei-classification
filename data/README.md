# data — 数据准备

## prepare_data.py

将 `train_few_shot/`（250 张，5 类 × 50）划分为：
- `dev_few_shot/`：40 张/类 = 200 张（用于 5 折 CV）
- `frozen_test/`：10 张/类 = 50 张（平衡内部测试集，仅用于 pipeline 端到端验证，**不用于 HP 调参**）

## 运行

```bash
cd data
python prepare_data.py --src ../datasets/train_few_shot \
    --dev_out ../dev_few_shot --test_out ../frozen_test --seed 42
```

## 说明

- `frozen_test` 是平衡集，**不代表** 61k 测试集的真实（不平衡）分布。
- 所有 HP 选择必须在 `dev/` 上做 k-fold CV。
- 5 折 CV 划分固化在 `configs/cv_5fold_seed42.json`。
