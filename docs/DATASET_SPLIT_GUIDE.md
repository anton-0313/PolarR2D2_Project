# 数据集划分指南

## 推荐配置（2,022 个样本）

### 标准划分 (80/10/10)
```
训练集: 1,600 个 (80%)
验证集: 200 个 (10%)
测试集: 222 个 (10%)
```

**适用场景**: 标准训练，平衡训练数据和评估数据

---

## 最小可行规模

### 快速实验 (最小配置)
```
训练集: 500-800 个
验证集: 100 个
测试集: 100 个
总计: 700-1000 个
```

**优点**: 训练速度快，适合快速验证想法
**缺点**: 泛化能力有限，可能过拟合

### 推荐配置 (生产级)
```
训练集: 1,500-2,000 个
验证集: 200-300 个
测试集: 200-300 个
总计: 2,000+ 个
```

**优点**: 更好的泛化能力，更可靠的评估
**缺点**: 训练时间较长

---

## 使用方法

### 方法 1: 复制文件（推荐用于跨盘）

```bash
python scripts/split_dataset.py \
    --input_dir /mnt/d/1_MuchData_New/trichromatic/stokes_processed \
    --output_dir /mnt/d/1_MuchData_New/trichromatic/split \
    --train_ratio 0.8 \
    --val_ratio 0.1 \
    --test_ratio 0.1 \
    --seed 42
```

**输出结构**:
```
split/
├── train/          # 1,600 个 .npy 文件
├── val/            # 200 个 .npy 文件
├── test/           # 222 个 .npy 文件
└── split_info.txt  # 划分信息
```

### 方法 2: 符号链接（节省空间）

```bash
python scripts/split_dataset.py \
    --input_dir /mnt/d/1_MuchData_New/trichromatic/stokes_processed \
    --output_dir /mnt/d/1_MuchData_New/trichromatic/split \
    --use_symlink \
    --seed 42
```

**优点**: 不占用额外空间
**缺点**: 删除原文件会导致链接失效

---

## 自定义划分比例

### 场景 1: 数据充足，重视评估
```bash
--train_ratio 0.7 --val_ratio 0.15 --test_ratio 0.15
```
- 训练集: 1,415 个 (70%)
- 验证集: 303 个 (15%)
- 测试集: 304 个 (15%)

### 场景 2: 数据有限，最大化训练
```bash
--train_ratio 0.85 --val_ratio 0.075 --test_ratio 0.075
```
- 训练集: 1,719 个 (85%)
- 验证集: 152 个 (7.5%)
- 测试集: 151 个 (7.5%)

---

## 训练配置建议

### 小数据集 (500-1000 个)
```bash
python scripts/train.py \
    --data_root /path/to/split/train \
    --batch_size 8 \
    --epochs 50 \
    --lr 1e-4 \
    --img_size 512
```

**注意事项**:
- 使用较大的 batch size 提高稳定性
- 减少 epochs 避免过拟合
- 使用数据增强（SE(2) 变换）

### 标准数据集 (1500-2000 个)
```bash
python scripts/train.py \
    --data_root /path/to/split/train \
    --batch_size 4 \
    --epochs 100 \
    --lr 1e-4 \
    --img_size 512
```

**注意事项**:
- 标准配置，平衡训练速度和效果
- 使用验证集进行早停
- 监控训练/验证损失曲线

### 大数据集 (2000+ 个)
```bash
python scripts/train.py \
    --data_root /path/to/split/train \
    --batch_size 2 \
    --epochs 150 \
    --lr 5e-5 \
    --img_size 640
```

**注意事项**:
- 可以使用更大的图像尺寸
- 降低学习率提高稳定性
- 增加训练轮数充分学习

---

## 数据质量检查

### 检查数据分布
```python
import numpy as np
from pathlib import Path

def check_split_distribution(split_dir):
    for split in ['train', 'val', 'test']:
        files = list(Path(split_dir) / split).glob('*.npy')
        print(f"\n{split.upper()} 集:")
        print(f"  文件数: {len(files)}")

        # 随机采样检查
        sample = np.load(files[0])
        print(f"  数据形状: {sample.shape}")
        print(f"  数据类型: {sample.dtype}")
        print(f"  数值范围: [{sample.min():.2f}, {sample.max():.2f}]")

check_split_distribution('/mnt/d/1_MuchData_New/trichromatic/split')
```

### 验证物理一致性
```python
def validate_stokes_physics(stokes):
    """验证 Stokes 向量的物理约束"""
    S0 = stokes[0:3]  # 总光强
    S1 = stokes[3:6]  # 偏振差 1
    S2 = stokes[6:9]  # 偏振差 2

    # 物理约束: S1^2 + S2^2 <= S0^2
    P_lin = np.sqrt(S1**2 + S2**2)  # 线偏振度

    violations = (P_lin > S0).sum()
    total_pixels = S0.size

    print(f"物理约束违反: {violations}/{total_pixels} ({violations/total_pixels*100:.2f}%)")

    return violations == 0

# 检查样本
stokes = np.load('split/train/0000.npy')
is_valid = validate_stokes_physics(stokes)
print(f"物理一致性: {'✅ 通过' if is_valid else '❌ 失败'}")
```

---

## 常见问题

### Q1: 为什么需要验证集和测试集？
**A**:
- **验证集**: 用于调参（学习率、batch size）和早停，防止过拟合
- **测试集**: 用于最终评估，模拟真实场景性能

### Q2: 可以只用训练集和测试集吗？
**A**: 可以，但不推荐。没有验证集会导致：
- 无法进行早停，容易过拟合
- 超参数调优困难
- 测试集可能被"污染"（用于调参）

### Q3: 数据太少怎么办？
**A**:
1. 使用更强的数据增强（SE(2) 变换、颜色抖动）
2. 减少模型复杂度（降低通道数）
3. 使用预训练模型（如果有）
4. 考虑收集更多数据

### Q4: 如何确保划分的随机性？
**A**: 使用固定的随机种子（`--seed 42`），确保可复现性

---

## 下一步

数据集划分完成后：

1. **验证划分**:
   ```bash
   ls -lh split/train | wc -l
   ls -lh split/val | wc -l
   ls -lh split/test | wc -l
   ```

2. **开始训练**:
   ```bash
   python scripts/train.py \
       --data_root /mnt/d/1_MuchData_New/trichromatic/split/train \
       --batch_size 4 \
       --epochs 100
   ```

3. **监控训练**:
   - 查看训练/验证损失曲线
   - 使用 `inspect_physics.py` 检查物理热图
   - 定期在测试集上评估

---

**最后更新**: 2026-01-21
