# Train/Test 和 Utils 代码修复计划

> **问题**：核心模型已修复 InstanceNorm，但训练脚本和其他代码仍在使用旧参数
> **影响范围**：训练脚本、测试代码、数据预处理器

---

## 🔍 问题分析

### 发现的问题文件

1. **`scripts/train.py:250`** - 训练脚本仍使用 `use_instance_norm=True`
2. **`src/models/polar_r2d2_v2.py:25`** - 主模型仍接受 `use_instance_norm` 参数
3. **`src/data/stokes_preprocessor.py:24`** - 预处理器仍使用 InstanceNorm

### 问题根源

我们修复了 `polar_r2d2_v2_direct.py` 和 `encoder.py`，但项目中还有另一条代码路径：

```
训练脚本 (train.py)
    ↓
主模型 (polar_r2d2_v2.py)
    ↓
预处理器 (stokes_preprocessor.py) ← 仍使用 InstanceNorm！
    ↓
编码器 (encoder.py) ← 已修复
```

---

## 🎯 修复策略

### 方案 A：完全移除 InstanceNorm（推荐）

**优点**：
- 符合 FRAMEWORK.md 物理约束
- 代码简洁，无歧义
- 避免用户误用

**缺点**：
- 需要修改多个文件
- 可能影响已有的训练检查点

### 方案 B：保留参数但默认禁用

**优点**：
- 向后兼容
- 可以对比实验

**缺点**：
- 违反 FRAMEWORK.md 规范
- 容易被误用

**推荐**：采用方案 A

---

## 📋 修复清单

### 1. 修复 `src/data/stokes_preprocessor.py`

**当前代码**：
```python
def __init__(self, use_instance_norm: bool = True):
    super().__init__()
    self.use_instance_norm = use_instance_norm

    if use_instance_norm:
        self.polar_norm = nn.InstanceNorm2d(6, affine=False)  # ❌
```

**修复方案**：
```python
def __init__(self, polar_scale: float = 1.0):
    super().__init__()

    # S1/S2 可学习缩放 (保护物理零交叉)
    # 根据 FRAMEWORK.md: 禁止使用 InstanceNorm centering
    self.polar_scale = nn.Parameter(
        torch.tensor(polar_scale),
        requires_grad=True
    )
```

**forward 方法修复**：
```python
def normalize_stokes(self, stokes: torch.Tensor) -> torch.Tensor:
    S0 = stokes[:, 0:3, :, :]
    S12 = stokes[:, 3:9, :, :] * self.polar_scale  # ✅ 仅缩放
    return torch.cat([S0, S12], dim=1)
```

---

### 2. 修复 `src/models/polar_r2d2_v2.py`

**当前代码**：
```python
def __init__(
    self,
    output_stride: int = 8,
    descriptor_dim: int = 256,
    use_instance_norm: bool = True  # ❌
):
    self.preprocessor = StokesPreprocessor(use_instance_norm=use_instance_norm)
```

**修复方案**：
```python
def __init__(
    self,
    output_stride: int = 8,
    descriptor_dim: int = 256,
    polar_scale: float = 1.0  # ✅
):
    self.preprocessor = StokesPreprocessor(polar_scale=polar_scale)
```

---

### 3. 修复 `scripts/train.py`

**当前代码**：
```python
model = PolarR2D2V2(
    output_stride=8,
    descriptor_dim=256,
    use_instance_norm=True  # ❌
).to(device)
```

**修复方案**：
```python
model = PolarR2D2V2(
    output_stride=8,
    descriptor_dim=256,
    polar_scale=1.0 / 255.0  # ✅ 归一化到 [0,1]
).to(device)
```

---

### 4. 检查测试文件

需要检查并修复以下测试文件：
- `docsfiles/test_training.py`
- `docsfiles/test_pipeline.py`
- `docsfiles/test_spd_integration.py`
- `docsfiles/diagnose_nan.py`

**修复模式**：将所有 `use_instance_norm=True` 替换为 `polar_scale=1.0`

---

## 🔧 执行步骤

### 步骤 1：修复核心文件（优先级 P0）
1. [ ] 修复 `src/data/stokes_preprocessor.py`
2. [ ] 修复 `src/models/polar_r2d2_v2.py`
3. [ ] 修复 `scripts/train.py`

### 步骤 2：修复测试文件（优先级 P1）
4. [ ] 修复 `docsfiles/test_training.py`
5. [ ] 修复 `docsfiles/test_pipeline.py`
6. [ ] 修复 `docsfiles/test_spd_integration.py`
7. [ ] 修复 `docsfiles/diagnose_nan.py`

### 步骤 3：验证（优先级 P0）
8. [ ] 运行单元测试验证物理符号保留
9. [ ] 运行训练脚本验证无错误
10. [ ] 检查模型输出的 Stokes 向量范围

---

## ⚠️ 注意事项

### 训练检查点兼容性

**问题**：旧的检查点包含 `polar_norm` 参数，新代码使用 `polar_scale`

**解决方案**：添加检查点加载兼容性代码

```python
def load_checkpoint_compatible(model, checkpoint_path):
    state_dict = torch.load(checkpoint_path)

    # 移除旧的 InstanceNorm 参数
    keys_to_remove = [k for k in state_dict.keys() if 'polar_norm' in k]
    for key in keys_to_remove:
        del state_dict[key]
        print(f"⚠️ 移除旧参数: {key}")

    # 加载剩余参数
    model.load_state_dict(state_dict, strict=False)
    print("✅ 检查点加载完成（兼容模式）")
```

### polar_scale 初始化建议

根据数据范围选择合适的初始值：

| 数据范围 | 推荐 polar_scale | 说明 |
|---------|-----------------|------|
| [0, 255] | 1.0 / 255.0 | 归一化到 [0,1] |
| [0, 1] | 1.0 | 已归一化 |
| [-1, 1] | 1.0 | 已归一化 |
| 未知 | 1.0 | 让网络学习 |

---

## 📊 修复后的代码流程

```
训练脚本 (train.py)
    ↓ polar_scale=1.0/255.0
主模型 (polar_r2d2_v2.py)
    ↓ polar_scale
预处理器 (stokes_preprocessor.py)
    ↓ S12 * polar_scale (仅缩放，不减均值)
编码器 (encoder.py)
    ↓ 无归一化
特征提取
```

**物理保证**：S1/S2 的符号在整个流程中保持不变 ✅

---

## 🎯 下一步行动

1. **立即执行**：修复 P0 优先级文件（核心训练流程）
2. **本周完成**：修复 P1 优先级文件（测试代码）
3. **验证**：运行训练脚本，检查热图质量
4. **文档**：更新 README 和训练文档

---

**是否立即执行修复？**
- [ ] 是，立即修复所有文件
- [ ] 否，先修复核心文件（P0）
- [ ] 让我先备份现有代码
