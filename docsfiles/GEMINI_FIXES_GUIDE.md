# Gemini审查 - 关键修复实施指南

基于Gemini的完整审查报告，本文档提供**立即可执行**的修复方案。

---

## 🚨 优先级1: 熔断级风险修复 (今天必须完成)

### 修复1: 移除S1/S2的InstanceNorm

**文件**: `src/data/stokes_preprocessor.py`

**当前代码**:
```python
def __init__(self, use_instance_norm: bool = True):
    if use_instance_norm:
        self.polar_norm = nn.InstanceNorm2d(6, affine=False)  # ❌ 破坏物理意义
```

**修复后**:
```python
def __init__(self, use_instance_norm: bool = True):
    # ✅ 移除InstanceNorm，保留物理量的绝对值
    # 如果需要缩放，使用固定系数
    self.polar_scale = 10.0  # 可调整的固定缩放因子
    self.use_instance_norm = False  # 强制禁用
```

**修复normalize_stokes方法**:
```python
def normalize_stokes(self, stokes: torch.Tensor) -> torch.Tensor:
    S0 = stokes[:, 0:3, :, :]
    S12 = stokes[:, 3:9, :, :]

    # ✅ 使用固定缩放而非InstanceNorm
    S12 = S12 * self.polar_scale

    return torch.cat([S0, S12], dim=1)
```

---

### 修复2: Circle Loss添加裁剪

**文件**: `src/losses/polar_losses.py`

**当前代码**:
```python
def forward(self, sp: torch.Tensor, sn: torch.Tensor) -> torch.Tensor:
    logit_p = -self.gamma * alpha_p * (sp - 1.0 + self.m)
    logit_n = self.gamma * alpha_n * (sn - self.m)

    loss = torch.log1p(
        torch.sum(torch.exp(logit_n), dim=-1) * torch.exp(logit_p)
    )  # ❌ 可能溢出
```

**修复后**:
```python
def forward(self, sp: torch.Tensor, sn: torch.Tensor) -> torch.Tensor:
    logit_p = -self.gamma * alpha_p * (sp - 1.0 + self.m)
    logit_n = self.gamma * alpha_n * (sn - self.m)

    # ✅ 强制裁剪防止溢出
    logit_p = torch.clamp(logit_p, max=80.0)
    logit_n = torch.clamp(logit_n, max=80.0)

    loss = torch.log1p(
        torch.sum(torch.exp(logit_n), dim=-1) * torch.exp(logit_p)
    )
```

---

### 修复3: SVD失败时跳过batch

**文件**: `scripts/train.py`

**当前代码**:
```python
except RuntimeError as e:
    print(f"⚠️ SVD失败,返回单位矩阵: {e}")
    H = torch.eye(3, device=device).unsqueeze(0).repeat(B, 1, 1)  # ❌ 毒药数据
```

**修复后**:
```python
except RuntimeError as e:
    print(f"⚠️ SVD失败,返回None: {e}")
    return None  # 返回None标记失败
```

**在train_epoch中添加检查**:
```python
for batch_idx, batch in enumerate(pbar):
    stokes1 = batch['stokes'].to(device)
    B, _, H, W = stokes1.shape

    # 生成归一化单应性矩阵
    H_norm = get_normalized_homography(B, device, max_perturb=0.2)

    # ✅ 检查SVD是否失败
    if H_norm is None:
        print(f"⚠️ Batch {batch_idx}: SVD失败,跳过")
        continue

    # 正常训练流程...
```

---

## ⚠️ 优先级2: 逻辑漏洞修复 (本周完成)

### 修复4: 归一化逻辑基于dtype

**文件**: `src/data/dataset.py`

**当前代码**:
```python
# ❌ 根据数值猜测
scale = 1.0
if S0.max() > 1.0:
    scale = 1.0 / 255.0
```

**修复后**:
```python
# ✅ 根据dtype判断
if data.dtype == np.uint8:
    scale = 1.0 / 255.0
elif data.dtype in [np.float32, np.float64]:
    # 检查是否在[0,1]范围
    if data.max() > 1.0:
        scale = 1.0 / 255.0  # 可能是0-255的float
    else:
        scale = 1.0  # 已归一化
else:
    raise ValueError(f"不支持的数据类型: {data.dtype}")
```

---

### 修复5: DoLP下采样使用MaxPool

**文件**: `src/models/encoder.py` (或新的`polar_guidance.py`)

**当前代码**:
```python
# ❌ 双线性插值模糊峰值
dolp_map = F.interpolate(dolp_map, size=intensity_feat.shape[2:],
                         mode='bilinear', align_corners=False)
```

**修复后**:
```python
# ✅ 使用MaxPool保留峰值
pool_h = dolp_map.shape[2] // intensity_feat.shape[2]
pool_w = dolp_map.shape[3] // intensity_feat.shape[3]

if pool_h > 1 or pool_w > 1:
    dolp_map = F.max_pool2d(dolp_map, kernel_size=(pool_h, pool_w),
                           stride=(pool_h, pool_w))
```

---

## 💡 优先级3: 架构优化 (下周完成)

### 优化1: 物理约束检查

**文件**: `src/data/dataset.py`

**添加到__getitem__方法**:
```python
# 物理合法性检查: S0^2 >= S1^2 + S2^2
dolp = torch.sqrt(S1**2 + S2**2)
violation = dolp > (S0 + 1e-6)

if violation.any():
    print(f"⚠️ 检测到物理违规: {violation.sum().item()} 像素")
    # 强制裁剪到物理合法范围
    scale_factor = S0 / (dolp + 1e-8)
    scale_factor = torch.clamp(scale_factor, max=1.0)
    S1 = S1 * scale_factor
    S2 = S2 * scale_factor
```

---

### 优化2: 使用PolarGuidanceModule

**文件**: `src/models/encoder.py`

**替换PolarizationAttentionModule**:
```python
from src.models.polar_guidance import PolarGuidanceModule

class DualStemEncoder(nn.Module):
    def __init__(self, output_stride: int = 8):
        super().__init__()
        # ... 其他代码 ...

        # ✅ 使用新的物理指导模块
        self.polar_guidance = PolarGuidanceModule(
            intensity_channels=256,
            polar_channels=64
        )

    def forward(self, stokes: torch.Tensor):
        # ... 前面的代码 ...

        # 使用物理指导融合
        gated_feat, suppress_mask = self.polar_guidance(
            shared_feat, polar_feat
        )

        return gated_feat, suppress_mask
```

---

## 📋 验证清单

修复完成后，运行以下测试验证:

```bash
# 1. 测试数值稳定性
python diagnose_nan.py

# 2. 测试完整管道
python test_pipeline.py

# 3. 测试训练流程
python test_training.py

# 4. 运行一个epoch验证
python scripts/train.py --epochs 1 --batch_size 2
```

---

## 🎯 预期效果

修复后应该看到:

1. ✅ **无NaN损失** - Circle Loss不再溢出
2. ✅ **物理意义保留** - S1/S2的符号和绝对值有意义
3. ✅ **训练稳定** - 无SVD失败导致的震荡
4. ✅ **热图有效** - 能正确识别反光和暗光纹理

---

## 📞 问题排查

如果修复后仍有问题:

1. **Loss仍然NaN**: 检查gamma是否降低到80以下
2. **物理违规警告过多**: 检查数据集质量,可能需要更严格的过滤
3. **训练不收敛**: 检查polar_scale是否合适(建议1.0-10.0范围)

---

**最后更新**: 基于Gemini完整审查报告
**状态**: 待实施
