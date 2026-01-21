# 数据预处理状态报告

## 任务概述
将 4 张偏振图像转换为 Stokes 向量，用于 Polar-R2D2-v2 模型训练。

---

## 数据集信息

**输入数据**:
- 位置: `D:\1_MuchData_New\trichromatic\denoised\`
- 格式: `.npy` 文件
- 形状: `(1900, 2100, 4, 3)` - 4 张偏振图像 × RGB
- 文件数: 2,022 个
- 总大小: ~380 GB

**输出数据**:
- 位置: `D:\1_MuchData_New\trichromatic\stokes_processed\`
- 格式: `.npy` 文件
- 形状: `(9, 1900, 2100)` - Stokes 向量
- 通道顺序: `[S0_R, S0_G, S0_B, S1_R, S1_G, S1_B, S2_R, S2_G, S2_B]`
- 数据类型: `float32`

---

## Stokes 向量计算公式

```python
# 从 4 张偏振图像计算 Stokes 参数
I0, I45, I90, I135 = images[:, :, 0, :], images[:, :, 1, :], images[:, :, 2, :], images[:, :, 3, :]

S0 = (I0 + I45 + I90 + I135) / 2.0  # 总光强
S1 = I0 - I90                        # 水平/垂直偏振差
S2 = I45 - I135                      # 对角偏振差
```

**物理意义**:
- **S0**: 总光强，与偏振无关
- **S1**: 水平偏振 - 垂直偏振（水面反光特征）
- **S2**: 45° 偏振 - 135° 偏振

---

## 处理状态

**当前进度**:
- 启动时间: 2026-01-21 10:35
- 处理速度: ~10 秒/文件
- 预计总时间: ~5.5 小时
- 预计完成时间: 2026-01-21 16:05

**监控命令**:
```bash
# 快速检查进度
bash scripts/check_progress.sh

# 实时监控（每 30 秒更新）
bash scripts/monitor_progress.sh

# 查看处理日志
tail -f /tmp/stokes_preprocess.log
```

**进程信息**:
```bash
# 查看进程
ps aux | grep preprocess_stokes.py

# 如需停止
pkill -f preprocess_stokes.py
```

---

## 数据验证

**格式验证**:
```python
import numpy as np

stokes = np.load('stokes_processed/0000.npy')
print(f"Shape: {stokes.shape}")        # (9, 1900, 2100) ✅
print(f"Dtype: {stokes.dtype}")        # float32 ✅
print(f"S0 range: {stokes[0:3].min():.2f} ~ {stokes[0:3].max():.2f}")
print(f"S1 range: {stokes[3:6].min():.2f} ~ {stokes[3:6].max():.2f}")
print(f"S2 range: {stokes[6:9].min():.2f} ~ {stokes[6:9].max():.2f}")
```

**物理一致性检查**:
- S0 应为正值（光强）
- S1, S2 可为正负值（偏振差）
- |S1|, |S2| 应小于 S0（物理约束）

---

## 后续步骤

处理完成后，您可以：

1. **训练模型**:
   ```bash
   python scripts/train.py \
       --data_root /mnt/d/1_MuchData_New/trichromatic/stokes_processed \
       --batch_size 4 \
       --epochs 100
   ```

2. **数据增强验证**:
   - 验证 SE(2) 仿射变换
   - 验证 Stokes 旋转等变性

3. **可视化检查**:
   - 使用 `inspect_physics.py` 检查物理热图
   - 验证抑制掩膜和增强掩膜

---

## 故障排除

**如果处理中断**:
- 脚本支持断点续传，重新运行即可跳过已处理文件
- 已处理的文件不会被重复处理

**如果格式错误**:
- 删除输出目录: `find /mnt/d/.../stokes_processed -name "*.npy" -delete`
- 重新运行预处理脚本

**如果速度太慢**:
- 当前速度 ~10 秒/文件是正常的（大文件 + 跨盘读写）
- 可以考虑使用更快的存储设备

---

**最后更新**: 2026-01-21 10:36
**状态**: 🔄 处理中
