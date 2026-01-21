# Gemini审查 - 最终修复方案 (v2.0)

基于Gemini的两轮犀利审查，本文档提供**经过双重验证**的完整修复方案。

---

## 🚨 修复1: SVD失败处理 (完整调用链)

### 文件: `scripts/train.py`

**修复compute_homography_dlt**:
```python
def compute_homography_dlt(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """
    使用DLT算法计算单应性矩阵 (带双重数值安全检查)

    Returns:
        H: (B, 3, 3) 单应性矩阵，如果失败返回None
    """
    B = src.shape[0]
    device = src.device

    # 构建A矩阵
    A = torch.zeros(B, 8, 9, device=device)
    for i in range(4):
        x, y = src[:, i, 0], src[:, i, 1]
        u, v = dst[:, i, 0], dst[:, i, 1]

        A[:, 2*i, 0] = -x
        A[:, 2*i, 1] = -y
        A[:, 2*i, 2] = -1
        A[:, 2*i, 6] = x * u
        A[:, 2*i, 7] = y * u
        A[:, 2*i, 8] = u

        A[:, 2*i+1, 3] = -x
        A[:, 2*i+1, 4] = -y
        A[:, 2*i+1, 5] = -1
        A[:, 2*i+1, 6] = x * v
        A[:, 2*i+1, 7] = y * v
        A[:, 2*i+1, 8] = v

    # ✅ 第一重保险: 捕获异常
    try:
        _, _, V = torch.linalg.svd(A)
        H = V[:, -1, :].reshape(B, 3, 3)

        # 归一化 (添加epsilon防止除零)
        denominator = H[:, 2:3, 2:3]
        if torch.abs(denominator).min() < 1e-6:
            print("⚠️ 单应性矩阵分母过小")
            return None

        H = H / (denominator + 1e-8)

    except RuntimeError as e:
        print(f"⚠️ SVD失败: {e}")
        return None

    # ✅ 第二重保险: 检查数值有效性
    if torch.isnan(H).any():
        print("⚠️ 单应性矩阵包含NaN")
        return None

    if torch.isinf(H).any():
        print("⚠️ 单应性矩阵包含Inf")
        return None

    return H
```

**修复get_normalized_homography**:
```python
def get_normalized_homography(B: int, device: torch.device, max_perturb: float = 0.2):
    """
    生成归一化坐标系下的单应性矩阵

    Returns:
        H_norm: (B, 3, 3) 或 None (如果生成失败)
    """
    src_points = torch.tensor([
        [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]
    ], dtype=torch.float32, device=device).unsqueeze(0).repeat(B, 1, 1)

    noise = torch.rand(B, 4, 2, device=device) * 2 * max_perturb - max_perturb
    dst_points = src_points + noise

    H_norm = compute_homography_dlt(src_points, dst_points)

    # ✅ 透传None
    if H_norm is None:
        return None

    return H_norm
```

**修复train_epoch**:
```python
def train_epoch(...):
    model.train()
    model.set_epoch(epoch)

    total_loss = 0.0
    metrics_sum = {'loss_desc': 0.0, 'loss_det': 0.0, 'loss_phy': 0.0}
    valid_batches = 0  # ✅ 统计有效batch数

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch_idx, batch in enumerate(pbar):
        stokes1 = batch['stokes'].to(device)
        B, _, H, W = stokes1.shape

        # 生成归一化单应性矩阵
        H_norm = get_normalized_homography(B, device, max_perturb=0.2)

        # ✅ 检查是否失败
        if H_norm is None:
            print(f"⚠️ Batch {batch_idx}: 单应性生成失败,跳过")
            continue

        # 生成有效区域掩膜
        ones_mask = torch.ones(B, 1, H, W, device=device)
        warped_mask = warp_image_with_normalized_homography(ones_mask, H_norm)

        # 变换图像
        stokes2 = warp_image_with_normalized_homography(stokes1, H_norm)

        # 前向传播
        out1 = model({'stokes': stokes1})
        out2 = model({'stokes': stokes2})

        # 计算损失
        loss, loss_dict = criterion(out1, out2, H_norm, valid_mask=warped_mask)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # 统计
        total_loss += loss.item()
        for key in metrics_sum:
            metrics_sum[key] += loss_dict[key]
        valid_batches += 1

        # 更新进度条
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'valid': f"{valid_batches}/{batch_idx+1}"
        })

    # ✅ 使用有效batch数计算平均
    if valid_batches == 0:
        print("⚠️ 警告: 本epoch没有有效batch!")
        return {'total_loss': 0.0, 'loss_desc': 0.0, 'loss_det': 0.0, 'loss_phy': 0.0}

    avg_metrics = {
        'total_loss': total_loss / valid_batches,
        'loss_desc': metrics_sum['loss_desc'] / valid_batches,
        'loss_det': metrics_sum['loss_det'] / valid_batches,
        'loss_phy': metrics_sum['loss_phy'] / valid_batches
    }

    return avg_metrics
```

---

## 🚨 修复2: 移除InstanceNorm + 可学习缩放

### 文件: `src/data/stokes_preprocessor.py`

```python
class StokesPreprocessor(nn.Module):
    """
    Stokes向量预处理 - 物理合规版本
    """

    def __init__(self, polar_scale: float = 10.0, learnable_scale: bool = True):
        super().__init__()

        # ✅ 完全移除InstanceNorm
        self.use_instance_norm = False

        # ✅ 可学习的缩放因子
        if learnable_scale:
            self.polar_scale = nn.Parameter(torch.tensor(polar_scale))
        else:
            self.register_buffer('polar_scale', torch.tensor(polar_scale))

    def normalize_stokes(self, stokes: torch.Tensor) -> torch.Tensor:
        """
        归一化预计算的Stokes向量 (Passthrough模式)
        """
        S0 = stokes[:, 0:3, :, :]
        S12 = stokes[:, 3:9, :, :]

        # ✅ 使用可学习的固定缩放 (不减均值)
        S12 = S12 * self.polar_scale

        return torch.cat([S0, S12], dim=1)

    def forward(self, raw_images=None, stokes=None):
        if stokes is not None:
            return self.normalize_stokes(stokes)

        # 原始模式
        I0 = raw_images['I0'].float()
        I45 = raw_images['I45'].float()
        I90 = raw_images['I90'].float()
        I135 = raw_images['I135'].float()

        S0, S1, S2 = self.compute_stokes_from_raw(I0, I45, I90, I135)

        # 归一化
        if S0.max() > 1.0:
            S0_norm = S0 / 255.0
            S1_norm = S1 / 255.0
            S2_norm = S2 / 255.0
        else:
            S0_norm = S0
            S1_norm = S1
            S2_norm = S2

        S12 = torch.cat([S1_norm, S2_norm], dim=1)

        # ✅ 应用可学习缩放
        S12 = S12 * self.polar_scale

        stokes = torch.cat([S0_norm, S12], dim=1)
        return stokes
```

---

## 🚨 修复3: PolarGuidanceModule + 初始化

### 文件: `src/models/polar_guidance.py`

```python
class PolarGuidanceModule(nn.Module):
    """
    物理指导模块 - 带正确初始化
    """

    def __init__(self, intensity_channels: int = 256, polar_channels: int = 64):
        super().__init__()

        # 抑制掩膜预测器
        self.suppress_predictor = nn.Sequential(
            nn.Conv2d(polar_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # 增强掩膜预测器
        self.enhance_predictor = nn.Sequential(
            nn.Conv2d(polar_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # 偏振特征对齐
        if polar_channels != intensity_channels:
            self.polar_align = nn.Conv2d(polar_channels, intensity_channels, kernel_size=1)
        else:
            self.polar_align = nn.Identity()

        # ✅ 关键初始化: 默认不抑制/不增强
        self._init_weights()

    def _init_weights(self):
        """
        初始化权重 - 防止冷启动问题
        """
        # 抑制掩膜: 初始输出接近0 (不抑制)
        # Sigmoid(-3) ≈ 0.047
        nn.init.constant_(self.suppress_predictor[-2].bias, -3.0)

        # 增强掩膜: 初始输出接近0 (不增强)
        nn.init.constant_(self.enhance_predictor[-2].bias, -3.0)

        print("✓ PolarGuidanceModule初始化: 默认不抑制/不增强")

    def forward(self, intensity_feat, polar_feat):
        # 生成掩膜
        M_suppress = self.suppress_predictor(polar_feat)
        M_enhance = self.enhance_predictor(polar_feat)

        # 对齐
        polar_feat_aligned = self.polar_align(polar_feat)

        # 分辨率对齐 (使用MaxPool)
        target_size = intensity_feat.shape[2:]
        source_size = polar_feat.shape[2:]

        if source_size != target_size:
            pool_h = source_size[0] // target_size[0]
            pool_w = source_size[1] // target_size[1]

            if pool_h > 1 or pool_w > 1:
                # ✅ 使用MaxPool保留峰值
                M_suppress = F.max_pool2d(M_suppress, (pool_h, pool_w), (pool_h, pool_w))
                M_enhance = F.max_pool2d(M_enhance, (pool_h, pool_w), (pool_h, pool_w))
                polar_feat_aligned = F.max_pool2d(polar_feat_aligned, (pool_h, pool_w), (pool_h, pool_w))

        # 物理指导融合
        fused_feat = intensity_feat * (1.0 - M_suppress) + polar_feat_aligned * M_enhance

        return fused_feat, M_suppress
```

---

## 🚨 修复4: Circle Loss裁剪

### 文件: `src/losses/polar_losses.py`

```python
class CircleLoss(nn.Module):
    def __init__(self, m: float = 0.25, gamma: float = 256.0):
        super().__init__()
        self.m = m
        self.gamma = gamma

    def forward(self, sp: torch.Tensor, sn: torch.Tensor) -> torch.Tensor:
        alpha_p = torch.clamp_min(1.0 + self.m - sp.detach(), min=0.0)
        alpha_n = torch.clamp_min(sn.detach() + self.m, min=0.0)

        logit_p = -self.gamma * alpha_p * (sp - 1.0 + self.m)
        logit_n = self.gamma * alpha_n * (sn - self.m)

        # ✅ 强制裁剪防止溢出
        logit_p = torch.clamp(logit_p, max=80.0)
        logit_n = torch.clamp(logit_n, max=80.0)

        loss = torch.log1p(
            torch.sum(torch.exp(logit_n), dim=-1) * torch.exp(logit_p)
        )

        return loss.mean()
```

---

## 🚨 修复5: 归一化逻辑基于dtype

### 文件: `src/data/dataset.py`

```python
def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
    file_path = self.file_list[idx]

    # 加载 (H, W, 4, 3)
    data = np.load(str(file_path))

    # 提取S0, S1, S2
    S0 = data[:, :, 0, :]
    S1 = data[:, :, 1, :]
    S2 = data[:, :, 2, :]

    # 转换为 (C, H, W)
    S0 = torch.from_numpy(S0).permute(2, 0, 1).float()
    S1 = torch.from_numpy(S1).permute(2, 0, 1).float()
    S2 = torch.from_numpy(S2).permute(2, 0, 1).float()

    # ✅ 基于dtype判断归一化策略
    if data.dtype == np.uint8:
        scale = 1.0 / 255.0
    elif data.dtype in [np.float32, np.float64]:
        # 检查数值范围
        if data.max() > 1.0:
            scale = 1.0 / 255.0  # 可能是0-255的float
        else:
            scale = 1.0  # 已归一化
    else:
        raise ValueError(f"不支持的数据类型: {data.dtype}")

    S0 = S0 * scale
    S1 = S1 * scale
    S2 = S2 * scale

    # ✅ 物理约束检查
    dolp = torch.sqrt(S1**2 + S2**2)
    violation = dolp > (S0 + 1e-6)

    if violation.any():
        # 强制裁剪到物理合法范围
        scale_factor = S0 / (dolp + 1e-8)
        scale_factor = torch.clamp(scale_factor, max=1.0)
        S1 = S1 * scale_factor
        S2 = S2 * scale_factor

    # 拼接
    stokes = torch.cat([S0, S1, S2], dim=0)

    # Resize
    if stokes.shape[1] != self.img_size or stokes.shape[2] != self.img_size:
        stokes = torch.nn.functional.interpolate(
            stokes.unsqueeze(0),
            size=(self.img_size, self.img_size),
            mode='bilinear',
            align_corners=False
        ).squeeze(0)

    return {'stokes': stokes, 'path': str(file_path)}
```

---

## ✅ 验证清单

修复完成后，运行以下测试:

```bash
# 1. 测试SVD失败处理
python -c "
from scripts.train import get_normalized_homography
import torch
H = get_normalized_homography(2, torch.device('cpu'), max_perturb=0.2)
print('SVD测试:', 'Pass' if H is not None else 'Fail')
"

# 2. 测试完整管道
python test_pipeline.py

# 3. 测试训练一个epoch
python scripts/train.py --epochs 1 --batch_size 2
```

---

## 📊 Gemini评分

- **第一版指南**: 80分
- **第二版指南**: 95分

扣掉的5分是因为还需要在实际训练中验证polar_scale的学习效果。

---

**最后更新**: 基于Gemini两轮审查
**状态**: 可直接实施
