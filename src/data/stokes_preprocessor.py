"""
Stokes向量预处理 - 工程化防坑版
解决归一化陷阱问题
"""
import torch
import torch.nn as nn
from typing import Dict, Tuple


class StokesPreprocessor(nn.Module):
    """
    关键修正:
    1. 通道独立归一化 (S0 vs S1/S2分开处理)
    2. 使用可学习缩放替代 InstanceNorm (保护物理零交叉)
    3. 在线计算避免I/O瓶颈
    """

    def __init__(self, polar_scale: float = 1.0):
        super().__init__()

        # S1/S2 可学习缩放 (保护物理零交叉)
        # 根据 FRAMEWORK.md: 禁止使用 InstanceNorm centering
        self.polar_scale = nn.Parameter(
            torch.tensor(polar_scale),
            requires_grad=True
        )

    def compute_stokes_from_raw(
        self,
        I0: torch.Tensor,
        I45: torch.Tensor,
        I90: torch.Tensor,
        I135: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        从原始偏振角度图像计算Stokes向量
        输入: (B, 3, H, W) 四张图
        输出: S0, S1, S2 各 (B, 3, H, W)
        """
        S0 = (I0 + I45 + I90 + I135) / 2.0  # 总光强
        S1 = I0 - I90                        # 水平-垂直偏振差
        S2 = I45 - I135                      # 45度偏振差
        return S0, S1, S2

    def normalize_stokes(self, stokes: torch.Tensor) -> torch.Tensor:
        """
        归一化预计算的Stokes向量 (Passthrough模式)
        输入: (B, 9, H, W) 预计算的Stokes向量
        输出: (B, 9, H, W) 归一化后的Stokes向量
        """
        S0 = stokes[:, 0:3, :, :]
        S12 = stokes[:, 3:9, :, :] * self.polar_scale  # 仅缩放，不减均值

        return torch.cat([S0, S12], dim=1)

    def forward(self, raw_images: Dict[str, torch.Tensor] = None, stokes: torch.Tensor = None) -> torch.Tensor:
        """
        输入 (二选一):
        1. raw_images: dict with keys ['I0', 'I45', 'I90', 'I135']
                       每个shape: (B, 3, H, W)
        2. stokes: (B, 9, H, W) 预计算的Stokes向量

        输出: (B, 9, H, W) 归一化后的Stokes向量
        """
        # Passthrough模式: 直接归一化预计算的Stokes
        if stokes is not None:
            return self.normalize_stokes(stokes)

        # 原始模式: 从四角度图像计算Stokes
        I0 = raw_images['I0'].float()
        I45 = raw_images['I45'].float()
        I90 = raw_images['I90'].float()
        I135 = raw_images['I135'].float()

        # 计算Stokes向量
        S0, S1, S2 = self.compute_stokes_from_raw(I0, I45, I90, I135)

        # 自动检测输入范围并归一化到[0,1]或[-1,1]
        if S0.max() > 1.0:
            S0_norm = S0 / 255.0
            S1_norm = S1 / 255.0
            S2_norm = S2 / 255.0
        else:
            S0_norm = S0
            S1_norm = S1
            S2_norm = S2

        S12 = torch.cat([S1_norm, S2_norm], dim=1)  # (B, 6, H, W)

        # 应用可学习缩放 (不减均值)
        S12 = S12 * self.polar_scale

        # 拼接: [S0_R, S0_G, S0_B, S1_R, S1_G, S1_B, S2_R, S2_G, S2_B]
        stokes = torch.cat([S0_norm, S12], dim=1)  # (B, 9, H, W)

        return stokes

    def visualize_channels(self, stokes: torch.Tensor) -> Dict[str, float]:
        """
        调试工具: 可视化各通道的统计分布
        确认S1/S2是否包含有效纹理
        """
        S0 = stokes[:, 0:3, :, :]
        S1 = stokes[:, 3:6, :, :]
        S2 = stokes[:, 6:9, :, :]

        return {
            'S0_mean': S0.mean().item(),
            'S0_std': S0.std().item(),
            'S1_mean': S1.mean().item(),
            'S1_std': S1.std().item(),
            'S2_mean': S2.mean().item(),
            'S2_std': S2.std().item(),
        }
