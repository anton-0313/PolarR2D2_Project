"""
PolarR2D2V2 系统 - 支持直接 Stokes 输入
用于 SPD 数据集 (已预计算 Stokes 向量)
"""
import torch
import torch.nn as nn
from typing import Dict

from src.models.encoder import DualStemEncoder
from src.models.fusion import TripleHeadDecoder


class PolarR2D2V2Direct(nn.Module):
    """
    PolarR2D2V2 直接 Stokes 输入版本
    适用于已预计算 Stokes 向量的数据集 (如 SPD)
    """

    def __init__(
        self,
        output_stride: int = 8,
        descriptor_dim: int = 256,
        polar_scale: float = 1.0
    ):
        super().__init__()

        # S1/S2 可学习缩放 (保护物理零交叉)
        # 根据 FRAMEWORK.md: 禁止使用 InstanceNorm centering
        self.polar_scale = nn.Parameter(
            torch.tensor(polar_scale),
            requires_grad=True
        )

        # 双Stem编码器
        self.encoder = DualStemEncoder(output_stride=output_stride)

        # 三头解码器
        self.decoder = TripleHeadDecoder(
            in_channels=256,
            descriptor_dim=descriptor_dim
        )

    def forward(self, stokes: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        输入:
        - stokes: (B, 9, H, W) 预计算的 Stokes 向量
                  [S0_R, S0_G, S0_B, S1_R, S1_G, S1_B, S2_R, S2_G, S2_B]

        输出:
        - detection: (B, 1, H/8, W/8)
        - reliability: (B, 1, H/8, W/8)
        - descriptors: (B, 256, H/8, W/8)
        - final_score: (B, 1, H/8, W/8)
        - semantic_mask: (B, 1, H/8, W/8)
        """
        # 对 S1/S2 应用可学习缩放 (不减均值)
        S0 = stokes[:, 0:3, :, :]
        S12 = stokes[:, 3:9, :, :] * self.polar_scale
        stokes = torch.cat([S0, S12], dim=1)

        # 编码 -> 特征 + 抑制掩膜
        features, suppress_mask = self.encoder(stokes)

        # 解码 -> 多头输出
        outputs = self.decoder(features, suppress_mask)

        # 添加 Stokes 向量用于可视化
        outputs['stokes'] = stokes

        return outputs

    def set_epoch(self, epoch: int) -> None:
        """训练时更新 epoch (用于 warm-up 融合策略)"""
        self.decoder.set_epoch(epoch)
