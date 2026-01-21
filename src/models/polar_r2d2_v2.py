"""
Polar-R2D2-v2 主系统 - 物理合规架构
"""
import torch
import torch.nn as nn
from typing import Dict, Union

from src.data.stokes_preprocessor import StokesPreprocessor
from src.models.encoder import DualStemEncoder
from src.models.fusion import TripleHeadDecoder


class PolarR2D2V2(nn.Module):
    """
    完整的偏振特征检测系统
    支持两种输入模式:
    1. 原始偏振图像 (I0, I45, I90, I135)
    2. 预计算Stokes向量 (batch['stokes'])
    """

    def __init__(
        self,
        output_stride: int = 8,
        descriptor_dim: int = 256,
        polar_scale: float = 1.0
    ):
        super().__init__()

        # 数据预处理
        self.preprocessor = StokesPreprocessor(polar_scale=polar_scale)

        # 双Stem编码器
        self.encoder = DualStemEncoder(output_stride=output_stride)

        # 三头解码器
        self.decoder = TripleHeadDecoder(
            in_channels=256,
            descriptor_dim=descriptor_dim
        )

    def forward(self, batch: Union[Dict[str, torch.Tensor], torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        输入 (二选一):
        1. batch: Dict with key 'stokes' -> (B, 9, H, W) 预计算Stokes
        2. batch: Dict with keys ['I0', 'I45', 'I90', 'I135'] -> 原始图像

        输出:
        - detection: (B, 1, H/8, W/8)
        - reliability: (B, 1, H/8, W/8)
        - descriptors: (B, 256, H/8, W/8)
        - final_score: (B, 1, H/8, W/8)
        - semantic_mask: (B, 1, H/8, W/8)
        - stokes: (B, 9, H, W) 用于可视化
        """
        # 检查输入模式
        if 'stokes' in batch:
            # Passthrough模式: 使用预计算的Stokes
            stokes = self.preprocessor(stokes=batch['stokes'])
        else:
            # 原始模式: 从四角度图像计算Stokes
            stokes = self.preprocessor(raw_images=batch)

        # Step 2: 编码 -> 特征 + 抑制掩膜
        features, suppress_mask = self.encoder(stokes)  # (B, 256, H/8, W/8), (B, 1, H/8, W/8)

        # Step 3: 解码 -> 多头输出
        outputs = self.decoder(features, suppress_mask)

        # 添加Stokes向量用于可视化
        outputs['stokes'] = stokes

        return outputs

    def set_epoch(self, epoch: int) -> None:
        """训练时更新epoch (用于warm-up融合策略)"""
        self.decoder.set_epoch(epoch)
# Reviewed by Claude
