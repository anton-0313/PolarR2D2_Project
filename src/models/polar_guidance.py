"""
物理指导模块 - 基于Gemini审查的重构方案
替代原有的PolarizationAttentionModule
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class PolarGuidanceModule(nn.Module):
    """
    物理指导模块 - 生成抑制和增强掩膜

    核心思想:
    1. 抑制掩膜: 检测高DoLP区域(反光/水面) - "一票否决"
    2. 增强掩膜: 检测偏振边缘(暗光中的纹理) - "雪中送炭"
    3. 融合公式: F_fused = F_int * (1 - M_suppress) + F_pol * M_enhance
    """

    def __init__(self, intensity_channels: int = 256, polar_channels: int = 64):
        super().__init__()

        # 抑制掩膜预测器: 检测高DoLP区域(反光/水面)
        self.suppress_predictor = nn.Sequential(
            nn.Conv2d(polar_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid()  # 输出[0,1]: 0=稳定, 1=不稳定
        )

        # 增强掩膜预测器: 检测偏振边缘(暗光纹理)
        self.enhance_predictor = nn.Sequential(
            nn.Conv2d(polar_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid()  # 输出[0,1]: 0=无增强, 1=强增强
        )

        # 偏振特征对齐层(如果需要通道数匹配)
        if polar_channels != intensity_channels:
            self.polar_align = nn.Conv2d(polar_channels, intensity_channels, kernel_size=1)
        else:
            self.polar_align = nn.Identity()

    def forward(
        self,
        intensity_feat: torch.Tensor,
        polar_feat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            intensity_feat: (B, C_int, H_target, W_target) 光强特征
            polar_feat: (B, C_pol, H_source, W_source) 偏振特征

        Returns:
            fused_feat: (B, C_int, H_target, W_target) 融合特征
            suppress_mask: (B, 1, H_target, W_target) 抑制掩膜
        """
        # 生成抑制掩膜(高DoLP=坏)
        M_suppress = self.suppress_predictor(polar_feat)  # (B, 1, H_source, W_source)

        # 生成增强掩膜(偏振边缘=好)
        M_enhance = self.enhance_predictor(polar_feat)  # (B, 1, H_source, W_source)

        # 对齐偏振特征通道数
        polar_feat_aligned = self.polar_align(polar_feat)

        # 分辨率对齐: 使用MaxPool保留峰值信号
        target_size = intensity_feat.shape[2:]
        source_size = polar_feat.shape[2:]

        if source_size != target_size:
            # 计算下采样因子
            pool_h = source_size[0] // target_size[0]
            pool_w = source_size[1] // target_size[1]

            if pool_h > 1 or pool_w > 1:
                # 使用MaxPool保留峰值(反光点不会被模糊)
                M_suppress = F.max_pool2d(M_suppress, kernel_size=(pool_h, pool_w),
                                         stride=(pool_h, pool_w))
                M_enhance = F.max_pool2d(M_enhance, kernel_size=(pool_h, pool_w),
                                        stride=(pool_h, pool_w))
                polar_feat_aligned = F.max_pool2d(polar_feat_aligned,
                                                  kernel_size=(pool_h, pool_w),
                                                  stride=(pool_h, pool_w))
            else:
                # 上采样情况(不太可能,但保险起见)
                # 根据 GEMINI_REPLY.md: 禁止 bilinear，使用 nearest 保持锐度
                M_suppress = F.interpolate(M_suppress, size=target_size,
                                          mode='nearest')
                M_enhance = F.interpolate(M_enhance, size=target_size,
                                         mode='nearest')
                polar_feat_aligned = F.interpolate(polar_feat_aligned, size=target_size,
                                                   mode='nearest')

        # 形状断言
        assert M_suppress.shape[2:] == target_size, \
            f"Suppress mask shape mismatch: {M_suppress.shape} vs {target_size}"
        assert M_enhance.shape[2:] == target_size, \
            f"Enhance mask shape mismatch: {M_enhance.shape} vs {target_size}"

        # 物理指导融合公式
        # 1. 抑制反光: intensity * (1 - suppress)
        # 2. 增强暗光纹理: polar * enhance
        fused_feat = intensity_feat * (1.0 - M_suppress) + polar_feat_aligned * M_enhance

        return fused_feat, M_suppress
