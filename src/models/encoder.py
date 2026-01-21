"""
双Stem编码器 - 解决S0和S1/S2物理含义不同的问题
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class DualStemEncoder(nn.Module):
    """
    关键修正:
    1. S0(光强)和S1/S2(偏振)使用不同的Stem
    2. 使用HRNet-style保持高分辨率
    3. 偏振流生成空间注意力掩膜
    """

    def __init__(self, output_stride: int = 8):
        super().__init__()

        # Stem 1: 处理S0 (光强/纹理)
        self.intensity_stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # Stem 2: 处理S1/S2 (偏振/材质) - 不使用归一化以保护物理符号
        # 根据 FRAMEWORK.md: 禁止使用 InstanceNorm (会破坏零交叉信号)
        self.polar_stem = nn.Sequential(
            nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(inplace=True),
        )

        # 共享的特征提取backbone (使用Dilated Conv保持stride=8)
        self.shared_backbone = self._make_dilated_resnet_blocks(
            in_channels=128,  # 64 + 64
            output_stride=output_stride
        )

        # 并行门控模块（轻量级）
        self.parallel_gating = ParallelGatingModule(channels=256)

    def _make_dilated_resnet_blocks(self, in_channels: int, output_stride: int) -> nn.Sequential:
        """
        使用空洞卷积保持输出stride=8
        避免ResNet原始的stride=32导致分辨率损失
        """
        layers = [
            nn.Conv2d(in_channels, 128, 3, stride=2, padding=1),  # stride=4
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),  # stride=8
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        ]
        return nn.Sequential(*layers)

    def forward(self, stokes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        输入: (B, 9, H, W) Stokes向量
        输出:
            - features: (B, 256, H/8, W/8) 融合特征
            - suppress_mask: (B, 1, H/8, W/8) 抑制掩膜
        """
        # 分离S0和S1/S2
        S0 = stokes[:, 0:3, :, :]   # 光强
        S12 = stokes[:, 3:9, :, :]  # 偏振

        # 双Stem处理
        intensity_feat = self.intensity_stem(S0)  # (B, 64, H/2, W/2)
        polar_feat = self.polar_stem(S12)        # (B, 64, H/2, W/2)

        # 拼接后送入共享backbone
        concat_feat = torch.cat([intensity_feat, polar_feat], dim=1)
        shared_feat = self.shared_backbone(concat_feat)  # (B, 256, H/8, W/8)

        # 并行门控生成抑制掩膜 (传递原始 stokes 用于 SNR 门控)
        gated_feat, suppress_mask = self.parallel_gating(
            shared_feat, polar_feat, stokes
        )

        return gated_feat, suppress_mask


class ParallelGatingModule(nn.Module):
    """
    轻量级并行门控 - 替代复杂的 CrossAttention
    直接从偏振特征预测增强掩膜，从强度特征预测抑制掩膜
    """

    def __init__(self, channels: int):
        super().__init__()

        # 抑制掩膜预测器 (从偏振特征，检测高DoLP区域)
        self.suppress_predictor = nn.Sequential(
            nn.Conv2d(64, 1, kernel_size=1),  # 简单1x1卷积
            nn.Sigmoid()
        )

        # 增强掩膜预测器 (从偏振特征，检测暗光边缘)
        self.enhance_predictor = nn.Sequential(
            nn.Conv2d(64, 1, kernel_size=1),  # 简单1x1卷积
            nn.Sigmoid()
        )

        # 偏振特征对齐层 (64 -> 256 通道)
        self.polar_align = nn.Conv2d(64, 256, kernel_size=1)

    def forward(self, intensity_feat: torch.Tensor, polar_feat: torch.Tensor, stokes_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        并行生成双重掩膜并应用门控

        Args:
            intensity_feat: (B, 256, H/8, W/8) 强度流特征
            polar_feat: (B, 64, H/2, W/2) 偏振流特征
            stokes_raw: (B, 9, H, W) 原始 Stokes 输入 (用于 SNR 门控)

        Returns:
            gated_feat: (B, 256, H/8, W/8) 门控后特征
            suppress_mask: (B, 1, H/8, W/8) 抑制掩膜
        """
        # 从偏振特征预测抑制掩膜
        suppress_raw = self.suppress_predictor(polar_feat)  # (B, 1, H/2, W/2)

        # 上采样到特征图分辨率
        suppress_mask = F.interpolate(
            suppress_raw,
            size=intensity_feat.shape[2:],
            mode='nearest'
        )  # (B, 1, H/8, W/8)

        # 从偏振特征预测增强掩膜
        enhance_raw = self.enhance_predictor(polar_feat)  # (B, 1, H/2, W/2)

        # SNR 门控 (FRAMEWORK.md 3.1.B 要求)
        with torch.no_grad():
            # 计算 S0 平均强度 (Channel 0-2)
            s0_mag = stokes_raw[:, 0:3, :, :].mean(dim=1, keepdim=True)
            # 生成 SNR 门控: S0 < 5/255 时切断增强流
            snr_gate = (s0_mag >= (5.0 / 255.0)).float()
            # 下采样到特征图尺寸
            snr_gate_down = F.interpolate(
                snr_gate,
                size=enhance_raw.shape[2:],
                mode='nearest'
            )

        # 应用 SNR 门控
        enhance_gated = enhance_raw * snr_gate_down
        enhance_mask = F.interpolate(
            enhance_gated,
            size=intensity_feat.shape[2:],
            mode='nearest'
        )  # (B, 1, H/8, W/8)

        # 对齐偏振特征到强度特征的分辨率和通道数
        # 下采样到 H/8, W/8
        polar_feat_down = F.interpolate(
            polar_feat,
            size=intensity_feat.shape[2:],
            mode='bilinear',
            align_corners=False
        )  # (B, 64, H/8, W/8)

        # 通道对齐：64 -> 256 (使用可学习的 1x1 卷积)
        polar_feat_aligned = self.polar_align(polar_feat_down)  # (B, 256, H/8, W/8)

        # 完整的并行门控融合: F_fused = F_int * (1 - M_supp) + F_pol * M_enh
        gated_feat = intensity_feat * (1.0 - suppress_mask) + polar_feat_aligned * enhance_mask

        return gated_feat, suppress_mask
