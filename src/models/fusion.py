"""
残差门控融合 - 防止梯度消失
"""
import torch
import torch.nn as nn
from typing import Dict


class ResidualGatingFusion(nn.Module):
    """
    关键修正:
    1. 添加残差连接,防止M_sem完全掐断梯度
    2. Warm-up策略,训练初期不启用语义抑制
    3. 可学习的alpha/beta参数
    """

    def __init__(self, warmup_epochs: int = 10):
        super().__init__()

        # 可学习的融合权重
        self.alpha = nn.Parameter(torch.tensor(0.8))  # 语义抑制强度
        self.beta = nn.Parameter(torch.tensor(0.2))   # 残差保底强度

        # Warm-up控制
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0

    def forward(self, H: torch.Tensor, R: torch.Tensor, M_sem: torch.Tensor) -> torch.Tensor:
        """
        修正后的融合公式:
        Score = H · R · (1 - α·M_sem) + β·H

        参数:
        - H: (B, 1, H/8, W/8) 检测头输出
        - R: (B, 1, H/8, W/8) 可靠性头输出
        - M_sem: (B, 1, H/8, W/8) 语义掩膜 (水面/天空=1)

        返回:
        - score: (B, 1, H/8, W/8) 最终得分
        """
        # 形状断言
        assert H.shape == R.shape == M_sem.shape, \
            f"Shape mismatch: H {H.shape}, R {R.shape}, M_sem {M_sem.shape}"

        # Warm-up: 训练初期不启用语义抑制
        if self.current_epoch < self.warmup_epochs:
            effective_alpha = 0.0
        else:
            effective_alpha = torch.clamp(self.alpha, 0.0, 1.0)

        # 残差门控融合
        gated_term = H * R * (1.0 - effective_alpha * M_sem)
        residual_term = self.beta * H

        score = gated_term + residual_term

        return score

    def set_epoch(self, epoch: int) -> None:
        """训练脚本调用,更新当前epoch"""
        self.current_epoch = epoch


class TripleHeadDecoder(nn.Module):
    """
    三头解码器 + 残差门控融合
    """

    def __init__(self, in_channels: int = 256, descriptor_dim: int = 256):
        super().__init__()

        # 检测头 (几何显著性)
        self.detection_head = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 1, 1),
            nn.Sigmoid()
        )

        # 可靠性头 (匹配概率)
        self.reliability_head = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 1, 1),
            nn.Sigmoid()
        )

        # 描述符头 (L2归一化特征)
        self.descriptor_head = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, descriptor_dim, 1)
        )

        # 残差门控融合
        self.fusion = ResidualGatingFusion(warmup_epochs=10)

    def forward(self, features: torch.Tensor, suppress_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        输入:
        - features: (B, 256, H/8, W/8) 编码器输出
        - suppress_mask: (B, 1, H/8, W/8) 偏振生成的抑制掩膜

        输出:
        - detection: (B, 1, H/8, W/8)
        - reliability: (B, 1, H/8, W/8)
        - descriptors: (B, 256, H/8, W/8) L2归一化
        - final_score: (B, 1, H/8, W/8)
        """
        # 三个头并行输出
        H = self.detection_head(features)
        R = self.reliability_head(features)
        D = self.descriptor_head(features)

        # L2归一化描述符 (CRITICAL: 防止NaN损失)
        # 添加epsilon确保数值稳定性
        D = torch.nn.functional.normalize(D, p=2, dim=1, eps=1e-8)

        # 残差门控融合
        final_score = self.fusion(H, R, suppress_mask)

        # 根据 GEMINI_REPLY.md 接口契约要求
        # 必须包含: detection_scores, quality_map, descriptors, mask_supp
        return {
            'detection_scores': H,           # 原始几何响应
            'quality_map': 1.0 - suppress_mask,  # 物理指导热图（核心交付物）
            'descriptors': D,                # 描述子
            'mask_supp': suppress_mask,      # M_supp 用于 Loss 惩罚（CLAUDE.md 要求）
            # 保留旧键名以兼容现有代码
            'detection': H,
            'reliability': R,
            'final_score': final_score,
        }

    def set_epoch(self, epoch: int) -> None:
        """训练时更新epoch"""
        self.fusion.set_epoch(epoch)
