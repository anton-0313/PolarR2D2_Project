"""
偏振增强LightGlue - 使用Fourier特征编码AoLP
"""
import torch
import torch.nn as nn
import math


class FourierPolarizationEncoder(nn.Module):
    """
    使用Fourier特征映射编码偏振角
    解决周期性和旋转不变性问题
    """

    def __init__(self, num_frequencies=8, output_dim=32):
        super().__init__()

        self.num_frequencies = num_frequencies

        # Fourier频率
        self.register_buffer(
            'frequencies',
            torch.pi * 2 ** torch.arange(num_frequencies, dtype=torch.float32)
        )

        # MLP投影
        self.mlp = nn.Sequential(
            nn.Linear(num_frequencies * 4, 64),  # cos/sin × 2个角度 × 频率
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, aolp):
        """
        输入: (N, 1) AoLP角度 [0, π]
        输出: (N, output_dim) Fourier特征
        """
        # 扩展到多个频率
        angles = aolp * self.frequencies.unsqueeze(0)  # (N, num_freq)

        # Fourier特征: [cos(ω·θ), sin(ω·θ)]
        cos_features = torch.cos(angles)
        sin_features = torch.sin(angles)

        # 同时编码2θ (偏振角的物理周期是π)
        angles_2x = 2 * aolp * self.frequencies.unsqueeze(0)
        cos_features_2x = torch.cos(angles_2x)
        sin_features_2x = torch.sin(angles_2x)

        # 拼接所有特征
        fourier_feat = torch.cat([
            cos_features, sin_features,
            cos_features_2x, sin_features_2x
        ], dim=-1)

        # MLP投影
        output = self.mlp(fourier_feat)

        return output


class RelativeRotationEncoder(nn.Module):
    """
    编码相对旋转约束
    物理约束: 两张图匹配时,AoLP差值应等于相机平面内旋转角
    """

    def __init__(self, embed_dim=32):
        super().__init__()

        self.embed_dim = embed_dim

        # 相对旋转编码
        self.rotation_mlp = nn.Sequential(
            nn.Linear(2, 32),  # [cos(Δθ), sin(Δθ)]
            nn.ReLU(),
            nn.Linear(32, embed_dim)
        )

    def forward(self, aolp0, aolp1):
        """
        输入:
        - aolp0: (N, 1) 图像0的AoLP
        - aolp1: (M, 1) 图像1的AoLP

        输出:
        - relative_feat: (N, M, embed_dim) 相对旋转特征
        """
        # 计算所有配对的角度差
        delta_aolp = aolp0.unsqueeze(1) - aolp1.unsqueeze(0)  # (N, M, 1)

        # 周期性编码
        cos_delta = torch.cos(delta_aolp)
        sin_delta = torch.sin(delta_aolp)

        delta_feat = torch.cat([cos_delta, sin_delta], dim=-1)  # (N, M, 2)

        # MLP编码
        relative_feat = self.rotation_mlp(delta_feat)

        return relative_feat


class PolarLightGlueFixed(nn.Module):
    """
    偏振增强LightGlue (修正版)
    集成Fourier特征和相对旋转约束
    """

    def __init__(self, descriptor_dim=256, polar_dim=32):
        super().__init__()

        # 偏振编码器
        self.polar_encoder = FourierPolarizationEncoder(
            num_frequencies=8,
            output_dim=polar_dim
        )

        # 相对旋转编码器
        self.rotation_encoder = RelativeRotationEncoder(embed_dim=polar_dim)

        # LightGlue核心 (简化示例,实际应使用完整实现)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=descriptor_dim + polar_dim,
            num_heads=8
        )

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=descriptor_dim + polar_dim,
            num_heads=8
        )

        # 匹配头
        self.match_head = nn.Sequential(
            nn.Linear(descriptor_dim + polar_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, kpts0, desc0, aolp0, kpts1, desc1, aolp1):
        """
        输入:
        - kpts0/1: (N/M, 2) 关键点坐标
        - desc0/1: (N/M, 256) 描述子
        - aolp0/1: (N/M, 1) 偏振角

        输出:
        - matches: (K, 2) 匹配对索引
        - confidence: (K,) 匹配置信度
        """
        N, M = desc0.shape[0], desc1.shape[0]

        # 1. Fourier编码偏振角
        polar_feat0 = self.polar_encoder(aolp0)  # (N, 32)
        polar_feat1 = self.polar_encoder(aolp1)  # (M, 32)

        # 2. 拼接描述子和偏振特征
        enhanced_desc0 = torch.cat([desc0, polar_feat0], dim=-1)  # (N, 288)
        enhanced_desc1 = torch.cat([desc1, polar_feat1], dim=-1)  # (M, 288)

        # 3. Self-Attention (图内特征增强)
        desc0_self, _ = self.self_attn(
            enhanced_desc0.unsqueeze(1),
            enhanced_desc0.unsqueeze(1),
            enhanced_desc0.unsqueeze(1)
        )
        desc0_self = desc0_self.squeeze(1)

        desc1_self, _ = self.self_attn(
            enhanced_desc1.unsqueeze(1),
            enhanced_desc1.unsqueeze(1),
            enhanced_desc1.unsqueeze(1)
        )
        desc1_self = desc1_self.squeeze(1)

        # 4. Cross-Attention (图间匹配)
        desc0_cross, attn_weights = self.cross_attn(
            desc0_self.unsqueeze(1),
            desc1_self.unsqueeze(1),
            desc1_self.unsqueeze(1)
        )
        desc0_cross = desc0_cross.squeeze(1)

        # 5. 相对旋转约束
        rotation_feat = self.rotation_encoder(aolp0, aolp1)  # (N, M, 32)

        # 6. 计算匹配得分 (简化版)
        # 实际应结合attention weights和rotation constraints
        match_scores = torch.matmul(desc0_cross, desc1_self.t())  # (N, M)

        # 应用旋转约束 (如果AoLP差值不符合几何规律,降低得分)
        rotation_consistency = rotation_feat.mean(dim=-1)  # (N, M)
        match_scores = match_scores * torch.sigmoid(rotation_consistency)

        # 7. 双向最近邻匹配
        max_scores0, indices0 = match_scores.max(dim=1)  # (N,)
        max_scores1, indices1 = match_scores.max(dim=0)  # (M,)

        # 互为最近邻
        mutual_mask = (indices1[indices0] == torch.arange(N, device=desc0.device))

        matches = torch.stack([
            torch.arange(N, device=desc0.device)[mutual_mask],
            indices0[mutual_mask]
        ], dim=1)

        confidence = max_scores0[mutual_mask]

        return matches, confidence
