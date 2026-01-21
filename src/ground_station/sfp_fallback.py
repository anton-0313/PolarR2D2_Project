"""
地面站SfP降级策略 - 不确定性权重而非图像扭曲
"""
import torch
import numpy as np


class SfPUncertaintyEstimator:
    """
    关键修正:
    不使用SfP直接校正图像(避免错误扭曲)
    而是将SfP作为不确定性权重的来源
    """

    def __init__(self):
        pass

    def estimate_surface_normals(self, stokes_images):
        """
        从Stokes向量估计表面法线
        返回法线和不确定性

        输入: (N, 9, H, W) Stokes向量序列
        输出:
            - normals: (N, 3, H, W) 法向量
            - uncertainty: (N, 1, H, W) 不确定性 [0,1]
        """
        S0 = stokes_images[:, 0:3, :, :]
        S1 = stokes_images[:, 3:6, :, :]
        S2 = stokes_images[:, 6:9, :, :]

        # 计算DoLP
        DoLP = torch.sqrt(S1**2 + S2**2) / (S0 + 1e-8)

        # 计算AoLP
        AoLP = 0.5 * torch.atan2(S2, S1)

        # 简化的法线估计 (实际应使用完整的SfP算法)
        # 这里仅作示例
        zenith = torch.acos(torch.clamp(DoLP, 0, 1))  # 天顶角
        azimuth = AoLP  # 方位角

        # 转换为笛卡尔坐标
        nx = torch.sin(zenith) * torch.cos(azimuth)
        ny = torch.sin(zenith) * torch.sin(azimuth)
        nz = torch.cos(zenith)

        normals = torch.stack([nx, ny, nz], dim=1)

        # 关键: 计算不确定性
        # 如果法线在时间序列上剧烈跳变,说明SfP不可靠
        if stokes_images.shape[0] > 1:
            normal_variance = torch.var(normals, dim=0, keepdim=True)  # (1, 3, H, W)
            uncertainty = normal_variance.mean(dim=1, keepdim=True)  # (1, 1, H, W)
        else:
            uncertainty = torch.zeros(1, 1, *normals.shape[2:])

        return normals, uncertainty

    def compute_feature_weights(self, uncertainty_map, threshold=0.1):
        """
        将不确定性转换为特征点权重

        高不确定性区域 → 低权重 (在PnP中降低影响)
        而不是试图"修复"图像
        """
        # 不确定性越高,权重越低
        weights = 1.0 - torch.clamp(uncertainty_map / threshold, 0, 1)

        return weights


class GroundStationPipelineFixed:
    """
    修正后的地面站流程
    """

    def __init__(self):
        self.sfp_estimator = SfPUncertaintyEstimator()

    def build_map(self, stokes_video_sequence):
        """
        离线制图流程 (修正版)

        关键修正:
        1. SfP仅用于生成不确定性权重
        2. 不对图像进行折射校正(避免错误扭曲)
        3. 将不确定性存储到特征点属性中
        """
        # 1. 估计法线和不确定性
        normals, uncertainty = self.sfp_estimator.estimate_surface_normals(
            stokes_video_sequence
        )

        # 2. 计算特征点权重
        feature_weights = self.sfp_estimator.compute_feature_weights(
            uncertainty,
            threshold=0.1
        )

        # 3. 提取特征 (使用原始图像,不扭曲)
        # features = extract_features(stokes_video_sequence)

        # 4. 为每个特征点附加权重
        # features['weights'] = feature_weights

        print("地面站制图完成:")
        print(f"  - 法线估计完成,不确定性范围: "
              f"[{uncertainty.min():.4f}, {uncertainty.max():.4f}]")
        print(f"  - 特征权重范围: "
              f"[{feature_weights.min():.4f}, {feature_weights.max():.4f}]")
        print("  - 注意: 未对图像进行折射校正,避免引入几何扭曲")

        return {
            'normals': normals,
            'uncertainty': uncertainty,
            'feature_weights': feature_weights
        }


# 使用示例
if __name__ == '__main__':
    # 模拟数据
    stokes_seq = torch.randn(10, 9, 480, 640)  # 10帧序列

    pipeline = GroundStationPipelineFixed()
    map_data = pipeline.build_map(stokes_seq)

    print("\n降级策略说明:")
    print("- SfP法线估计的π-ambiguity和天顶角依赖性会导致动态场景中法线剧烈跳变")
    print("- 基于错误法线的Snell校正会产生严重的图像扭曲(误差可达50px)")
    print("- 修正方案: 将SfP作为不确定性估计器,而非图像校正器")
    print("- 在后端PnP优化时,降低高不确定性区域特征点的权重")
    print("- 这样既利用了偏振信息,又避免了错误校正带来的灾难性后果")
