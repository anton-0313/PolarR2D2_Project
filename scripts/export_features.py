"""
推理导出脚本 - 连接 SuperPoint/LightGlue 的桥梁
用途：将训练好的模型导出特征，供下游匹配和定位使用
"""
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import Dict, Tuple
import argparse
from tqdm import tqdm

from src.models.polar_r2d2_v2 import PolarR2D2V2
from src.data.inference_loader import InferenceLoader, get_image_list


def simple_nms(scores: torch.Tensor, nms_radius: int = 4, threshold: float = 0.01) -> torch.Tensor:
    """
    简单的非极大值抑制

    Args:
        scores: (B, 1, H, W) 得分图
        nms_radius: NMS 半径
        threshold: 得分阈值

    Returns:
        keypoints: (N, 2) 关键点坐标 [x, y]
    """
    B, _, H, W = scores.shape

    # 最大池化
    max_pool = F.max_pool2d(
        scores,
        kernel_size=nms_radius * 2 + 1,
        stride=1,
        padding=nms_radius
    )

    # 找到局部最大值
    is_max = (scores == max_pool) & (scores > threshold)

    # 提取坐标
    keypoints_list = []
    for b in range(B):
        ys, xs = torch.where(is_max[b, 0])
        if len(xs) > 0:
            kpts = torch.stack([xs, ys], dim=1).float()  # (N, 2) [x, y]
            keypoints_list.append(kpts)

    return keypoints_list


def extract_descriptors_at_keypoints(
    descriptors: torch.Tensor,
    keypoints: torch.Tensor,
    s: int = 8
) -> torch.Tensor:
    """
    在关键点位置提取描述子

    Args:
        descriptors: (B, D, H/s, W/s) 描述子图
        keypoints: (N, 2) 关键点坐标 [x, y] (原始分辨率)
        s: 下采样倍数

    Returns:
        desc: (N, D) 描述子
    """
    B, D, H, W = descriptors.shape

    # 将关键点坐标转换到特征图分辨率
    kpts_scaled = keypoints / s  # (N, 2)

    # 转换为归一化坐标 [-1, 1]
    kpts_norm = kpts_scaled.clone()
    kpts_norm[:, 0] = 2.0 * kpts_scaled[:, 0] / (W - 1) - 1.0  # x
    kpts_norm[:, 1] = 2.0 * kpts_scaled[:, 1] / (H - 1) - 1.0  # y

    # grid_sample 需要 (B, H, W, 2) 格式
    grid = kpts_norm.unsqueeze(0).unsqueeze(0)  # (1, 1, N, 2)

    # 提取描述子
    desc = F.grid_sample(
        descriptors,
        grid,
        mode='bilinear',
        align_corners=True
    )  # (B, D, 1, N)

    desc = desc.squeeze(2).squeeze(0).t()  # (N, D)

    return desc


def export_features(
    model: torch.nn.Module,
    loader: InferenceLoader,
    image_path: str,
    output_path: str,
    device: torch.device,
    nms_radius: int = 4,
    score_threshold: float = 0.01,
    max_keypoints: int = 2000
) -> None:
    """
    导出单张图像的特征

    Args:
        model: 训练好的模型
        loader: 推理数据加载器
        image_path: 输入图像路径
        output_path: 输出 .npz 文件路径
        device: 设备
        nms_radius: NMS 半径
        score_threshold: 得分阈值
        max_keypoints: 最大关键点数量
    """
    model.eval()

    # 加载 Stokes 向量
    stokes = loader.load(image_path)  # (1, 9, H, W)

    with torch.no_grad():
        # 1. 推理
        outputs = model({'stokes': stokes})

        # 2. 获取物理热图指导的得分
        # ⚠️ 这里落实核心目的：用物理热图过滤反光区域
        raw_detection = outputs['detection_scores']  # (1, 1, H/8, W/8)
        quality_map = outputs['quality_map']          # (1, 1, H/8, W/8)
        descriptors = outputs['descriptors']          # (1, D, H/8, W/8)

        # 3. 融合（物理过滤）
        # 反光区域的得分会被压制为 0
        weighted_scores = raw_detection * quality_map  # (1, 1, H/8, W/8)

        # 4. 提取特征点（NMS）
        keypoints_list = simple_nms(
            weighted_scores,
            nms_radius=nms_radius,
            threshold=score_threshold
        )

        if len(keypoints_list) == 0 or len(keypoints_list[0]) == 0:
            print(f"⚠️ 未检测到关键点: {image_path}")
            return

        keypoints = keypoints_list[0]  # (N, 2) [x, y]

        # 限制关键点数量
        if len(keypoints) > max_keypoints:
            # 根据得分排序
            scores_at_kpts = weighted_scores[0, 0,
                (keypoints[:, 1] / 8).long(),
                (keypoints[:, 0] / 8).long()
            ]
            top_indices = torch.argsort(scores_at_kpts, descending=True)[:max_keypoints]
            keypoints = keypoints[top_indices]

        # 5. 提取描述子
        desc = extract_descriptors_at_keypoints(
            descriptors,
            keypoints,
            s=8
        )  # (N, D)

        # 6. 提取得分
        kpts_scaled = (keypoints / 8).long()
        scores = weighted_scores[0, 0, kpts_scaled[:, 1], kpts_scaled[:, 0]]

        # 7. 保存为 .npz 格式（兼容 SuperPoint/LightGlue）
        np.savez(
            output_path,
            keypoints=keypoints.cpu().numpy(),      # (N, 2) [x, y]
            descriptors=desc.cpu().numpy(),         # (N, D)
            scores=scores.cpu().numpy(),            # (N,)
            quality_map=quality_map.cpu().numpy(),  # (1, 1, H/8, W/8)
            image_size=np.array([stokes.shape[3], stokes.shape[2]])  # [W, H]
        )

        print(f"✅ 导出 {len(keypoints)} 个特征点到: {output_path}")


def export_batch(
    model_path: str,
    image_dir: str,
    output_dir: str,
    device: str = 'cuda',
    nms_radius: int = 4,
    score_threshold: float = 0.01,
    max_keypoints: int = 2000
) -> None:
    """
    批量导出特征

    Args:
        model_path: 模型检查点路径
        image_dir: 图像目录
        output_dir: 输出目录
        device: 设备
        nms_radius: NMS 半径
        score_threshold: 得分阈值
        max_keypoints: 最大关键点数量
    """
    # 加载模型
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model = PolarR2D2V2(
        output_stride=8,
        descriptor_dim=256,
        polar_scale=1.0 / 255.0
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.eval()

    print(f"✅ 模型加载完成: {model_path}")

    # 创建推理数据加载器
    loader = InferenceLoader(device=device)

    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 获取图像列表（自动检测 .npy, .npz, 四张偏振图像）
    image_names = get_image_list(image_dir)

    print(f"📁 找到 {len(image_names)} 张图像")

    # 批量处理
    for image_name in tqdm(image_names, desc="导出特征"):
        output_path = output_dir / f"{image_name}.npz"

        try:
            export_features(
                model=model,
                loader=loader,
                image_path=str(Path(image_dir) / image_name),
                output_path=str(output_path),
                device=device,
                nms_radius=nms_radius,
                score_threshold=score_threshold,
                max_keypoints=max_keypoints
            )
        except Exception as e:
            print(f"❌ 处理失败 {image_name}: {e}")


def main():
    parser = argparse.ArgumentParser(description='导出 Polar-R2D2-v2 特征')
    parser.add_argument('--model', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--image_dir', type=str, required=True, help='图像目录')
    parser.add_argument('--output_dir', type=str, required=True, help='输出目录')
    parser.add_argument('--device', type=str, default='cuda', help='设备 (cuda/cpu)')
    parser.add_argument('--nms_radius', type=int, default=4, help='NMS 半径')
    parser.add_argument('--score_threshold', type=float, default=0.01, help='得分阈值')
    parser.add_argument('--max_keypoints', type=int, default=2000, help='最大关键点数量')

    args = parser.parse_args()

    export_batch(
        model_path=args.model,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        device=args.device,
        nms_radius=args.nms_radius,
        score_threshold=args.score_threshold,
        max_keypoints=args.max_keypoints
    )


if __name__ == '__main__':
    main()
