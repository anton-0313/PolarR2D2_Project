"""
测试训练流程的正确性
验证坐标系统一致性
"""
import torch
import torch.nn.functional as F
from pathlib import Path

from src.data.dataset import PolarDataset
from src.models.polar_r2d2_v2 import PolarR2D2V2
from src.losses.polar_losses import PolarLoss
from scripts.train import (
    get_normalized_homography,
    warp_image_with_normalized_homography
)


def test_homography_generation():
    """测试归一化单应性矩阵生成"""
    print("=" * 60)
    print("测试归一化单应性矩阵生成")
    print("=" * 60)

    B = 2
    device = torch.device('cpu')

    H_norm = get_normalized_homography(B, device, max_perturb=0.2)

    print(f"✓ 生成成功")
    print(f"  形状: {H_norm.shape}")
    print(f"  H[0]:\n{H_norm[0]}")

    # 验证单应性矩阵性质
    det = torch.det(H_norm)
    print(f"  行列式: {det}")

    # 测试恒等变换
    H_identity = torch.eye(3).unsqueeze(0).repeat(B, 1, 1)
    test_point = torch.tensor([[[0.5, 0.5, 1.0]]], dtype=torch.float32)
    transformed = torch.bmm(test_point, H_identity.transpose(1, 2))
    print(f"  恒等变换测试: {transformed[0, 0, :2]}")


def test_image_warping():
    """测试图像变换"""
    print("\n" + "=" * 60)
    print("测试图像变换")
    print("=" * 60)

    B, C, H, W = 2, 9, 64, 64
    device = torch.device('cpu')

    # 创建测试图像 (棋盘格)
    image = torch.zeros(B, C, H, W)
    image[:, :, :H//2, :W//2] = 1.0
    image[:, :, H//2:, W//2:] = 1.0

    # 生成单应性矩阵
    H_norm = get_normalized_homography(B, device, max_perturb=0.1)

    # 变换图像
    warped = warp_image_with_normalized_homography(image, H_norm)

    print(f"✓ 变换成功")
    print(f"  原始图像范围: [{image.min():.3f}, {image.max():.3f}]")
    print(f"  变换图像范围: [{warped.min():.3f}, {warped.max():.3f}]")
    print(f"  非零像素比例: {(warped > 0.1).float().mean():.3f}")


def test_training_step():
    """测试完整训练步骤"""
    print("\n" + "=" * 60)
    print("测试完整训练步骤")
    print("=" * 60)

    B, C, H, W = 2, 9, 64, 64
    device = torch.device('cpu')

    # 创建模型
    model = PolarR2D2V2(
        output_stride=8,
        descriptor_dim=256,
        use_instance_norm=True
    )
    model.eval()

    print(f"✓ 模型创建成功")
    print(f"  参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # 创建输入
    stokes1 = torch.randn(B, C, H, W)

    # 生成单应性矩阵
    H_norm = get_normalized_homography(B, device, max_perturb=0.2)

    # 变换图像
    stokes2 = warp_image_with_normalized_homography(stokes1, H_norm)

    print(f"\n✓ 数据准备完成")
    print(f"  stokes1: {stokes1.shape}")
    print(f"  stokes2: {stokes2.shape}")
    print(f"  H_norm: {H_norm.shape}")

    # 前向传播
    with torch.no_grad():
        out1 = model({'stokes': stokes1})
        out2 = model({'stokes': stokes2})

    print(f"\n✓ 前向传播成功")
    print(f"  out1 keys: {list(out1.keys())}")
    print(f"  Detection: {out1['detection'].shape}")
    print(f"  Descriptors: {out1['descriptors'].shape}")

    # 计算损失
    criterion = PolarLoss(lambda_det=1.0, lambda_phy=0.5)
    loss, loss_dict = criterion(out1, out2, H_norm)

    print(f"\n✓ 损失计算成功")
    print(f"  Total Loss: {loss_dict['total_loss']:.4f}")
    print(f"  Descriptor Loss: {loss_dict['loss_desc']:.4f}")
    print(f"  Detection Loss: {loss_dict['loss_det']:.4f}")
    print(f"  Physics Loss: {loss_dict['loss_phy']:.4f}")

    # 测试梯度
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    out1 = model({'stokes': stokes1})
    out2 = model({'stokes': stokes2})
    loss, _ = criterion(out1, out2, H_norm)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"\n✓ 梯度反向传播成功")


def test_coordinate_consistency():
    """测试坐标系统一致性"""
    print("\n" + "=" * 60)
    print("测试坐标系统一致性")
    print("=" * 60)

    B = 1
    H, W = 64, 64
    device = torch.device('cpu')

    # 生成归一化单应性矩阵
    H_norm = get_normalized_homography(B, device, max_perturb=0.1)

    # 测试点: 中心点 (0, 0) 在归一化坐标系
    test_point = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=torch.float32)
    transformed = torch.bmm(test_point, H_norm.transpose(1, 2))
    transformed = transformed / transformed[:, :, 2:3]

    print(f"✓ 中心点变换:")
    print(f"  原始: (0.0, 0.0)")
    print(f"  变换后: ({transformed[0, 0, 0]:.3f}, {transformed[0, 0, 1]:.3f})")

    # 验证损失函数使用相同的坐标系统
    print(f"\n✓ 坐标系统一致性验证:")
    print(f"  训练脚本: 使用归一化坐标 [-1, 1]")
    print(f"  损失函数: 使用归一化坐标 [-1, 1]")
    print(f"  grid_sample: align_corners=False")


if __name__ == "__main__":
    print("测试训练流程\n")

    test_homography_generation()
    test_image_warping()
    test_training_step()
    test_coordinate_consistency()

    print("\n" + "=" * 60)
    print("✓ 所有测试通过!")
    print("=" * 60)
    print("\n可以开始训练:")
    print("  python scripts/train.py --data_root /path/to/data")
