"""
Polar-R2D2-v2 训练脚本
使用归一化坐标系统 [-1, 1] 确保几何一致性
"""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Tuple
import argparse
from tqdm import tqdm

from src.data.dataset import PolarDataset
from src.models.polar_r2d2_v2 import PolarR2D2V2
from src.losses.polar_losses import PolarLoss


def get_se2_affine_matrix(B: int, device: torch.device, max_angle: float = 30.0, max_scale: float = 0.2, max_trans: float = 0.2) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    生成 SE(2) 仿射变换矩阵（仅平移、旋转、缩放）
    禁止透视变换以保持 Fresnel 方程有效性

    Args:
        B: 批大小
        device: 设备
        max_angle: 最大旋转角度（度）
        max_scale: 最大缩放比例
        max_trans: 最大平移（归一化坐标）

    Returns:
        affine_matrix: (B, 2, 3) 仿射变换矩阵
        angles: (B,) 旋转角度（弧度）
    """
    # 随机旋转角度
    angles_deg = (torch.rand(B, device=device) * 2 - 1) * max_angle  # [-max_angle, max_angle]
    angles = angles_deg * torch.pi / 180.0  # 转换为弧度

    # 随机缩放
    scales = 1.0 + (torch.rand(B, device=device) * 2 - 1) * max_scale  # [1-max_scale, 1+max_scale]

    # 随机平移
    tx = (torch.rand(B, device=device) * 2 - 1) * max_trans
    ty = (torch.rand(B, device=device) * 2 - 1) * max_trans

    # 构建仿射矩阵 (B, 2, 3)
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)

    affine_matrix = torch.zeros(B, 2, 3, device=device)
    affine_matrix[:, 0, 0] = scales * cos_a
    affine_matrix[:, 0, 1] = -scales * sin_a
    affine_matrix[:, 0, 2] = tx
    affine_matrix[:, 1, 0] = scales * sin_a
    affine_matrix[:, 1, 1] = scales * cos_a
    affine_matrix[:, 1, 2] = ty

    return affine_matrix, angles


def rotate_stokes_tensor(stokes: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """
    应用 Stokes 张量旋转等变性
    当图像旋转 φ 时，S1 和 S2 需要旋转 2φ

    物理原理：线偏振方向在旋转坐标系下的变换
    [S1']   [cos(2φ)  sin(2φ)] [S1]
    [S2'] = [-sin(2φ) cos(2φ)] [S2]

    Args:
        stokes: (B, 9, H, W) Stokes 张量
        angles: (B,) 旋转角度（弧度）

    Returns:
        rotated_stokes: (B, 9, H, W) 旋转后的 Stokes 张量
    """
    B = stokes.shape[0]
    device = stokes.device

    # S0 不变（总光强与坐标系无关）
    S0 = stokes[:, 0:3, :, :]  # (B, 3, H, W)

    # S1 和 S2 需要旋转 2φ
    S1 = stokes[:, 3:6, :, :]  # (B, 3, H, W)
    S2 = stokes[:, 6:9, :, :]  # (B, 3, H, W)

    # 计算旋转矩阵系数
    cos_2phi = torch.cos(2 * angles).view(B, 1, 1, 1)  # (B, 1, 1, 1)
    sin_2phi = torch.sin(2 * angles).view(B, 1, 1, 1)

    # 应用旋转
    S1_rot = cos_2phi * S1 + sin_2phi * S2
    S2_rot = -sin_2phi * S1 + cos_2phi * S2

    # 重新组合
    rotated_stokes = torch.cat([S0, S1_rot, S2_rot], dim=1)

    return rotated_stokes


def warp_stokes_with_se2(
    stokes: torch.Tensor,
    affine_matrix: torch.Tensor,
    angles: torch.Tensor
) -> torch.Tensor:
    """
    使用 SE(2) 仿射变换对 Stokes 张量进行物理一致的变换

    步骤：
    1. 空间变换（平移、旋转、缩放）
    2. Stokes 张量旋转（保持偏振物理一致性）

    Args:
        stokes: (B, 9, H, W) Stokes 张量
        affine_matrix: (B, 2, 3) 仿射变换矩阵
        angles: (B,) 旋转角度（弧度）

    Returns:
        warped_stokes: (B, 9, H, W) 变换后的 Stokes 张量
    """
    B, C, H, W = stokes.shape

    # 生成采样网格
    grid = F.affine_grid(affine_matrix, stokes.size(), align_corners=False)

    # 空间变换（使用 nearest 保持锐度）
    warped_stokes = F.grid_sample(
        stokes, grid,
        mode='bilinear',
        padding_mode='zeros',
        align_corners=False
    )

    # Stokes 张量旋转（物理等变性）
    warped_stokes = rotate_stokes_tensor(warped_stokes, angles)

    return warped_stokes


def train_epoch(
    model: PolarR2D2V2,
    dataloader: DataLoader,
    criterion: PolarLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int
) -> dict:
    """训练一个epoch"""
    model.train()
    model.set_epoch(epoch)

    total_loss = 0.0
    metrics_sum = {'loss_desc': 0.0, 'loss_det': 0.0, 'loss_phy': 0.0}

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch_idx, batch in enumerate(pbar):
        stokes1 = batch['stokes'].to(device)  # (B, 9, H, W)
        B, _, H, W = stokes1.shape

        # 生成 SE(2) 仿射变换矩阵（禁止透视变换）
        affine_matrix, angles = get_se2_affine_matrix(B, device, max_angle=30.0, max_scale=0.2, max_trans=0.2)

        # 生成有效区域掩膜
        ones_mask = torch.ones(B, 1, H, W, device=device)
        grid = F.affine_grid(affine_matrix, ones_mask.size(), align_corners=False)
        warped_mask = F.grid_sample(ones_mask, grid, mode='bilinear', padding_mode='zeros', align_corners=False)

        # 变换 Stokes 张量（物理一致性）
        stokes2 = warp_stokes_with_se2(stokes1, affine_matrix, angles)

        # 前向传播
        out1 = model({'stokes': stokes1})
        out2 = model({'stokes': stokes2})

        # 计算损失 (传入有效掩膜和仿射矩阵)
        loss, loss_dict = criterion(out1, out2, affine_matrix, valid_mask=warped_mask)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # 统计
        total_loss += loss.item()
        for key in metrics_sum:
            metrics_sum[key] += loss_dict[key]

        # 更新进度条
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'desc': f"{loss_dict['loss_desc']:.4f}",
            'det': f"{loss_dict['loss_det']:.4f}",
            'phy': f"{loss_dict['loss_phy']:.4f}"
        })

    # 计算平均
    num_batches = len(dataloader)
    avg_metrics = {
        'total_loss': total_loss / num_batches,
        'loss_desc': metrics_sum['loss_desc'] / num_batches,
        'loss_det': metrics_sum['loss_det'] / num_batches,
        'loss_phy': metrics_sum['loss_phy'] / num_batches
    }

    return avg_metrics


def main():
    parser = argparse.ArgumentParser(description='训练 Polar-R2D2-v2')
    parser.add_argument('--data_root', type=str,
                        default='/mnt/d/1_MuchTrainingData/trichromatic/denoised',
                        help='数据集根目录')
    parser.add_argument('--batch_size', type=int, default=4, help='批大小')
    parser.add_argument('--img_size', type=int, default=512, help='图像大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载线程数')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='模型保存目录')
    parser.add_argument('--device', type=str, default='cuda', help='设备')

    args = parser.parse_args()

    # 设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 数据集
    print(f"\n加载数据集: {args.data_root}")
    dataset = PolarDataset(root_dir=args.data_root, img_size=args.img_size)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    print(f"数据集大小: {len(dataset)}, 批次数: {len(dataloader)}")

    # 模型
    print("\n初始化模型...")
    model = PolarR2D2V2(
        output_stride=8,
        descriptor_dim=256,
        polar_scale=1.0 / 255.0  # 归一化到 [0,1]
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"模型参数量: {num_params:.2f}M")

    # 损失函数
    criterion = PolarLoss(
        lambda_det=1.0,
        lambda_phy=0.5,
        penalty=1.0
    )

    # 优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    # 保存目录
    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True)

    # 训练循环
    print(f"\n开始训练 ({args.epochs} epochs)...")
    print("=" * 60)

    for epoch in range(args.epochs):
        metrics = train_epoch(model, dataloader, criterion, optimizer, device, epoch)

        print(f"\nEpoch {epoch} 完成:")
        print(f"  Total Loss: {metrics['total_loss']:.4f}")
        print(f"  Descriptor Loss: {metrics['loss_desc']:.4f}")
        print(f"  Detection Loss: {metrics['loss_det']:.4f}")
        print(f"  Physics Loss: {metrics['loss_phy']:.4f}")
        print(f"  Learning Rate: {scheduler.get_last_lr()[0]:.6f}")

        scheduler.step()

        # 保存检查点
        if (epoch + 1) % 10 == 0:
            checkpoint_path = save_dir / f"polar_r2d2_epoch_{epoch+1}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': metrics
            }, checkpoint_path)
            print(f"  ✓ 保存检查点: {checkpoint_path}")

        print("=" * 60)

    # 保存最终模型
    final_path = save_dir / "polar_r2d2_final.pth"
    torch.save(model.state_dict(), final_path)
    print(f"\n✓ 训练完成! 最终模型: {final_path}")


if __name__ == "__main__":
    main()
