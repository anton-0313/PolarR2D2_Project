"""
Polar-R2D2-v2 改进训练脚本
包含验证、可视化诊断和物理合规性检查
"""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from typing import Tuple, Dict
import argparse
from tqdm import tqdm
import numpy as np

from src.data.dataset import PolarDataset
from src.models.polar_r2d2_v2 import PolarR2D2V2
from src.losses.polar_losses import PolarLoss


def get_se2_affine_matrix(B: int, device: torch.device, max_angle: float = 30.0, max_scale: float = 0.2, max_trans: float = 0.2) -> Tuple[torch.Tensor, torch.Tensor]:
    """生成 SE(2) 仿射变换矩阵"""
    angles_deg = (torch.rand(B, device=device) * 2 - 1) * max_angle
    angles = angles_deg * torch.pi / 180.0
    scales = 1.0 + (torch.rand(B, device=device) * 2 - 1) * max_scale
    tx = (torch.rand(B, device=device) * 2 - 1) * max_trans
    ty = (torch.rand(B, device=device) * 2 - 1) * max_trans

    affine_matrix = torch.zeros(B, 2, 3, device=device)
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    affine_matrix[:, 0, 0] = scales * cos_a
    affine_matrix[:, 0, 1] = -scales * sin_a
    affine_matrix[:, 0, 2] = tx
    affine_matrix[:, 1, 0] = scales * sin_a
    affine_matrix[:, 1, 1] = scales * cos_a
    affine_matrix[:, 1, 2] = ty

    return affine_matrix, angles


def rotate_stokes_tensor(stokes: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """应用 Stokes 张量旋转等变性"""
    B = stokes.shape[0]
    S0 = stokes[:, 0:3, :, :]
    S1 = stokes[:, 3:6, :, :]
    S2 = stokes[:, 6:9, :, :]

    cos_2phi = torch.cos(2 * angles).view(B, 1, 1, 1)
    sin_2phi = torch.sin(2 * angles).view(B, 1, 1, 1)

    S1_rot = cos_2phi * S1 + sin_2phi * S2
    S2_rot = -sin_2phi * S1 + cos_2phi * S2

    return torch.cat([S0, S1_rot, S2_rot], dim=1)


def warp_stokes_with_se2(stokes: torch.Tensor, affine_matrix: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """使用 SE(2) 仿射变换对 Stokes 张量进行物理一致的变换"""
    grid = F.affine_grid(affine_matrix, stokes.size(), align_corners=False)
    warped_stokes = F.grid_sample(stokes, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    warped_stokes = rotate_stokes_tensor(warped_stokes, angles)
    return warped_stokes


def visualize_heatmaps(writer: SummaryWriter, outputs: Dict[str, torch.Tensor], stokes: torch.Tensor, step: int, prefix: str = 'train'):
    """
    可视化物理热图 (FRAMEWORK.md 5.2节要求)
    """
    with torch.no_grad():
        # 1. Suppression Heatmap (M_suppress)
        if 'semantic_mask' in outputs:
            M_suppress = outputs['semantic_mask'][0, 0].cpu().numpy()  # (H, W)
            writer.add_image(f'{prefix}/M_suppress', M_suppress, step, dataformats='HW')

        # 2. Detection Heatmap
        if 'detection' in outputs:
            H = outputs['detection'][0, 0].cpu().numpy()
            writer.add_image(f'{prefix}/detection', H, step, dataformats='HW')

        # 3. Reliability Heatmap
        if 'reliability' in outputs:
            R = outputs['reliability'][0, 0].cpu().numpy()
            writer.add_image(f'{prefix}/reliability', R, step, dataformats='HW')

        # 4. RGB Intensity (S0)
        S0_rgb = stokes[0, 0:3].cpu().numpy()  # (3, H, W)
        writer.add_image(f'{prefix}/S0_rgb', S0_rgb, step, dataformats='CHW')

        # 5. DoLP 可视化 (仅用于诊断，不作为输入)
        S0 = stokes[0, 0:3].mean(dim=0, keepdim=True)  # (1, H, W)
        S1 = stokes[0, 3:6].mean(dim=0, keepdim=True)
        S2 = stokes[0, 6:9].mean(dim=0, keepdim=True)
        DoLP = torch.sqrt(S1**2 + S2**2) / (S0 + 1e-8)
        DoLP = torch.clamp(DoLP, 0, 1)
        writer.add_image(f'{prefix}/DoLP_diagnostic', DoLP[0].cpu().numpy(), step, dataformats='HW')


def train_epoch(
    model: PolarR2D2V2,
    dataloader: DataLoader,
    criterion: PolarLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter = None
) -> dict:
    """训练一个epoch"""
    model.train()
    model.set_epoch(epoch)

    total_loss = 0.0
    metrics_sum = {'loss_desc': 0.0, 'loss_det': 0.0, 'loss_phy': 0.0}

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch_idx, batch in enumerate(pbar):
        stokes1 = batch['stokes'].to(device)
        B, _, H, W = stokes1.shape

        # 生成 SE(2) 仿射变换
        affine_matrix, angles = get_se2_affine_matrix(B, device, max_angle=30.0, max_scale=0.2, max_trans=0.2)

        # 生成有效区域掩膜
        ones_mask = torch.ones(B, 1, H, W, device=device)
        grid = F.affine_grid(affine_matrix, ones_mask.size(), align_corners=False)
        warped_mask = F.grid_sample(ones_mask, grid, mode='bilinear', padding_mode='zeros', align_corners=False)

        # 变换 Stokes 张量
        stokes2 = warp_stokes_with_se2(stokes1, affine_matrix, angles)

        # 前向传播
        out1 = model({'stokes': stokes1})
        out2 = model({'stokes': stokes2})

        # 计算损失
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

        # 可视化 (每100步)
        if writer is not None and batch_idx % 100 == 0:
            global_step = epoch * len(dataloader) + batch_idx
            visualize_heatmaps(writer, out1, stokes1, global_step, prefix='train')
            writer.add_scalar('train/loss_total', loss.item(), global_step)
            writer.add_scalar('train/loss_desc', loss_dict['loss_desc'], global_step)
            writer.add_scalar('train/loss_det', loss_dict['loss_det'], global_step)
            writer.add_scalar('train/loss_phy', loss_dict['loss_phy'], global_step)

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


@torch.no_grad()
def validate_epoch(
    model: PolarR2D2V2,
    dataloader: DataLoader,
    criterion: PolarLoss,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter = None
) -> dict:
    """验证一个epoch"""
    model.eval()

    total_loss = 0.0
    metrics_sum = {'loss_desc': 0.0, 'loss_det': 0.0, 'loss_phy': 0.0}

    pbar = tqdm(dataloader, desc=f"Validation")

    for batch_idx, batch in enumerate(pbar):
        stokes1 = batch['stokes'].to(device)
        B, _, H, W = stokes1.shape

        # 生成 SE(2) 仿射变换
        affine_matrix, angles = get_se2_affine_matrix(B, device, max_angle=30.0, max_scale=0.2, max_trans=0.2)

        # 生成有效区域掩膜
        ones_mask = torch.ones(B, 1, H, W, device=device)
        grid = F.affine_grid(affine_matrix, ones_mask.size(), align_corners=False)
        warped_mask = F.grid_sample(ones_mask, grid, mode='bilinear', padding_mode='zeros', align_corners=False)

        # 变换 Stokes 张量
        stokes2 = warp_stokes_with_se2(stokes1, affine_matrix, angles)

        # 前向传播
        out1 = model({'stokes': stokes1})
        out2 = model({'stokes': stokes2})

        # 计算损失
        loss, loss_dict = criterion(out1, out2, affine_matrix, valid_mask=warped_mask)

        # 统计
        total_loss += loss.item()
        for key in metrics_sum:
            metrics_sum[key] += loss_dict[key]

        # 可视化 (仅第一个batch)
        if writer is not None and batch_idx == 0:
            visualize_heatmaps(writer, out1, stokes1, epoch, prefix='val')

        pbar.set_postfix({'loss': f"{loss.item():.4f}"})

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
    parser = argparse.ArgumentParser(description='训练 Polar-R2D2-v2 (改进版)')
    parser.add_argument('--data_root', type=str,
                        default='/mnt/d/1_MuchTrainingData/trichromatic/denoised',
                        help='数据集根目录')
    parser.add_argument('--batch_size', type=int, default=4, help='批大小')
    parser.add_argument('--img_size', type=int, default=512, help='图像大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载线程数')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='模型保存目录')
    parser.add_argument('--log_dir', type=str, default='runs', help='TensorBoard日志目录')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    parser.add_argument('--val_split', type=float, default=0.1, help='验证集比例')

    args = parser.parse_args()

    # 设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 数据集
    print(f"\n加载数据集: {args.data_root}")
    full_dataset = PolarDataset(root_dir=args.data_root, img_size=args.img_size)

    # 划分训练集和验证集
    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False
    )

    print(f"训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}")
    print(f"训练批次: {len(train_loader)}, 验证批次: {len(val_loader)}")

    # 模型
    print("\n初始化模型...")
    model = PolarR2D2V2(
        output_stride=8,
        descriptor_dim=256,
        polar_scale=1.0 / 255.0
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

    # TensorBoard
    log_dir = Path(args.log_dir)
    log_dir.mkdir(exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    # 保存目录
    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True)

    # 训练循环
    print(f"\n开始训练 ({args.epochs} epochs)...")
    print("=" * 60)

    best_val_loss = float('inf')

    for epoch in range(args.epochs):
        # 训练
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, epoch, writer)

        # 验证
        val_metrics = validate_epoch(model, val_loader, criterion, device, epoch, writer)

        # 记录到 TensorBoard
        writer.add_scalar('epoch/train_loss', train_metrics['total_loss'], epoch)
        writer.add_scalar('epoch/val_loss', val_metrics['total_loss'], epoch)
        writer.add_scalar('epoch/lr', scheduler.get_last_lr()[0], epoch)

        print(f"\nEpoch {epoch} 完成:")
        print(f"  训练 - Total: {train_metrics['total_loss']:.4f}, Desc: {train_metrics['loss_desc']:.4f}, Det: {train_metrics['loss_det']:.4f}, Phy: {train_metrics['loss_phy']:.4f}")
        print(f"  验证 - Total: {val_metrics['total_loss']:.4f}, Desc: {val_metrics['loss_desc']:.4f}, Det: {val_metrics['loss_det']:.4f}, Phy: {val_metrics['loss_phy']:.4f}")
        print(f"  Learning Rate: {scheduler.get_last_lr()[0]:.6f}")

        scheduler.step()

        # 保存最佳模型
        if val_metrics['total_loss'] < best_val_loss:
            best_val_loss = val_metrics['total_loss']
            best_path = save_dir / "polar_r2d2_best.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics
            }, best_path)
            print(f"  ✓ 保存最佳模型: {best_path} (val_loss: {best_val_loss:.4f})")

        # 定期保存检查点
        if (epoch + 1) % 10 == 0:
            checkpoint_path = save_dir / f"polar_r2d2_epoch_{epoch+1}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_metrics': train_metrics,
                'val_metrics': val_metrics
            }, checkpoint_path)
            print(f"  ✓ 保存检查点: {checkpoint_path}")

        print("=" * 60)

    # 保存最终模型
    final_path = save_dir / "polar_r2d2_final.pth"
    torch.save(model.state_dict(), final_path)
    print(f"\n✓ 训练完成! 最终模型: {final_path}")
    print(f"✓ 最佳验证损失: {best_val_loss:.4f}")

    writer.close()


if __name__ == "__main__":
    main()
