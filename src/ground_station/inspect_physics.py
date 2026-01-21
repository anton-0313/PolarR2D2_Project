"""
物理可视化诊断工具 - "验钞机"
用途：验证网络是否学到了物理规律，而不是过拟合纹理
"""
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Optional
import argparse

from src.models.polar_r2d2_v2 import PolarR2D2V2


def compute_dolp(stokes: torch.Tensor) -> torch.Tensor:
    """
    计算偏振度（DoLP）用于辅助参考

    Args:
        stokes: (B, 9, H, W) Stokes 向量

    Returns:
        dolp: (B, 1, H, W) 偏振度 [0, 1]
    """
    S0 = stokes[:, 0:3, :, :].mean(dim=1, keepdim=True)  # (B, 1, H, W)
    S1 = stokes[:, 3:6, :, :].mean(dim=1, keepdim=True)
    S2 = stokes[:, 6:9, :, :].mean(dim=1, keepdim=True)

    # DoLP = sqrt(S1^2 + S2^2) / S0
    dolp = torch.sqrt(S1**2 + S2**2) / (S0 + 1e-8)
    dolp = torch.clamp(dolp, 0.0, 1.0)

    return dolp


def inspect_physics(
    model: torch.nn.Module,
    stokes: torch.Tensor,
    save_path: Optional[str] = None,
    show: bool = True
) -> Dict[str, np.ndarray]:
    """
    单帧物理诊断

    Args:
        model: 训练好的模型
        stokes: (1, 9, H, W) Stokes 向量
        save_path: 保存路径（可选）
        show: 是否显示图像

    Returns:
        results: 诊断结果字典
    """
    model.eval()
    device = next(model.parameters()).device
    stokes = stokes.to(device)

    with torch.no_grad():
        # 1. 推理
        outputs = model({'stokes': stokes})

        # 2. 提取关键输出
        detection_scores = outputs['detection_scores']  # (1, 1, H/8, W/8)
        quality_map = outputs['quality_map']            # (1, 1, H/8, W/8)
        suppress_mask = outputs['suppress_mask']        # (1, 1, H/8, W/8)
        final_score = outputs.get('final_score', detection_scores * quality_map)

        # 3. 计算 DoLP（辅助参考）
        dolp = compute_dolp(stokes)  # (1, 1, H, W)

        # 4. 上采样到原始分辨率（用于可视化）
        H, W = stokes.shape[2:]
        quality_map_full = F.interpolate(quality_map, size=(H, W), mode='nearest')
        suppress_mask_full = F.interpolate(suppress_mask, size=(H, W), mode='nearest')
        final_score_full = F.interpolate(final_score, size=(H, W), mode='nearest')

    # 5. 转换为 numpy
    rgb = stokes[0, 0:3, :, :].permute(1, 2, 0).cpu().numpy()
    rgb = np.clip(rgb, 0, 1)  # 假设已归一化

    dolp_np = dolp[0, 0].cpu().numpy()
    suppress_np = suppress_mask_full[0, 0].cpu().numpy()
    quality_np = quality_map_full[0, 0].cpu().numpy()
    final_np = final_score_full[0, 0].cpu().numpy()

    # 6. 可视化
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Polar-R2D2-v2 物理诊断', fontsize=16, fontweight='bold')

    # 图1: 原始 RGB
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title('1. 原始 RGB', fontsize=12)
    axes[0, 0].axis('off')

    # 图2: 偏振度 DoLP（辅助参考）
    im2 = axes[0, 1].imshow(dolp_np, cmap='jet', vmin=0, vmax=1)
    axes[0, 1].set_title('2. 偏振度 DoLP (辅助)', fontsize=12)
    axes[0, 1].axis('off')
    plt.colorbar(im2, ax=axes[0, 1], fraction=0.046)

    # 图3: 抑制掩膜 M_supp（坏点图）
    im3 = axes[0, 2].imshow(suppress_np, cmap='hot', vmin=0, vmax=1)
    axes[0, 2].set_title('3. 抑制掩膜 M_supp\n(1.0=坏点/反光)', fontsize=12)
    axes[0, 2].axis('off')
    plt.colorbar(im3, ax=axes[0, 2], fraction=0.046)

    # 图4: 质量图 Q（好点图）
    im4 = axes[1, 0].imshow(quality_np, cmap='RdYlGn', vmin=0, vmax=1)
    axes[1, 0].set_title('4. 质量图 Q\n(1.0=安全/可用)', fontsize=12)
    axes[1, 0].axis('off')
    plt.colorbar(im4, ax=axes[1, 0], fraction=0.046)

    # 图5: 最终得分（物理过滤后）
    im5 = axes[1, 1].imshow(final_np, cmap='viridis', vmin=0, vmax=1)
    axes[1, 1].set_title('5. 最终得分\n(Detection × Quality)', fontsize=12)
    axes[1, 1].axis('off')
    plt.colorbar(im5, ax=axes[1, 1], fraction=0.046)

    # 图6: 对比图（RGB + Quality 叠加）
    axes[1, 2].imshow(rgb)
    axes[1, 2].imshow(quality_np, cmap='RdYlGn', alpha=0.5, vmin=0, vmax=1)
    axes[1, 2].set_title('6. RGB + Quality 叠加', fontsize=12)
    axes[1, 2].axis('off')

    plt.tight_layout()

    # 7. 保存或显示
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ 诊断图已保存: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    # 8. 返回结果
    results = {
        'rgb': rgb,
        'dolp': dolp_np,
        'suppress_mask': suppress_np,
        'quality_map': quality_np,
        'final_score': final_np
    }

    return results


def validate_physics(results: Dict[str, np.ndarray]) -> Dict[str, bool]:
    """
    物理验证：检查网络是否学到了物理规律

    Args:
        results: inspect_physics 的输出

    Returns:
        checks: 验证结果
    """
    dolp = results['dolp']
    suppress = results['suppress_mask']
    quality = results['quality_map']

    checks = {}

    # 检查1: 高 DoLP 区域应该对应高 M_supp
    high_dolp_mask = dolp > 0.7
    if high_dolp_mask.sum() > 0:
        avg_suppress_at_high_dolp = suppress[high_dolp_mask].mean()
        checks['high_dolp_suppressed'] = avg_suppress_at_high_dolp > 0.5
        print(f"✓ 高 DoLP 区域的平均抑制: {avg_suppress_at_high_dolp:.3f} "
              f"({'✅ 通过' if checks['high_dolp_suppressed'] else '❌ 失败'})")
    else:
        checks['high_dolp_suppressed'] = None
        print("⚠️ 图像中无高 DoLP 区域")

    # 检查2: Quality Map 应该与 Suppress Mask 互补
    correlation = np.corrcoef(quality.flatten(), suppress.flatten())[0, 1]
    checks['quality_suppress_anticorrelated'] = correlation < -0.5
    print(f"✓ Quality 与 Suppress 相关性: {correlation:.3f} "
          f"({'✅ 通过' if checks['quality_suppress_anticorrelated'] else '❌ 失败'})")

    # 检查3: Quality Map 值域检查
    checks['quality_in_range'] = (quality.min() >= 0) and (quality.max() <= 1)
    print(f"✓ Quality 值域: [{quality.min():.3f}, {quality.max():.3f}] "
          f"({'✅ 通过' if checks['quality_in_range'] else '❌ 失败'})")

    return checks


def main():
    parser = argparse.ArgumentParser(description='Polar-R2D2-v2 物理诊断工具')
    parser.add_argument('--model', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--image', type=str, required=True, help='输入图像路径（Stokes 向量）')
    parser.add_argument('--output', type=str, default=None, help='输出图像路径')
    parser.add_argument('--device', type=str, default='cuda', help='设备 (cuda/cpu)')
    parser.add_argument('--no-show', action='store_true', help='不显示图像')

    args = parser.parse_args()

    # 加载模型
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = PolarR2D2V2(
        output_stride=8,
        descriptor_dim=256,
        polar_scale=1.0 / 255.0
    ).to(device)

    checkpoint = torch.load(args.model, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    print(f"✅ 模型加载完成: {args.model}")

    # TODO: 加载图像（需要根据实际数据格式实现）
    # stokes = load_stokes_from_file(args.image)

    # 示例：创建虚拟输入
    stokes = torch.randn(1, 9, 480, 640)
    print(f"⚠️ 使用虚拟输入（需要实现实际的图像加载）")

    # 诊断
    results = inspect_physics(
        model=model,
        stokes=stokes,
        save_path=args.output,
        show=not args.no_show
    )

    # 验证
    print("\n" + "="*50)
    print("物理验证结果:")
    print("="*50)
    checks = validate_physics(results)

    # 总结
    passed = sum(1 for v in checks.values() if v is True)
    total = sum(1 for v in checks.values() if v is not None)
    print(f"\n总结: {passed}/{total} 项检查通过")


if __name__ == '__main__':
    main()
