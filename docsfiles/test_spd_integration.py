"""
测试 SPD 数据集加载和模型推理
"""
import torch
from pathlib import Path

from src.data.spd_dataset import get_spd_dataloader
from src.models.polar_r2d2_v2_direct import PolarR2D2V2Direct


def test_spd_dataset():
    """测试 SPD 数据集加载"""
    print("=" * 60)
    print("测试 SPD 数据集加载")
    print("=" * 60)

    # 数据集路径 (根据实际情况修改)
    data_root = Path("/mnt/e/1_DATA/SPD")

    if not data_root.exists():
        print(f"❌ 数据集路径不存在: {data_root}")
        print("请先运行 download_spd_dataset.py 下载数据集")
        return

    # 创建数据加载器
    try:
        dataloader = get_spd_dataloader(
            root_dir=str(data_root),
            batch_size=2,
            img_size=(512, 512),
            num_workers=0,  # 调试时使用 0
            split='train'
        )
        print(f"✓ 数据加载器创建成功")
        print(f"  数据集大小: {len(dataloader.dataset)}")
        print(f"  批次数: {len(dataloader)}")
    except Exception as e:
        print(f"❌ 数据加载器创建失败: {e}")
        return

    # 测试加载一个批次
    print("\n" + "=" * 60)
    print("测试加载一个批次")
    print("=" * 60)

    try:
        batch = next(iter(dataloader))
        stokes = batch['stokes']
        file_ids = batch['file_id']

        print(f"✓ 批次加载成功")
        print(f"  Stokes 形状: {stokes.shape}")
        print(f"  Stokes 范围: [{stokes.min():.3f}, {stokes.max():.3f}]")
        print(f"  文件 ID: {file_ids[0]}")

        # 分析各通道
        S0 = stokes[:, 0:3, :, :]
        S1 = stokes[:, 3:6, :, :]
        S2 = stokes[:, 6:9, :, :]

        print(f"\n  S0 (光强):")
        print(f"    均值: {S0.mean():.3f}, 标准差: {S0.std():.3f}")
        print(f"  S1 (偏振):")
        print(f"    均值: {S1.mean():.3f}, 标准差: {S1.std():.3f}")
        print(f"  S2 (偏振):")
        print(f"    均值: {S2.mean():.3f}, 标准差: {S2.std():.3f}")

    except Exception as e:
        print(f"❌ 批次加载失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # 测试模型推理
    print("\n" + "=" * 60)
    print("测试模型推理")
    print("=" * 60)

    try:
        model = PolarR2D2V2Direct(
            output_stride=8,
            descriptor_dim=256,
            use_instance_norm=True
        )
        model.eval()

        print(f"✓ 模型创建成功")
        print(f"  参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

        # 推理
        with torch.no_grad():
            outputs = model(stokes)

        print(f"\n✓ 推理成功")
        print(f"  输出键: {list(outputs.keys())}")
        print(f"  Detection 形状: {outputs['detection'].shape}")
        print(f"  Reliability 形状: {outputs['reliability'].shape}")
        print(f"  Descriptors 形状: {outputs['descriptors'].shape}")
        print(f"  Final Score 形状: {outputs['final_score'].shape}")

        # 检查输出范围
        print(f"\n  Detection 范围: [{outputs['detection'].min():.3f}, {outputs['detection'].max():.3f}]")
        print(f"  Reliability 范围: [{outputs['reliability'].min():.3f}, {outputs['reliability'].max():.3f}]")
        print(f"  Final Score 范围: [{outputs['final_score'].min():.3f}, {outputs['final_score'].max():.3f}]")

    except Exception as e:
        print(f"❌ 模型推理失败: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n" + "=" * 60)
    print("✓ 所有测试通过!")
    print("=" * 60)


if __name__ == "__main__":
    test_spd_dataset()
