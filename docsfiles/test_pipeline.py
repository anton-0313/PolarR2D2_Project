"""
测试完整数据管道: Dataset -> Preprocessor -> Model
"""
import torch
from pathlib import Path

from src.data.dataset import get_dataloader
from src.models.polar_r2d2_v2 import PolarR2D2V2


def test_pipeline():
    """测试完整数据管道"""
    print("=" * 60)
    print("测试 SPD 数据集 -> PolarR2D2V2 管道")
    print("=" * 60)

    # 数据集路径
    data_root = "/mnt/d/1_MuchTrainingData/trichromatic/denoised"

    if not Path(data_root).exists():
        print(f"❌ 数据集路径不存在: {data_root}")
        print("请修改路径或下载数据集")
        return

    # 创建数据加载器
    print("\n[1/3] 创建数据加载器...")
    try:
        dataloader = get_dataloader(
            root_dir=data_root,
            batch_size=2,
            img_size=512,
            num_workers=0,
            shuffle=False
        )
        print(f"✓ 数据集大小: {len(dataloader.dataset)}")
        print(f"✓ 批次数: {len(dataloader)}")
    except Exception as e:
        print(f"❌ 失败: {e}")
        return

    # 加载一个批次
    print("\n[2/3] 加载批次数据...")
    try:
        batch = next(iter(dataloader))
        stokes = batch['stokes']
        paths = batch['path']

        print(f"✓ Stokes 形状: {stokes.shape}")
        print(f"✓ Stokes 范围: [{stokes.min():.3f}, {stokes.max():.3f}]")
        print(f"✓ 文件: {Path(paths[0]).name}")

        # 分析通道
        S0 = stokes[:, 0:3, :, :]
        S1 = stokes[:, 3:6, :, :]
        S2 = stokes[:, 6:9, :, :]

        print(f"\n  通道统计:")
        print(f"  S0: mean={S0.mean():.3f}, std={S0.std():.3f}")
        print(f"  S1: mean={S1.mean():.3f}, std={S1.std():.3f}")
        print(f"  S2: mean={S2.mean():.3f}, std={S2.std():.3f}")

    except Exception as e:
        print(f"❌ 失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # 模型推理
    print("\n[3/3] 模型推理...")
    try:
        model = PolarR2D2V2(
            output_stride=8,
            descriptor_dim=256,
            use_instance_norm=True
        )
        model.eval()

        print(f"✓ 模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

        # 推理
        with torch.no_grad():
            outputs = model(batch)

        print(f"\n✓ 推理成功")
        print(f"  输出键: {list(outputs.keys())}")
        print(f"  Detection: {outputs['detection'].shape}")
        print(f"  Reliability: {outputs['reliability'].shape}")
        print(f"  Descriptors: {outputs['descriptors'].shape}")
        print(f"  Final Score: {outputs['final_score'].shape}")

        # 检查输出范围
        print(f"\n  输出范围:")
        print(f"  Detection: [{outputs['detection'].min():.3f}, {outputs['detection'].max():.3f}]")
        print(f"  Reliability: [{outputs['reliability'].min():.3f}, {outputs['reliability'].max():.3f}]")
        print(f"  Final Score: [{outputs['final_score'].min():.3f}, {outputs['final_score'].max():.3f}]")

    except Exception as e:
        print(f"❌ 失败: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n" + "=" * 60)
    print("✓ 完整管道测试通过!")
    print("=" * 60)
    print("\n下一步:")
    print("1. 实现损失函数 (SuperPoint-style)")
    print("2. 实现训练循环")
    print("3. 添加可视化工具")


if __name__ == "__main__":
    test_pipeline()
