"""
数据集准备脚本
功能: 划分训练/验证/测试集,过滤问题数据,生成split文件
"""
import numpy as np
import pandas as pd
from pathlib import Path
import json
from typing import List, Dict
import argparse


# Hyperspectral黑名单 (根据README)
HYPERSPECTRAL_BLACKLIST = [
    89, 112,  # 测量错误
    1, 29, 32, 47, 52, 59, 60, 61, 62, 201, 205, 269, 294, 307, 308,  # 偏振失准
    223, 229, 285, 292, 293, 295, 306, 309, 310  # 场景运动
]


def check_data_integrity(data_path: Path) -> Dict:
    """检查单个数据文件的完整性"""
    try:
        data = np.load(str(data_path))

        # 检查形状
        if len(data.shape) != 4:
            return {'valid': False, 'reason': f'Invalid shape: {data.shape}'}

        # 检查NaN/Inf
        if np.isnan(data).any():
            return {'valid': False, 'reason': 'Contains NaN'}
        if np.isinf(data).any():
            return {'valid': False, 'reason': 'Contains Inf'}

        # 检查Stokes物理约束: S0^2 >= S1^2 + S2^2 + S3^2
        S0 = data[:, :, 0, :]
        S1 = data[:, :, 1, :]
        S2 = data[:, :, 2, :]
        S3 = data[:, :, 3, :]

        constraint = S0**2 >= (S1**2 + S2**2 + S3**2 - 1e-6)  # 允许小误差
        violation_ratio = (~constraint).sum() / constraint.size

        if violation_ratio > 0.01:  # 超过1%违反物理约束
            return {
                'valid': False,
                'reason': f'Physics constraint violation: {violation_ratio:.2%}'
            }

        return {
            'valid': True,
            'shape': data.shape,
            'range': [float(data.min()), float(data.max())],
            'violation_ratio': float(violation_ratio)
        }

    except Exception as e:
        return {'valid': False, 'reason': f'Load error: {str(e)}'}


def prepare_trichromatic_splits(
    data_root: Path,
    output_dir: Path,
    train_ratio: float = 0.79,
    val_ratio: float = 0.10
):
    """准备Trichromatic数据集划分"""
    print("=" * 60)
    print("准备 Trichromatic 数据集划分")
    print("=" * 60)

    # 扫描denoised目录
    denoised_dir = data_root / 'trichromatic' / 'denoised'
    all_files = sorted(denoised_dir.glob('*.npy'))

    print(f"\n找到 {len(all_files)} 个文件")

    # 数据完整性检查
    print("\n检查数据完整性...")
    valid_files = []
    invalid_files = []

    for i, file_path in enumerate(all_files):
        if i % 100 == 0:
            print(f"  进度: {i}/{len(all_files)}")

        result = check_data_integrity(file_path)
        if result['valid']:
            valid_files.append(file_path.stem)
        else:
            invalid_files.append((file_path.stem, result['reason']))

    print(f"\n✓ 有效文件: {len(valid_files)}")
    print(f"✗ 无效文件: {len(invalid_files)}")

    if invalid_files:
        print("\n无效文件列表:")
        for file_id, reason in invalid_files[:10]:
            print(f"  {file_id}: {reason}")
        if len(invalid_files) > 10:
            print(f"  ... 还有 {len(invalid_files) - 10} 个")

    # 划分数据集
    np.random.seed(42)
    np.random.shuffle(valid_files)

    n_total = len(valid_files)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_files = valid_files[:n_train]
    val_files = valid_files[n_train:n_train + n_val]
    test_files = valid_files[n_train + n_val:]

    print(f"\n数据集划分:")
    print(f"  训练集: {len(train_files)} ({len(train_files)/n_total:.1%})")
    print(f"  验证集: {len(val_files)} ({len(val_files)/n_total:.1%})")
    print(f"  测试集: {len(test_files)} ({len(test_files)/n_total:.1%})")

    # 保存split文件
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'trichromatic_train.txt', 'w') as f:
        f.write('\n'.join(train_files))

    with open(output_dir / 'trichromatic_val.txt', 'w') as f:
        f.write('\n'.join(val_files))

    with open(output_dir / 'trichromatic_test.txt', 'w') as f:
        f.write('\n'.join(test_files))

    # 保存统计信息
    stats = {
        'total_files': len(all_files),
        'valid_files': len(valid_files),
        'invalid_files': len(invalid_files),
        'train_size': len(train_files),
        'val_size': len(val_files),
        'test_size': len(test_files),
        'invalid_list': invalid_files
    }

    with open(output_dir / 'trichromatic_stats.json', 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"\n✓ Split文件已保存到: {output_dir}")


def prepare_hyperspectral_splits(
    data_root: Path,
    output_dir: Path,
    train_ratio: float = 0.79,
    val_ratio: float = 0.11
):
    """准备Hyperspectral数据集划分 (过滤黑名单)"""
    print("\n" + "=" * 60)
    print("准备 Hyperspectral 数据集划分")
    print("=" * 60)

    # 扫描denoised目录
    denoised_dir = data_root / 'hyperspectral' / 'denoised'
    all_files = sorted(denoised_dir.glob('*.npy'))

    print(f"\n找到 {len(all_files)} 个文件")
    print(f"黑名单: {len(HYPERSPECTRAL_BLACKLIST)} 个场景")

    # 过滤黑名单
    valid_files = []
    blacklisted_files = []

    for file_path in all_files:
        file_id = int(file_path.stem)
        if file_id in HYPERSPECTRAL_BLACKLIST:
            blacklisted_files.append(file_path.stem)
        else:
            # 数据完整性检查
            result = check_data_integrity(file_path)
            if result['valid']:
                valid_files.append(file_path.stem)

    print(f"\n✓ 有效文件: {len(valid_files)}")
    print(f"✗ 黑名单过滤: {len(blacklisted_files)}")

    # 划分数据集
    np.random.seed(42)
    np.random.shuffle(valid_files)

    n_total = len(valid_files)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_files = valid_files[:n_train]
    val_files = valid_files[n_train:n_train + n_val]
    test_files = valid_files[n_train + n_val:]

    print(f"\n数据集划分:")
    print(f"  训练集: {len(train_files)} ({len(train_files)/n_total:.1%})")
    print(f"  验证集: {len(val_files)} ({len(val_files)/n_total:.1%})")
    print(f"  测试集: {len(test_files)} ({len(test_files)/n_total:.1%})")

    # 保存split文件
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'hyperspectral_train.txt', 'w') as f:
        f.write('\n'.join(train_files))

    with open(output_dir / 'hyperspectral_val.txt', 'w') as f:
        f.write('\n'.join(val_files))

    with open(output_dir / 'hyperspectral_test.txt', 'w') as f:
        f.write('\n'.join(test_files))

    # 保存统计信息
    stats = {
        'total_files': len(all_files),
        'blacklisted': len(blacklisted_files),
        'valid_files': len(valid_files),
        'train_size': len(train_files),
        'val_size': len(val_files),
        'test_size': len(test_files),
        'blacklist': HYPERSPECTRAL_BLACKLIST
    }

    with open(output_dir / 'hyperspectral_stats.json', 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"\n✓ Split文件已保存到: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='准备数据集划分')
    parser.add_argument('--data_root', type=str,
                        default='/mnt/d/1_MuchData_New',
                        help='数据集根目录')
    parser.add_argument('--output_dir', type=str,
                        default='data/splits',
                        help='输出目录')
    parser.add_argument('--dataset', type=str,
                        choices=['trichromatic', 'hyperspectral', 'both'],
                        default='both',
                        help='处理哪个数据集')

    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)

    if not data_root.exists():
        print(f"❌ 数据集路径不存在: {data_root}")
        return

    if args.dataset in ['trichromatic', 'both']:
        prepare_trichromatic_splits(data_root, output_dir)

    if args.dataset in ['hyperspectral', 'both']:
        prepare_hyperspectral_splits(data_root, output_dir)

    print("\n" + "=" * 60)
    print("✓ 数据集准备完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
