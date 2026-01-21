"""
数据集划分脚本：将数据集划分为训练集、验证集和测试集
"""
import numpy as np
from pathlib import Path
import shutil
import argparse
from tqdm import tqdm


def split_dataset(
    input_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42
):
    """
    划分数据集

    Args:
        input_dir: 输入目录（包含所有 .npy 文件）
        output_dir: 输出目录（将创建 train/val/test 子目录）
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        seed: 随机种子
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "比例之和必须为 1.0"

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # 获取所有文件
    all_files = sorted(input_path.glob("*.npy"))
    total_files = len(all_files)

    if total_files == 0:
        raise FileNotFoundError(f"未找到 .npy 文件: {input_dir}")

    print(f"找到 {total_files} 个文件")

    # 设置随机种子
    np.random.seed(seed)

    # 随机打乱
    indices = np.random.permutation(total_files)

    # 计算划分点
    train_end = int(total_files * train_ratio)
    val_end = train_end + int(total_files * val_ratio)

    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    print(f"\n数据集划分:")
    print(f"  训练集: {len(train_indices)} 个 ({len(train_indices)/total_files*100:.1f}%)")
    print(f"  验证集: {len(val_indices)} 个 ({len(val_indices)/total_files*100:.1f}%)")
    print(f"  测试集: {len(test_indices)} 个 ({len(test_indices)/total_files*100:.1f}%)")

    # 创建输出目录
    train_dir = output_path / "train"
    val_dir = output_path / "val"
    test_dir = output_path / "test"

    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    # 复制文件
    def copy_files(indices, target_dir, split_name):
        print(f"\n复制 {split_name} 文件...")
        for idx in tqdm(indices):
            src_file = all_files[idx]
            dst_file = target_dir / src_file.name
            shutil.copy2(src_file, dst_file)

    copy_files(train_indices, train_dir, "训练集")
    copy_files(val_indices, val_dir, "验证集")
    copy_files(test_indices, test_dir, "测试集")

    # 保存划分信息
    split_info = {
        'total_files': total_files,
        'train_files': len(train_indices),
        'val_files': len(val_indices),
        'test_files': len(test_indices),
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
        'test_ratio': test_ratio,
        'seed': seed
    }

    info_file = output_path / "split_info.txt"
    with open(info_file, 'w') as f:
        f.write("数据集划分信息\n")
        f.write("=" * 50 + "\n")
        for key, value in split_info.items():
            f.write(f"{key}: {value}\n")

    print(f"\n✅ 数据集划分完成！")
    print(f"输出目录: {output_path}")
    print(f"  - train/: {len(train_indices)} 个文件")
    print(f"  - val/: {len(val_indices)} 个文件")
    print(f"  - test/: {len(test_indices)} 个文件")
    print(f"  - split_info.txt: 划分信息")


def create_symlinks(
    input_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42
):
    """
    使用符号链接划分数据集（节省空间）

    Args:
        input_dir: 输入目录（包含所有 .npy 文件）
        output_dir: 输出目录（将创建 train/val/test 子目录）
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        seed: 随机种子
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "比例之和必须为 1.0"

    input_path = Path(input_dir).resolve()  # 获取绝对路径
    output_path = Path(output_dir)

    # 获取所有文件
    all_files = sorted(input_path.glob("*.npy"))
    total_files = len(all_files)

    if total_files == 0:
        raise FileNotFoundError(f"未找到 .npy 文件: {input_dir}")

    print(f"找到 {total_files} 个文件")

    # 设置随机种子
    np.random.seed(seed)

    # 随机打乱
    indices = np.random.permutation(total_files)

    # 计算划分点
    train_end = int(total_files * train_ratio)
    val_end = train_end + int(total_files * val_ratio)

    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    print(f"\n数据集划分:")
    print(f"  训练集: {len(train_indices)} 个 ({len(train_indices)/total_files*100:.1f}%)")
    print(f"  验证集: {len(val_indices)} 个 ({len(val_indices)/total_files*100:.1f}%)")
    print(f"  测试集: {len(test_indices)} 个 ({len(test_indices)/total_files*100:.1f}%)")

    # 创建输出目录
    train_dir = output_path / "train"
    val_dir = output_path / "val"
    test_dir = output_path / "test"

    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    # 创建符号链接
    def create_links(indices, target_dir, split_name):
        print(f"\n创建 {split_name} 符号链接...")
        for idx in tqdm(indices):
            src_file = all_files[idx]
            dst_file = target_dir / src_file.name
            if dst_file.exists():
                dst_file.unlink()
            dst_file.symlink_to(src_file)

    create_links(train_indices, train_dir, "训练集")
    create_links(val_indices, val_dir, "验证集")
    create_links(test_indices, test_dir, "测试集")

    # 保存划分信息
    split_info = {
        'total_files': total_files,
        'train_files': len(train_indices),
        'val_files': len(val_indices),
        'test_files': len(test_indices),
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
        'test_ratio': test_ratio,
        'seed': seed,
        'method': 'symlink'
    }

    info_file = output_path / "split_info.txt"
    with open(info_file, 'w') as f:
        f.write("数据集划分信息（符号链接）\n")
        f.write("=" * 50 + "\n")
        for key, value in split_info.items():
            f.write(f"{key}: {value}\n")

    print(f"\n✅ 数据集划分完成（使用符号链接）！")
    print(f"输出目录: {output_path}")
    print(f"  - train/: {len(train_indices)} 个链接")
    print(f"  - val/: {len(val_indices)} 个链接")
    print(f"  - test/: {len(test_indices)} 个链接")
    print(f"  - split_info.txt: 划分信息")


def main():
    parser = argparse.ArgumentParser(description='划分数据集为训练/验证/测试集')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='输入目录（包含所有 .npy 文件）')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出目录（将创建 train/val/test 子目录）')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                        help='训练集比例（默认 0.8）')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                        help='验证集比例（默认 0.1）')
    parser.add_argument('--test_ratio', type=float, default=0.1,
                        help='测试集比例（默认 0.1）')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子（默认 42）')
    parser.add_argument('--use_symlink', action='store_true',
                        help='使用符号链接而不是复制文件（节省空间）')

    args = parser.parse_args()

    if args.use_symlink:
        create_symlinks(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed
        )
    else:
        split_dataset(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed
        )


if __name__ == '__main__':
    main()
