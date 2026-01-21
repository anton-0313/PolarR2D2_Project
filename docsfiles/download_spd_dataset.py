"""
下载并整理Princeton Spectro-polarimetric Dataset
目标目录: E:\1_DATA\SPD
"""

import os
import sys
from pathlib import Path
import shutil

def download_spd_dataset():
    """下载SPD数据集"""

    # 目标目录 (Windows路径)
    target_dir = Path("E:/1_DATA/SPD")

    # 在WSL中转换为 /mnt/e/1_DATA/SPD
    if sys.platform.startswith('linux'):
        target_dir = Path("/mnt/e/1_DATA/SPD")

    print(f"目标目录: {target_dir}")

    # 创建目录
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"✓ 目录已创建: {target_dir}")

    # 方法1: 使用huggingface_hub下载
    try:
        from huggingface_hub import snapshot_download

        print("\n开始下载数据集...")
        print("数据集: jyj7913/spectro-polarimetric")
        print("这可能需要一些时间，请耐心等待...")

        dataset_path = snapshot_download(
            repo_id="jyj7913/spectro-polarimetric",
            repo_type="dataset",
            local_dir=str(target_dir),
            local_dir_use_symlinks=False
        )

        print(f"\n✓ 数据集下载完成: {dataset_path}")

    except ImportError:
        print("\n错误: 未安装 huggingface_hub")
        print("请运行: pip install huggingface_hub")
        print("\n或者使用方法2: git lfs")
        print("1. 安装 git-lfs: sudo apt-get install git-lfs")
        print("2. 初始化: git lfs install")
        print(f"3. 克隆: git clone https://huggingface.co/datasets/jyj7913/spectro-polarimetric {target_dir}")
        return

    # 检查下载的文件
    print("\n检查下载的文件...")
    files = list(target_dir.rglob("*"))
    print(f"总文件数: {len(files)}")

    # 显示目录结构
    print("\n目录结构:")
    for item in sorted(target_dir.iterdir())[:10]:
        if item.is_dir():
            print(f"  📁 {item.name}/")
        else:
            size_mb = item.stat().st_size / (1024*1024)
            print(f"  📄 {item.name} ({size_mb:.2f} MB)")

    if len(list(target_dir.iterdir())) > 10:
        print(f"  ... 还有 {len(list(target_dir.iterdir())) - 10} 个文件/目录")

    print("\n✓ 下载完成!")
    return target_dir


def organize_dataset(dataset_dir):
    """整理数据集格式以适配PolarFeatureNet"""

    print("\n开始整理数据集格式...")

    # 创建标准目录结构
    organized_dir = dataset_dir / "organized"
    organized_dir.mkdir(exist_ok=True)

    for split in ['train', 'val', 'test']:
        (organized_dir / split / 'rgb').mkdir(parents=True, exist_ok=True)
        (organized_dir / split / 'dolp').mkdir(parents=True, exist_ok=True)
        (organized_dir / split / 'aolp').mkdir(parents=True, exist_ok=True)

    print(f"✓ 创建标准目录结构: {organized_dir}")

    # 注意: 具体的整理逻辑需要根据实际下载的数据集结构来调整
    print("\n提示: 数据集整理需要根据实际文件结构进行")
    print("请先查看下载的数据集结构，然后调整整理脚本")

    return organized_dir


if __name__ == "__main__":
    print("="*60)
    print("Princeton Spectro-polarimetric Dataset 下载工具")
    print("="*60)

    # 下载数据集
    dataset_dir = download_spd_dataset()

    if dataset_dir:
        # 整理数据集
        # organized_dir = organize_dataset(dataset_dir)

        print("\n" + "="*60)
        print("下载完成!")
        print("="*60)
        print(f"\n数据集位置: {dataset_dir}")
        print("\n下一步:")
        print("1. 查看数据集结构")
        print("2. 根据实际结构调整数据加载代码")
        print("3. 修改 PolarFeatureDataset 以适配新数据集")
