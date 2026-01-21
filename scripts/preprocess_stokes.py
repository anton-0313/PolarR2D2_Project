"""
数据预处理脚本：将 4 张偏振图像转换为 Stokes 向量
输入：(H, W, 4, 3) - 4 张偏振图像 × RGB
输出：(9, H, W) - Stokes 向量 (S0_R, S0_G, S0_B, S1_R, S1_G, S1_B, S2_R, S2_G, S2_B)
"""
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse


def compute_stokes_from_polarization_images(images: np.ndarray) -> np.ndarray:
    """
    从 4 张偏振图像计算 Stokes 向量

    Args:
        images: (H, W, 4, 3) - [I0, I45, I90, I135] × RGB

    Returns:
        stokes: (9, H, W) - [S0_R, S0_G, S0_B, S1_R, S1_G, S1_B, S2_R, S2_G, S2_B]
    """
    # 提取 4 张偏振图像
    I0 = images[:, :, 0, :]    # (H, W, 3)
    I45 = images[:, :, 1, :]
    I90 = images[:, :, 2, :]
    I135 = images[:, :, 3, :]

    # 计算 Stokes 参数
    S0 = ((I0 + I45 + I90 + I135) * 0.5).astype(np.float32)  # (H, W, 3)
    S1 = (I0 - I90).astype(np.float32)
    S2 = (I45 - I135).astype(np.float32)

    # 转换为 (9, H, W) 格式
    H, W = images.shape[:2]
    stokes = np.empty((9, H, W), dtype=np.float32)

    # 按通道填充: [S0_R, S0_G, S0_B, S1_R, S1_G, S1_B, S2_R, S2_G, S2_B]
    for c in range(3):
        stokes[c, :, :] = S0[:, :, c]
        stokes[3 + c, :, :] = S1[:, :, c]
        stokes[6 + c, :, :] = S2[:, :, c]

    return stokes


def preprocess_dataset(
    input_dir: str,
    output_dir: str,
    file_pattern: str = "*.npy"
):
    """
    批量处理数据集

    Args:
        input_dir: 输入目录（包含 .npy 文件）
        output_dir: 输出目录（保存 Stokes 向量）
        file_pattern: 文件匹配模式
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # 创建输出目录
    output_path.mkdir(parents=True, exist_ok=True)

    # 获取所有输入文件
    input_files = sorted(input_path.glob(file_pattern))
    print(f"找到 {len(input_files)} 个文件")

    # 批量处理（支持断点续传）
    for input_file in tqdm(input_files, desc="处理 Stokes 向量"):
        output_file = output_path / input_file.name

        # 跳过已处理的文件
        if output_file.exists():
            continue

        try:
            # 读取原始数据
            images = np.load(input_file)  # (H, W, 4, 3)

            # 计算 Stokes 向量
            stokes = compute_stokes_from_polarization_images(images)  # (9, H, W)

            # 保存
            np.save(output_file, stokes)

        except Exception as e:
            print(f"处理失败 {input_file.name}: {e}")

    print(f"✅ 处理完成！输出目录: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='将偏振图像转换为 Stokes 向量')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='输入目录（包含 .npy 文件）')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出目录（保存 Stokes 向量）')
    parser.add_argument('--file_pattern', type=str, default='*.npy',
                        help='文件匹配模式')

    args = parser.parse_args()

    preprocess_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        file_pattern=args.file_pattern
    )


if __name__ == '__main__':
    main()
