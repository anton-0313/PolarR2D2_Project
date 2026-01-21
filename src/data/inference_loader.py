"""
推理数据加载器 - 处理 Raw → Stokes 的转换
用途：让 export_features.py 能够处理实际的输入数据
"""
import torch
import numpy as np
from pathlib import Path
from typing import Union, Tuple, Optional
import cv2


class InferenceLoader:
    """
    推理数据加载器

    支持的输入格式：
    1. .npy 文件 - 预计算的 Stokes 向量 (9, H, W)
    2. .npz 文件 - 包含 'stokes' 键的压缩文件
    3. 四张偏振图像 - I0.png, I45.png, I90.png, I135.png
    """

    def __init__(self, device: torch.device = torch.device('cpu')):
        self.device = device

    def load_from_npy(self, npy_path: str) -> torch.Tensor:
        """
        从 .npy 文件加载预计算的 Stokes 向量

        Args:
            npy_path: .npy 文件路径

        Returns:
            stokes: (1, 9, H, W) Stokes 张量
        """
        stokes = np.load(npy_path)  # (9, H, W) or (1, 9, H, W)

        # 确保是 4D 张量
        if stokes.ndim == 3:
            stokes = stokes[np.newaxis, ...]  # (1, 9, H, W)

        # 转换为 torch.Tensor
        stokes = torch.from_numpy(stokes).float().to(self.device)

        return stokes

    def load_from_npz(self, npz_path: str) -> torch.Tensor:
        """
        从 .npz 文件加载 Stokes 向量

        Args:
            npz_path: .npz 文件路径

        Returns:
            stokes: (1, 9, H, W) Stokes 张量
        """
        data = np.load(npz_path)

        if 'stokes' not in data:
            raise ValueError(f"❌ .npz 文件缺少 'stokes' 键: {npz_path}")

        stokes = data['stokes']

        # 确保是 4D 张量
        if stokes.ndim == 3:
            stokes = stokes[np.newaxis, ...]

        stokes = torch.from_numpy(stokes).float().to(self.device)

        return stokes

    def load_from_polarization_images(
        self,
        I0_path: str,
        I45_path: str,
        I90_path: str,
        I135_path: str
    ) -> torch.Tensor:
        """
        从四张偏振图像计算 Stokes 向量

        Args:
            I0_path: 0° 偏振图像路径
            I45_path: 45° 偏振图像路径
            I90_path: 90° 偏振图像路径
            I135_path: 135° 偏振图像路径

        Returns:
            stokes: (1, 9, H, W) Stokes 张量
        """
        # 读取图像
        I0 = cv2.imread(I0_path, cv2.IMREAD_COLOR)
        I45 = cv2.imread(I45_path, cv2.IMREAD_COLOR)
        I90 = cv2.imread(I90_path, cv2.IMREAD_COLOR)
        I135 = cv2.imread(I135_path, cv2.IMREAD_COLOR)

        if any(img is None for img in [I0, I45, I90, I135]):
            raise ValueError("❌ 无法读取偏振图像")

        # BGR → RGB
        I0 = cv2.cvtColor(I0, cv2.COLOR_BGR2RGB)
        I45 = cv2.cvtColor(I45, cv2.COLOR_BGR2RGB)
        I90 = cv2.cvtColor(I90, cv2.COLOR_BGR2RGB)
        I135 = cv2.cvtColor(I135, cv2.COLOR_BGR2RGB)

        # 归一化到 [0, 1]
        I0 = I0.astype(np.float32) / 255.0
        I45 = I45.astype(np.float32) / 255.0
        I90 = I90.astype(np.float32) / 255.0
        I135 = I135.astype(np.float32) / 255.0

        # 计算 Stokes 向量
        # S0 = (I0 + I45 + I90 + I135) / 2
        # S1 = I0 - I90
        # S2 = I45 - I135
        S0 = (I0 + I45 + I90 + I135) / 2.0  # (H, W, 3)
        S1 = I0 - I90                        # (H, W, 3)
        S2 = I45 - I135                      # (H, W, 3)

        # 转换为 (C, H, W) 格式
        S0 = np.transpose(S0, (2, 0, 1))  # (3, H, W)
        S1 = np.transpose(S1, (2, 0, 1))  # (3, H, W)
        S2 = np.transpose(S2, (2, 0, 1))  # (3, H, W)

        # 拼接为 (9, H, W)
        stokes = np.concatenate([S0, S1, S2], axis=0)  # (9, H, W)

        # 添加 batch 维度
        stokes = stokes[np.newaxis, ...]  # (1, 9, H, W)

        # 转换为 torch.Tensor
        stokes = torch.from_numpy(stokes).float().to(self.device)

        return stokes

    def load_from_directory(self, image_dir: str, image_name: str) -> torch.Tensor:
        """
        从目录加载图像（自动检测格式）

        支持的格式：
        1. {image_name}.npy - 预计算的 Stokes 向量
        2. {image_name}.npz - 压缩的 Stokes 向量
        3. {image_name}_I0.png, {image_name}_I45.png, ... - 四张偏振图像

        Args:
            image_dir: 图像目录
            image_name: 图像名称（不含扩展名）

        Returns:
            stokes: (1, 9, H, W) Stokes 张量
        """
        image_dir = Path(image_dir)

        # 尝试 .npy
        npy_path = image_dir / f"{image_name}.npy"
        if npy_path.exists():
            return self.load_from_npy(str(npy_path))

        # 尝试 .npz
        npz_path = image_dir / f"{image_name}.npz"
        if npz_path.exists():
            return self.load_from_npz(str(npz_path))

        # 尝试四张偏振图像
        I0_path = image_dir / f"{image_name}_I0.png"
        I45_path = image_dir / f"{image_name}_I45.png"
        I90_path = image_dir / f"{image_name}_I90.png"
        I135_path = image_dir / f"{image_name}_I135.png"

        if all(p.exists() for p in [I0_path, I45_path, I90_path, I135_path]):
            return self.load_from_polarization_images(
                str(I0_path), str(I45_path), str(I90_path), str(I135_path)
            )

        # 如果都不存在，抛出错误
        raise FileNotFoundError(
            f"❌ 无法找到图像: {image_name}\n"
            f"支持的格式:\n"
            f"  1. {image_name}.npy\n"
            f"  2. {image_name}.npz\n"
            f"  3. {image_name}_I0.png, {image_name}_I45.png, {image_name}_I90.png, {image_name}_I135.png"
        )

    def load(self, path: str) -> torch.Tensor:
        """
        通用加载接口（自动检测格式）

        Args:
            path: 文件路径或目录路径

        Returns:
            stokes: (1, 9, H, W) Stokes 张量
        """
        path = Path(path)

        # 如果是文件
        if path.is_file():
            if path.suffix == '.npy':
                return self.load_from_npy(str(path))
            elif path.suffix == '.npz':
                return self.load_from_npz(str(path))
            else:
                raise ValueError(f"❌ 不支持的文件格式: {path.suffix}")

        # 如果是目录，尝试加载
        elif path.is_dir():
            # 假设目录名就是图像名
            image_name = path.name
            return self.load_from_directory(str(path.parent), image_name)

        else:
            raise FileNotFoundError(f"❌ 路径不存在: {path}")


def get_image_list(image_dir: str) -> list:
    """
    获取目录中的图像列表

    Args:
        image_dir: 图像目录

    Returns:
        image_names: 图像名称列表（不含扩展名）
    """
    image_dir = Path(image_dir)
    image_names = set()

    # 查找 .npy 文件
    for npy_file in image_dir.glob('*.npy'):
        image_names.add(npy_file.stem)

    # 查找 .npz 文件
    for npz_file in image_dir.glob('*.npz'):
        image_names.add(npz_file.stem)

    # 查找四张偏振图像
    for I0_file in image_dir.glob('*_I0.png'):
        image_name = I0_file.stem.replace('_I0', '')
        # 检查是否有完整的四张图
        if all((image_dir / f"{image_name}_I{angle}.png").exists()
               for angle in ['0', '45', '90', '135']):
            image_names.add(image_name)

    return sorted(list(image_names))


# 使用示例
if __name__ == '__main__':
    loader = InferenceLoader(device=torch.device('cuda'))

    # 示例1: 加载 .npy 文件
    # stokes = loader.load('data/test.npy')

    # 示例2: 加载四张偏振图像
    # stokes = loader.load_from_polarization_images(
    #     'data/test_I0.png',
    #     'data/test_I45.png',
    #     'data/test_I90.png',
    #     'data/test_I135.png'
    # )

    # 示例3: 自动检测格式
    # stokes = loader.load('data/test.npy')

    print("✅ InferenceLoader 已就绪")
