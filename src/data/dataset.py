"""
偏振数据集加载器 - 支持预计算Stokes向量
"""
import torch
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path
from typing import Dict, List


class PolarDataset(Dataset):
    """
    加载预计算的Stokes向量 (.npy格式)
    输入格式: (H, W, 4, 3) - [S0, S1, S2, S3] x [R, G, B]
    输出格式: (9, H, W) - [S0_R, S0_G, S0_B, S1_R, S1_G, S1_B, S2_R, S2_G, S2_B]
    """

    def __init__(self, root_dir: str, img_size: int = 512):
        self.root_dir = Path(root_dir)
        self.img_size = img_size

        # 扫描所有.npy文件
        self.file_list = sorted(self.root_dir.glob("*.npy"))

        if len(self.file_list) == 0:
            raise FileNotFoundError(f"未找到.npy文件: {self.root_dir}")

        print(f"[PolarDataset] 加载 {len(self.file_list)} 个Stokes文件")

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        file_path = self.file_list[idx]

        # 加载 (H, W, 4, 3)
        data = np.load(str(file_path))  # (H, W, 4, 3)

        # 提取S0, S1, S2 (丢弃S3)
        S0 = data[:, :, 0, :]  # (H, W, 3)
        S1 = data[:, :, 1, :]  # (H, W, 3)
        S2 = data[:, :, 2, :]  # (H, W, 3)

        # 转换为 (C, H, W)
        S0 = torch.from_numpy(S0).permute(2, 0, 1).float()  # (3, H, W)
        S1 = torch.from_numpy(S1).permute(2, 0, 1).float()
        S2 = torch.from_numpy(S2).permute(2, 0, 1).float()

        # 统一归一化: 基于S0计算缩放因子,应用到所有分量
        scale = 1.0
        if S0.max() > 1.0:
            scale = 1.0 / 255.0

        S0 = S0 * scale  # [0, 1]
        S1 = S1 * scale  # [-1, 1]
        S2 = S2 * scale  # [-1, 1]

        # 拼接: [S0_RGB, S1_RGB, S2_RGB]
        stokes = torch.cat([S0, S1, S2], dim=0)  # (9, H, W)

        # Resize
        if stokes.shape[1] != self.img_size or stokes.shape[2] != self.img_size:
            stokes = torch.nn.functional.interpolate(
                stokes.unsqueeze(0),
                size=(self.img_size, self.img_size),
                mode='bilinear',
                align_corners=False
            ).squeeze(0)

        return {
            'stokes': stokes,
            'path': str(file_path)
        }


def get_dataloader(
    root_dir: str,
    batch_size: int = 4,
    img_size: int = 512,
    num_workers: int = 4,
    shuffle: bool = True
) -> torch.utils.data.DataLoader:
    """创建数据加载器"""
    dataset = PolarDataset(root_dir=root_dir, img_size=img_size)

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
