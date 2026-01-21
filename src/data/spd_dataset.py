"""
Princeton Spectro-Polarimetric Dataset 加载器
处理 Stokes numpy 文件 (H, W, 4, 3) 格式
"""
import torch
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple


class SPDDataset(Dataset):
    """
    Princeton Spectro-Polarimetric Dataset

    数据格式: (H, W, 4, 3)
    - H, W: 空间维度
    - 4: Stokes 轴 (S0, S1, S2, S3)
    - 3: 光谱轴 (R, G, B)
    """

    def __init__(
        self,
        root_dir: str,
        split: str = 'train',
        img_size: Tuple[int, int] = (512, 512),
        use_s3: bool = False
    ):
        """
        Args:
            root_dir: 数据根目录
            split: 'train', 'val', 或 'test'
            img_size: 目标图像大小 (H, W)
            use_s3: 是否使用 S3 (圆偏振,通常为 False)
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.img_size = img_size
        self.use_s3 = use_s3

        # 查找所有 .npy 文件
        self.file_list = self._find_stokes_files()

        print(f"[SPDDataset] {split}: {len(self.file_list)} 个 Stokes 文件")

    def _find_stokes_files(self) -> List[Path]:
        """查找所有 Stokes .npy 文件"""
        # 尝试多种可能的目录结构
        search_patterns = [
            f"{self.split}/**/*.npy",
            f"original/**/*.npy",
            f"denoised/**/*.npy",
            "**/*.npy"
        ]

        files = []
        for pattern in search_patterns:
            found = list(self.root_dir.glob(pattern))
            if found:
                files.extend(found)
                break

        return sorted(files)

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        返回:
            stokes: (9, H, W) 或 (12, H, W) 如果 use_s3=True
        """
        # 加载 Stokes numpy 文件
        stokes_path = self.file_list[idx]
        stokes_data = np.load(str(stokes_path))  # (H, W, 4, 3)

        # 验证形状
        assert stokes_data.ndim == 4, f"期望 4D 数组,得到 {stokes_data.ndim}D"
        assert stokes_data.shape[2] == 4, f"期望 4 个 Stokes 分量,得到 {stokes_data.shape[2]}"
        assert stokes_data.shape[3] == 3, f"期望 3 个光谱通道,得到 {stokes_data.shape[3]}"

        H, W, _, _ = stokes_data.shape

        # 提取 Stokes 分量
        S0 = stokes_data[:, :, 0, :]  # (H, W, 3)
        S1 = stokes_data[:, :, 1, :]  # (H, W, 3)
        S2 = stokes_data[:, :, 2, :]  # (H, W, 3)
        S3 = stokes_data[:, :, 3, :]  # (H, W, 3)

        # 转换为 (C, H, W) 格式
        S0 = torch.from_numpy(S0).permute(2, 0, 1).float()  # (3, H, W)
        S1 = torch.from_numpy(S1).permute(2, 0, 1).float()  # (3, H, W)
        S2 = torch.from_numpy(S2).permute(2, 0, 1).float()  # (3, H, W)

        # 归一化处理
        # S0: 光强,归一化到 [0, 1]
        S0 = self._normalize_intensity(S0)

        # S1/S2: 偏振差,归一化到 [-1, 1]
        S1 = self._normalize_polarization(S1)
        S2 = self._normalize_polarization(S2)

        # 拼接: [S0_R, S0_G, S0_B, S1_R, S1_G, S1_B, S2_R, S2_G, S2_B]
        if self.use_s3:
            S3 = torch.from_numpy(S3).permute(2, 0, 1).float()
            S3 = self._normalize_polarization(S3)
            stokes = torch.cat([S0, S1, S2, S3], dim=0)  # (12, H, W)
        else:
            stokes = torch.cat([S0, S1, S2], dim=0)  # (9, H, W)

        # Resize 到目标大小
        if (H, W) != self.img_size:
            stokes = torch.nn.functional.interpolate(
                stokes.unsqueeze(0),
                size=self.img_size,
                mode='bilinear',
                align_corners=False
            ).squeeze(0)

        return {
            'stokes': stokes,
            'file_id': stokes_path.stem
        }

    def _normalize_intensity(self, S0: torch.Tensor) -> torch.Tensor:
        """归一化光强到 [0, 1]"""
        S0_min = S0.min()
        S0_max = S0.max()
        if S0_max > S0_min:
            S0 = (S0 - S0_min) / (S0_max - S0_min)
        return S0

    def _normalize_polarization(self, S: torch.Tensor) -> torch.Tensor:
        """归一化偏振分量到 [-1, 1]"""
        S_min = S.min()
        S_max = S.max()
        if S_max > S_min:
            S = 2.0 * (S - S_min) / (S_max - S_min) - 1.0
        return S


def get_spd_dataloader(
    root_dir: str,
    batch_size: int = 4,
    img_size: Tuple[int, int] = (512, 512),
    num_workers: int = 4,
    split: str = 'train'
) -> torch.utils.data.DataLoader:
    """
    创建 SPD 数据加载器

    Args:
        root_dir: 数据根目录
        batch_size: 批大小
        img_size: 图像大小 (H, W)
        num_workers: 工作线程数
        split: 'train', 'val', 或 'test'

    Returns:
        DataLoader
    """
    dataset = SPDDataset(
        root_dir=root_dir,
        split=split,
        img_size=img_size
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == 'train')
    )

    return dataloader
