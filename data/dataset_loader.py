"""
偏振数据集加载器
处理RGB图像和对应的DoLP/AoLP .npy文件
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
import os
from pathlib import Path


class PolarDataset(Dataset):
    """
    偏振数据集

    目录结构:
        root/
            rgb/
                img001.png
                img002.png
            dolp/
                img001.npy
                img002.npy
            aolp/
                img001.npy
                img002.npy
    """
    def __init__(self, root_dir, img_size=256, split='train', train_ratio=0.8):
        """
        Args:
            root_dir: 数据根目录
            img_size: 图像大小
            split: 'train' 或 'val'
            train_ratio: 训练集比例
        """
        self.root_dir = Path(root_dir)
        self.img_size = img_size
        self.split = split

        # 子目录
        self.rgb_dir = self.root_dir / 'rgb'
        self.dolp_dir = self.root_dir / 'dolp'
        self.aolp_dir = self.root_dir / 'aolp'

        # 获取文件列表
        if self.rgb_dir.exists():
            all_files = sorted([f.stem for f in self.rgb_dir.glob('*.png')])
        else:
            raise FileNotFoundError(f"RGB目录不存在: {self.rgb_dir}")

        # 划分训练集和验证集
        train_size = int(len(all_files) * train_ratio)
        if split == 'train':
            self.file_list = all_files[:train_size]
        else:
            self.file_list = all_files[train_size:]

        # ImageNet归一化参数
        self.rgb_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.rgb_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        print(f"[PolarDataset] {split} 数据集: {len(self.file_list)} 张图像 (总共 {len(all_files)} 张)")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_id = self.file_list[idx]

        # 加载RGB图像
        rgb_path = self.rgb_dir / f"{file_id}.png"
        rgb = cv2.imread(str(rgb_path))
        if rgb is None:
            raise FileNotFoundError(f"无法加载RGB: {rgb_path}")

        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.img_size, self.img_size))
        rgb = rgb.astype(np.float32) / 255.0

        # ImageNet归一化
        rgb = (rgb - self.rgb_mean) / self.rgb_std

        # 加载DoLP
        dolp_path = self.dolp_dir / f"{file_id}.npy"
        if dolp_path.exists():
            dolp = np.load(str(dolp_path))
            dolp = cv2.resize(dolp, (self.img_size, self.img_size))
        else:
            # 如果不存在，生成零矩阵
            dolp = np.zeros((self.img_size, self.img_size), dtype=np.float32)

        # 确保DoLP在[0, 1]范围
        dolp = np.clip(dolp, 0, 1).astype(np.float32)

        # 加载AoLP
        aolp_path = self.aolp_dir / f"{file_id}.npy"
        if aolp_path.exists():
            aolp = np.load(str(aolp_path))
            aolp = cv2.resize(aolp, (self.img_size, self.img_size))
        else:
            aolp = np.zeros((self.img_size, self.img_size), dtype=np.float32)

        # AoLP严格限制在[-π, π]，然后归一化到[-1, 1]并中心化
        aolp = np.clip(aolp, -np.pi, np.pi)
        aolp = aolp / np.pi  # 归一化到[-1, 1]
        # 中心化：减去均值
        aolp = aolp - aolp.mean()
        aolp = aolp.astype(np.float32)

        # 转换为tensor
        rgb = torch.from_numpy(rgb.transpose(2, 0, 1))  # (3, H, W)
        dolp = torch.from_numpy(dolp).unsqueeze(0)      # (1, H, W)
        aolp = torch.from_numpy(aolp).unsqueeze(0)      # (1, H, W)

        return {
            'rgb': rgb,
            'dolp': dolp,
            'aolp': aolp,
            'file_id': file_id
        }


def get_dataloader(root_dir, batch_size=8, img_size=256, num_workers=4, split='train'):
    """
    创建数据加载器

    Args:
        root_dir: 数据根目录
        batch_size: 批大小
        img_size: 图像大小
        num_workers: 工作线程数
        split: 'train' 或 'val'

    Returns:
        DataLoader
    """
    dataset = PolarDataset(root_dir, img_size=img_size, split=split)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == 'train')
    )

    return dataloader
