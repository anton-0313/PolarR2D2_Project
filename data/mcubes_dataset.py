"""
MCubeS 数据集加载器（带语义标注）
用于语义引导的特征点检测

使用SS目录（场景分割）而非SSGT4MS（材质分割）
SS目录包含天空等场景类别
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
import os
from pathlib import Path


# 语义类别权重：基于SS目录的场景分割
# 通过可视化分析MCubeS数据集确定的实际类别含义
SEMANTIC_WEIGHTS = {
    0: 0.1,    # 道路/地面
    1: 1.0,    # 建筑物 - 稳定几何，高权重！
    2: 1.0,    # 建筑结构
    3: 0.8,    # 墙壁
    4: 0.8,    # 围栏
    5: 1.0,    # 杆子
    6: 1.0,    # 交通灯
    7: 1.0,    # 交通标志
    8: 0.1,    # 植被
    9: 0.1,    # 地形
    10: 0.0,   # 天空
    11: 0.0,   # 人/动态物体
    12: 0.0,   # 骑手
    13: 0.0,   # 车
    14: 0.0,   # 天空/树木 - 无纹理或形变大
    15: 0.0,   # 公交车
    16: 0.0,   # 火车/动态
    17: 0.0,   # 摩托车
    18: 0.0,   # 自行车
    20: 0.8,   # 建筑结构
    22: 0.5,   # 其他
    24: 0.1,   # 地面
    25: 1.0,   # 建筑物 - 高权重！
    26: 0.0,   # 天空
    27: 0.5,   # 其他
    255: 0.0   # 无效区域
}


class MCubeSDataset(Dataset):
    """
    MCubeS 数据集（带语义标注）

    目录结构:
        root/
            polL_color/     # RGB图像
            polL_dolp/      # DoLP (.npy)
            polL_aolp_sin/  # AoLP sin (.npy)
            polL_aolp_cos/  # AoLP cos (.npy)
            SSGT4MS/        # 语义标注 (10类)
            list_folder/    # 数据划分
    """
    def __init__(self, root_dir, img_size=256, split='train'):
        self.root_dir = Path(root_dir)
        self.img_size = img_size
        self.split = split

        # 读取文件列表
        list_file = self.root_dir / 'list_folder' / f'{split}.txt'
        if not list_file.exists():
            list_file = self.root_dir / 'list_folder' / 'all.txt'

        with open(list_file, 'r') as f:
            self.file_list = [line.strip() for line in f.readlines()]

        # ImageNet归一化参数
        self.rgb_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.rgb_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        print(f"[MCubeSDataset] {split}: {len(self.file_list)} 张图像")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_id = self.file_list[idx]

        # 加载 RGB
        rgb_path = self.root_dir / 'polL_color' / f'{file_id}.png'
        rgb = cv2.imread(str(rgb_path))
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.img_size, self.img_size))
        rgb = rgb.astype(np.float32) / 255.0
        rgb = (rgb - self.rgb_mean) / self.rgb_std

        # 加载 DoLP
        dolp_path = self.root_dir / 'polL_dolp' / f'{file_id}.npy'
        dolp = np.load(str(dolp_path))
        dolp = cv2.resize(dolp, (self.img_size, self.img_size))
        dolp = np.clip(dolp, 0, 1).astype(np.float32)

        # 加载 AoLP (sin + cos -> angle)
        aolp_sin_path = self.root_dir / 'polL_aolp_sin' / f'{file_id}.npy'
        aolp_cos_path = self.root_dir / 'polL_aolp_cos' / f'{file_id}.npy'
        aolp_sin = np.load(str(aolp_sin_path))
        aolp_cos = np.load(str(aolp_cos_path))
        aolp_sin = cv2.resize(aolp_sin, (self.img_size, self.img_size))
        aolp_cos = cv2.resize(aolp_cos, (self.img_size, self.img_size))
        # 归一化到 [-1, 1]
        aolp = np.stack([aolp_sin, aolp_cos], axis=0).astype(np.float32)

        # 加载语义标注（使用SS目录，场景分割）
        sem_path = self.root_dir / 'SS' / f'{file_id}.png'
        if not sem_path.exists():
            # 回退到SSGT4MS
            sem_path = self.root_dir / 'SSGT4MS' / f'{file_id}.png'
        semantic = cv2.imread(str(sem_path), cv2.IMREAD_GRAYSCALE)
        semantic = cv2.resize(semantic, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        # 生成语义权重图
        semantic_weight = np.zeros_like(semantic, dtype=np.float32)
        for class_id, weight in SEMANTIC_WEIGHTS.items():
            semantic_weight[semantic == class_id] = weight

        # 转换为 tensor
        rgb = torch.from_numpy(rgb.transpose(2, 0, 1))  # (3, H, W)
        dolp = torch.from_numpy(dolp).unsqueeze(0)       # (1, H, W)
        aolp = torch.from_numpy(aolp)                    # (2, H, W)
        semantic = torch.from_numpy(semantic.astype(np.int64))  # (H, W)
        semantic_weight = torch.from_numpy(semantic_weight).unsqueeze(0)  # (1, H, W)

        return {
            'rgb': rgb,
            'dolp': dolp,
            'aolp': aolp,
            'semantic': semantic,
            'semantic_weight': semantic_weight,
            'file_id': file_id
        }


def get_mcubes_dataloader(root_dir, batch_size=8, img_size=256, num_workers=4, split='train'):
    dataset = MCubeSDataset(root_dir, img_size=img_size, split=split)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == 'train')
    )
    return dataloader
