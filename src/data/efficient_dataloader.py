"""
高效数据加载器 - 解决I/O瓶颈
在线计算Stokes向量 + 混合精度
"""
import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import os


class PolarDatasetEfficient(Dataset):
    """
    关键优化:
    1. 存储压缩的PNG而非float32 .npy
    2. 在__getitem__中实时计算Stokes向量
    3. 立即转为float16减少内存占用
    """

    def __init__(self, data_root, split='train', use_fp16=True):
        self.data_root = data_root
        self.split = split
        self.use_fp16 = use_fp16

        # 加载文件列表
        self.samples = self._load_file_list()

    def _load_file_list(self):
        """
        假设数据组织为:
        data_root/
            train/
                scene001/
                    I0.png
                    I45.png
                    I90.png
                    I135.png
                    labels.npz
        """
        samples = []
        split_dir = os.path.join(self.data_root, self.split)

        for scene in os.listdir(split_dir):
            scene_path = os.path.join(split_dir, scene)
            if os.path.isdir(scene_path):
                samples.append(scene_path)

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        scene_path = self.samples[idx]

        # 1. 加载压缩的PNG图像 (I/O优化)
        I0 = np.array(Image.open(os.path.join(scene_path, 'I0.png')))
        I45 = np.array(Image.open(os.path.join(scene_path, 'I45.png')))
        I90 = np.array(Image.open(os.path.join(scene_path, 'I90.png')))
        I135 = np.array(Image.open(os.path.join(scene_path, 'I135.png')))

        # 2. 在线计算Stokes向量 (CPU并行)
        S0 = (I0.astype(np.float32) + I45 + I90 + I135) / 2.0
        S1 = I0.astype(np.float32) - I90
        S2 = I45.astype(np.float32) - I135

        # 3. 归一化
        S0 = S0 / 255.0
        S1 = S1 / 255.0
        S2 = S2 / 255.0

        # 4. 拼接 (H, W, 9)
        stokes = np.concatenate([S0, S1, S2], axis=-1)

        # 5. 转为Tensor并使用float16 (内存优化)
        stokes = torch.from_numpy(stokes).permute(2, 0, 1)  # (9, H, W)

        if self.use_fp16:
            stokes = stokes.half()  # float16
        else:
            stokes = stokes.float()

        # 6. 加载标签
        labels = np.load(os.path.join(scene_path, 'labels.npz'))

        return {
            'stokes': stokes,
            'repeatability_labels': torch.from_numpy(labels['repeatability']),
            'unstable_mask': torch.from_numpy(labels['water_mask']),
            'scene_id': idx
        }


class PolarDataLoader:
    """
    自定义DataLoader包装器
    支持混合精度训练
    """

    def __init__(self, dataset, batch_size=8, num_workers=4, use_fp16=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.use_fp16 = use_fp16

        self.loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,  # 加速GPU传输
            prefetch_factor=2  # 预取下一批数据
        )

    def __iter__(self):
        return iter(self.loader)

    def __len__(self):
        return len(self.loader)


# 使用示例
if __name__ == '__main__':
    # 创建数据集
    dataset = PolarDatasetEfficient(
        data_root='/path/to/data',
        split='train',
        use_fp16=True  # 启用混合精度
    )

    # 创建DataLoader
    dataloader = PolarDataLoader(
        dataset,
        batch_size=8,
        num_workers=4
    )

    # 测试加载速度
    import time
    start = time.time()

    for i, batch in enumerate(dataloader):
        if i >= 10:
            break
        print(f"Batch {i}: Stokes shape = {batch['stokes'].shape}, "
              f"dtype = {batch['stokes'].dtype}")

    elapsed = time.time() - start
    print(f"加载10个batch耗时: {elapsed:.2f}秒")
