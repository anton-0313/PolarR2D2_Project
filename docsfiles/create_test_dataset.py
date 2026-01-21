"""
创建最小测试数据集用于PolarFeatureNet训练
"""
import os
import numpy as np
import cv2
from pathlib import Path

def create_test_dataset(root_dir, num_samples=50):
    """创建测试数据集"""
    root = Path(root_dir)

    # 创建目录结构
    dirs = ['polL_color', 'polL_dolp', 'polL_aolp_sin', 'polL_aolp_cos', 'SS', 'list_folder']
    for d in dirs:
        (root / d).mkdir(parents=True, exist_ok=True)

    # 生成样本
    train_list = []
    val_list = []

    for i in range(num_samples):
        sample_id = f"sample_{i:04d}"

        # RGB图像 (256x256)
        rgb = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        # 添加一些结构（角点）
        for _ in range(10):
            x, y = np.random.randint(20, 236, 2)
            cv2.circle(rgb, (x, y), 3, (255, 255, 255), -1)
        cv2.imwrite(str(root / 'polL_color' / f'{sample_id}.png'), rgb)

        # DoLP (0-1范围)
        dolp = np.random.rand(256, 256).astype(np.float32) * 0.5
        np.save(root / 'polL_dolp' / f'{sample_id}.npy', dolp)

        # AoLP sin/cos
        aolp_sin = (np.random.rand(256, 256).astype(np.float32) - 0.5) * 2
        aolp_cos = (np.random.rand(256, 256).astype(np.float32) - 0.5) * 2
        np.save(root / 'polL_aolp_sin' / f'{sample_id}.npy', aolp_sin)
        np.save(root / 'polL_aolp_cos' / f'{sample_id}.npy', aolp_cos)

        # 语义标签 (全部为有效区域，类别0)
        semantic = np.zeros((256, 256), dtype=np.uint8)
        cv2.imwrite(str(root / 'SS' / f'{sample_id}.png'), semantic)

        # 划分训练/验证集 (80/20)
        if i < int(num_samples * 0.8):
            train_list.append(sample_id)
        else:
            val_list.append(sample_id)

    # 写入列表文件
    with open(root / 'list_folder' / 'train.txt', 'w') as f:
        f.write('\n'.join(train_list))

    with open(root / 'list_folder' / 'val.txt', 'w') as f:
        f.write('\n'.join(val_list))

    print(f"[Dataset] Created {len(train_list)} train + {len(val_list)} val samples")
    print(f"[Dataset] Location: {root_dir}")

if __name__ == '__main__':
    create_test_dataset('data/polar_feature_dataset', num_samples=50)
