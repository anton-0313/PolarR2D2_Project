import numpy as np
from pathlib import Path
import os

# 模拟真实数据集的存储路径结构
# 目标路径: mock_data/trichromatic/denoised
TARGET_DIR = Path("mock_data/trichromatic/denoised")

def create_mock_data(num_samples=5):
    if TARGET_DIR.exists():
        import shutil
        shutil.rmtree(TARGET_DIR)
    
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    print(f"📁 创建仿真数据目录: {TARGET_DIR}")

    # SPV数据集的真实形状: (H, W, 4, 3)
    # H=1900, W=2100 (很大，我们模拟一个小一点的以节省时间，比如 512x512，反正Dataset会resize)
    # 但为了测试Dataset的鲁棒性，我们还是用接近真实的比例，或者直接用正方形
    H, W = 600, 800 
    
    for i in range(num_samples):
        # 随机生成 (H, W, 4, 3) 的数据
        # 4代表 Stokes (S0, S1, S2, S3)
        # 3代表 Color (R, G, B)
        # 范围在 0-255 之间
        mock_data = np.random.randint(0, 255, size=(H, W, 4, 3), dtype=np.uint8)
        
        file_name = f"scene_{i:04d}.npy"
        file_path = TARGET_DIR / file_name
        
        np.save(file_path, mock_data)
        print(f"  ✓ 生成仿真文件: {file_name} {mock_data.shape}")

    print("\n✅ 仿真数据集生成完毕！")
    print(f"  路径: {TARGET_DIR.resolve()}")

if __name__ == "__main__":
    create_mock_data()