# SPD数据集下载和使用指南

## 步骤1: 安装依赖

```bash
# 安装huggingface_hub
pip install huggingface_hub

# 或者使用git-lfs (备选方案)
sudo apt-get install git-lfs
git lfs install
```

## 步骤2: 下载数据集

### 方法A: 使用Python脚本 (推荐)

```bash
cd /home/anton/PolarR2D2_Project
python download_spd_dataset.py
```

### 方法B: 使用git-lfs手动下载

```bash
cd /mnt/e/1_DATA
git clone https://huggingface.co/datasets/jyj7913/spectro-polarimetric SPD
```

### 方法C: 使用huggingface-cli

```bash
huggingface-cli download jyj7913/spectro-polarimetric --repo-type dataset --local-dir /mnt/e/1_DATA/SPD
```

## 步骤3: 查看数据集结构

下载完成后,查看数据集的实际结构:

```bash
cd /mnt/e/1_DATA/SPD
ls -la
tree -L 2  # 如果安装了tree命令
```

## 步骤4: 转换数据集格式

根据实际的数据集结构,可能需要调整 `spd_adapter.py` 中的转换逻辑:

```bash
cd /home/anton/PolarR2D2_Project
python polar_feature_net/utils/spd_adapter.py
```

## 步骤5: 修改数据加载器

修改 `polar_feature_net/utils/dataset.py` 以支持SPD数据集:

```python
# 在 PolarFeatureDataset.__init__ 中添加:
if 'SPD' in root_dir:
    # SPD数据集的特殊处理
    self.use_spd_format = True
```

## 步骤6: 训练模型

使用SPD数据集训练:

```bash
python polar_feature_net/train.py \
    --data_dir /mnt/e/1_DATA/SPD_processed \
    --save_dir experiments/spd_v1 \
    --epochs 50 \
    --batch_size 4 \
    --augment
```

## 数据集信息

- **名称**: Spectro-polarimetric Real-world Dataset
- **来源**: Princeton University
- **发表**: CVPR 2024
- **内容**: RGB + 光谱 + 偏振(DoLP, AoLP)
- **场景**: 多种室内外真实场景

## 预期数据格式

转换后的数据集应该具有以下结构:

```
SPD_processed/
├── train/
│   ├── rgb/          # RGB图像 (*.png)
│   ├── dolp/         # DoLP图像 (*.png, 0-255)
│   ├── aolp/         # AoLP (*.npy, 2通道: sin/cos)
│   ├── mask/         # 语义掩码 (*.png)
│   └── heatmap/      # GT热图 (可选,需要生成)
├── val/
│   └── ...
├── test/
│   └── ...
└── metadata.json
```

## 注意事项

1. **数据集大小**: SPD数据集可能较大(几GB到几十GB),确保有足够的磁盘空间

2. **下载时间**: 根据网络速度,下载可能需要较长时间

3. **格式转换**: 下载后需要根据实际数据格式调整 `spd_adapter.py`

4. **GT生成**: SPD数据集可能没有特征点标注,需要使用Harris/SIFT等方法生成GT

5. **内存占用**: 处理大型数据集时注意内存使用

## 故障排除

### 问题1: 下载失败
```bash
# 检查网络连接
ping huggingface.co

# 使用代理 (如果需要)
export HF_ENDPOINT=https://hf-mirror.com
```

### 问题2: 权限错误
```bash
# 确保目标目录有写权限
sudo chmod -R 755 /mnt/e/1_DATA
```

### 问题3: 磁盘空间不足
```bash
# 检查可用空间
df -h /mnt/e
```

## 参考资料

- [Hugging Face数据集页面](https://huggingface.co/datasets/jyj7913/spectro-polarimetric)
- [CVPR 2024论文](https://openaccess.thecvf.com/content/CVPR2024/html/Jeon_Spectral_and_Polarization_Vision_Spectro-polarimetric_Real-world_Dataset_CVPR_2024_paper.html)
- [Princeton项目页](https://light.princeton.edu/spectral-and-polarization-dataset)
