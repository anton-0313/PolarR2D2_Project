#!/bin/bash

# SPD数据集下载和处理一键脚本
# 使用方法: bash setup_spd_dataset.sh

set -e  # 遇到错误立即退出

echo "======================================"
echo "SPD数据集下载和处理工具"
echo "======================================"

# 配置
TARGET_DIR="/mnt/e/1_DATA/SPD"
PROCESSED_DIR="/mnt/e/1_DATA/SPD_processed"
PROJECT_ROOT="/home/anton/PolarR2D2_Project"

# 步骤1: 检查依赖
echo ""
echo "[1/5] 检查依赖..."

if ! python3 -c "import huggingface_hub" 2>/dev/null; then
    echo "安装 huggingface_hub..."
    pip install huggingface_hub
else
    echo "✓ huggingface_hub 已安装"
fi

# 步骤2: 创建目标目录
echo ""
echo "[2/5] 创建目标目录..."
mkdir -p "$TARGET_DIR"
mkdir -p "$PROCESSED_DIR"
echo "✓ 目录已创建"

# 步骤3: 下载数据集
echo ""
echo "[3/5] 下载SPD数据集..."
echo "这可能需要较长时间,请耐心等待..."

cd "$PROJECT_ROOT"
python3 download_spd_dataset.py

# 步骤4: 查看数据集结构
echo ""
echo "[4/5] 查看数据集结构..."
echo "下载的文件:"
ls -lh "$TARGET_DIR" | head -20

# 步骤5: 提示下一步
echo ""
echo "[5/5] 下载完成!"
echo ""
echo "======================================"
echo "下一步操作:"
echo "======================================"
echo "1. 查看数据集结构:"
echo "   cd $TARGET_DIR"
echo "   ls -la"
echo ""
echo "2. 根据实际结构调整转换脚本:"
echo "   nano $PROJECT_ROOT/polar_feature_net/utils/spd_adapter.py"
echo ""
echo "3. 运行数据转换:"
echo "   cd $PROJECT_ROOT"
echo "   python polar_feature_net/utils/spd_adapter.py"
echo ""
echo "4. 开始训练:"
echo "   python polar_feature_net/train.py --data_dir $PROCESSED_DIR --save_dir experiments/spd_v1"
echo ""
echo "详细说明请查看: $PROJECT_ROOT/docs/SPD_DATASET_GUIDE.md"
echo "======================================"
