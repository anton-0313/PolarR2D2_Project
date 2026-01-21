这是为您翻译的中文版 `README.md`。我已经保留了所有格式、图标和代码块，并确保术语与我们之前的讨论（如“斯托克斯矢量”、“零交叉点”、“接口契约”）保持一致。

---

# Polar-R2D2-v2

> **偏振成像的物理指导特征检测**
> 一个利用偏振物理规律指导特征提取的深度学习系统，在抑制镜面反射（水面、玻璃）的同时，增强可靠特征。

---

## 🎯 核心特性

* **物理指导热图**: 利用斯托克斯矢量识别不可靠区域（如反射）。
* **零交叉点保护**: S1/S2 通道不使用 InstanceNorm（保留物理符号正负性）。
* **锐度规则**: 使用 nearest/MaxPool 插值（杜绝双线性插值带来的模糊）。
* **接口契约**: 输出格式标准化，完全兼容 SuperPoint/LightGlue。

---

## 📦 安装

### 环境要求

* Python 3.8+
* CUDA 11.0+ (用于 GPU 加速)

### 快速安装

```bash
git clone https://github.com/yourusername/PolarR2D2_Project.git
cd PolarR2D2_Project
pip install -r requirements.txt

```

---

## 🚀 快速开始

### 1. 准备数据

模型接受 **9通道斯托克斯矢量** `(B, 9, H, W)`:

* 通道 0-2: S0 (RGB 强度)
* 通道 3-5: S1 (水平/垂直偏振差)
* 通道 6-8: S2 (对角偏振差)

**支持的输入格式:**

1. `.npy` 文件 - 预计算的 Stokes 矢量 `(9, H, W)`
2. `.npz` 文件 - 包含 `'stokes'` 键的压缩文件
3. 四张偏振图像 - `{name}_I0.png`, `{name}_I45.png`, `{name}_I90.png`, `{name}_I135.png`

**示例数据结构:**

```
data/
├── test_image.npy          # 选项 1: 预计算 Stokes
├── test_image.npz          # 选项 2: 压缩 Stokes
└── test_image/             # 选项 3: 四张偏振原图
    ├── test_image_I0.png
    ├── test_image_I45.png
    ├── test_image_I90.png
    └── test_image_I135.png

```

### 2. 训练模型

```bash
python scripts/train.py \
    --data_dir /path/to/training/data \
    --output_dir experiments/my_experiment \
    --epochs 100 \
    --batch_size 8

```

### 3. 导出特征

```bash
python scripts/export_features.py \
    --model checkpoints/best_model.pth \
    --image_dir data/test_images \
    --output_dir output/features \
    --nms_radius 4 \
    --score_threshold 0.01 \
    --max_keypoints 2000

```

**输出格式** (`.npz` 文件):

* `keypoints`: (N, 2) [x, y] 坐标
* `descriptors`: (N, D) L2-归一化描述子
* `scores`: (N,) 质量加权后的得分
* `quality_map`: (1, 1, H/8, W/8) 物理指导热图
* `image_size`: [W, H]

### 4. 物理可视化诊断

```bash
python src/ground_station/inspect_physics.py \
    --model checkpoints/best_model.pth \
    --image data/test.npy \
    --output diagnosis.png

```

**可视化内容包括:**

1. 原始 RGB
2. 偏振度 (DoLP)
3. 抑制掩膜 (M_supp) - 1.0 = 坏点/反射
4. 质量图 (Q) - 1.0 = 安全/可用
5. 最终得分 (Detection × Quality)
6. RGB + Quality 叠加图

### 5. 运行测试

```bash
# 运行接口契约测试
python tests/test_interface_contract.py

# 或使用 pytest
pytest tests/test_interface_contract.py -v

```

---

## 📁 项目结构

```
PolarR2D2_Project/
├── src/                          # 核心代码
│   ├── models/                   # 神经网络模型
│   │   ├── encoder.py           # 双主干编码器
│   │   ├── polar_r2d2_v2.py     # 主系统
│   │   ├── fusion.py            # 三头解码器
│   │   └── polar_guidance.py    # 偏振指导模块
│   ├── data/                     # 数据处理
│   │   ├── stokes_preprocessor.py
│   │   ├── inference_loader.py  # 推理数据加载器
│   │   └── efficient_dataloader.py
│   ├── losses/                   # 损失函数
│   └── ground_station/           # 诊断工具
│       └── inspect_physics.py   # 物理可视化
├── scripts/                      # 训练与推理
│   ├── train.py                 # 训练脚本
│   └── export_features.py       # 特征导出脚本
├── tests/                        # 单元测试
│   └── test_interface_contract.py
├── .claude/skills/polar-guide/   # 项目规范
│   ├── FRAMEWORK.md             # 物理框架
│   └── CLAUDE.md                # 工程标准
└── requirements.txt              # 依赖列表

```

---

## 🔬 物理原理

### 1. 斯托克斯矢量输入 (Stokes Vector Input)

* **S0**: 总光强（纹理信息）
* **S1**: 水平-垂直偏振差（水面反射特征）
* **S2**: 对角偏振差

### 2. 归一化红线 (Normalization Red Line)

**绝对禁止在 S1/S2 通道使用 InstanceNorm！**

* InstanceNorm 执行 `(x - mean) / std`，会破坏物理零交叉点（正负号）。
* 应使用可学习缩放：`S1 * polar_scale`。

### 3. 锐度规则 (Sharpness Rule)

**绝对禁止对掩膜使用双线性插值！**

* 反射是高频信号。
* 双线性模糊 → 漏掉反射点。
* 下采样使用 `F.max_pool2d`，上采样使用 `mode='nearest'`。

### 4. 接口契约 (Interface Contract)

**输出字典必须包含:**

* `detection_scores`: 原始几何响应
* `quality_map`: 物理指导热图（核心交付物）
* `descriptors`: L2-归一化描述子
* `suppress_mask`: 内部 Loss 用掩膜

---

## 📊 模型架构

```
输入: Stokes (B, 9, H, W)
    ↓
Stokes预处理器 (polar_scale)
    ↓
双主干编码器 (DualStemEncoder)
    ├─ 强度主干 (S0)
    └─ 偏振主干 (S1/S2)
    ↓
偏振注意力模块 (PolarizationAttentionModule)
    ├─ DoLP 预测器
    └─ 空间注意力
    ↓
三头解码器 (TripleHeadDecoder)
    ├─ 检测头
    ├─ 可靠性头
    └─ 描述子头
    ↓
输出: {detection_scores, quality_map, descriptors, suppress_mask}

```

---

## 🧪 测试

### 接口契约测试

```bash
python tests/test_interface_contract.py

```

**测试内容包括:**

1. ✓ 输出字典键名完整性
2. ✓ 形状对齐 (quality_map == detection_scores)
3. ✓ 广播兼容性
4. ✓ 值域范围 [0, 1]
5. ✓ 梯度流检查
6. ✓ 抑制掩膜互补性 (Q = 1 - M_supp)
7. ✓ 描述子 L2 归一化
8. ✓ 批次一致性
9. ✓ Direct 模型兼容性

---

## 📖 文档

* **FRAMEWORK.md**: 数学框架与物理原理
* **CLAUDE.md**: 工程标准与代码规则
* **GEMINI_REPLY.md**: 架构审查与修复记录
* **封版报告.md**: 最终发布报告（中文）

---

## 🎓 引用

如果您在研究中使用了本代码，请引用:

```bibtex
@software{polar_r2d2_v2,
  title={Polar-R2D2-v2: Physics-Guided Feature Detection for Polarization Imaging},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/PolarR2D2_Project}
}

```

---

## 📝 许可证

本项目遵循 MIT 许可证 - 详见 LICENSE 文件。

---

## 🙏 致谢

* 架构设计由 Gemini (Google DeepMind) 审查
* 实现由 Claude Sonnet 4.5 (Anthropic) 协助
* 物理框架基于斯托克斯矢量偏振测量

---

## 📧 联系方式

如有问题或建议，请提交 GitHub Issue 或联系:

* Email: your.email@example.com
* GitHub: [@yourusername](https://github.com/yourusername)

---

**状态**: ✅ 生产就绪 (v3.1 Final)