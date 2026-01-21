# Polar-R2D2-v2

> **Physics-Guided Feature Detection for Polarization Imaging**
>
> A deep learning system that uses polarization physics to guide feature extraction, suppressing specular reflections (water, glass) while enhancing reliable features.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 🎯 Key Features

- **Physics-Guided Heatmap**: Uses Stokes vectors to identify unreliable regions (reflections)
- **Zero-Crossing Preservation**: No InstanceNorm on S1/S2 channels (preserves physical sign)
- **Sharpness Rule**: Uses nearest/MaxPool interpolation (no bilinear blur)
- **Interface Contract**: Standard output format compatible with SuperPoint/LightGlue

---

## 📦 Installation

### Requirements
- Python 3.8+
- CUDA 11.0+ (for GPU acceleration)

### Quick Install
```bash
git clone https://github.com/yourusername/PolarR2D2_Project.git
cd PolarR2D2_Project
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### 1. Prepare Data

The model accepts **9-channel Stokes vectors** `(B, 9, H, W)`:
- Channels 0-2: S0 (RGB Intensity)
- Channels 3-5: S1 (Linear Pol 0°/90°)
- Channels 6-8: S2 (Linear Pol 45°/135°)

**Supported input formats:**
1. `.npy` file - Pre-computed Stokes vector `(9, H, W)`
2. `.npz` file - Compressed file with `'stokes'` key
3. Four polarization images - `{name}_I0.png`, `{name}_I45.png`, `{name}_I90.png`, `{name}_I135.png`

**Example data structure:**
```
data/
├── test_image.npy          # Option 1: Pre-computed Stokes
├── test_image.npz          # Option 2: Compressed Stokes
└── test_image/             # Option 3: Four polarization images
    ├── test_image_I0.png
    ├── test_image_I45.png
    ├── test_image_I90.png
    └── test_image_I135.png
```

### 2. Train Model

```bash
python scripts/train.py \
    --data_dir /path/to/training/data \
    --output_dir experiments/my_experiment \
    --epochs 100 \
    --batch_size 8
```

### 3. Export Features

```bash
python scripts/export_features.py \
    --model checkpoints/best_model.pth \
    --image_dir data/test_images \
    --output_dir output/features \
    --nms_radius 4 \
    --score_threshold 0.01 \
    --max_keypoints 2000
```

**Output format** (`.npz` file):
- `keypoints`: (N, 2) [x, y] coordinates
- `descriptors`: (N, D) L2-normalized descriptors
- `scores`: (N,) quality-weighted scores
- `quality_map`: (1, 1, H/8, W/8) physics-guided heatmap
- `image_size`: [W, H]

### 4. Visualize Physics

```bash
python src/ground_station/inspect_physics.py \
    --model checkpoints/best_model.pth \
    --image data/test.npy \
    --output diagnosis.png
```

**Visualization includes:**
1. Original RGB
2. Polarization Degree (DoLP)
3. Suppression Mask (M_supp) - 1.0 = bad/reflection
4. Quality Map (Q) - 1.0 = safe/usable
5. Final Score (Detection × Quality)
6. RGB + Quality Overlay

### 5. Run Tests

```bash
# Run interface contract tests
python tests/test_interface_contract.py

# Or use pytest
pytest tests/test_interface_contract.py -v
```

---

## 📁 Project Structure

```
PolarR2D2_Project/
├── src/                          # Core code
│   ├── models/                   # Neural network models
│   │   ├── encoder.py           # Dual-stem encoder
│   │   ├── polar_r2d2_v2.py     # Main system
│   │   ├── fusion.py            # Triple-head decoder
│   │   └── polar_guidance.py    # Polarization guidance
│   ├── data/                     # Data processing
│   │   ├── stokes_preprocessor.py
│   │   ├── inference_loader.py  # Inference data loader
│   │   └── efficient_dataloader.py
│   ├── losses/                   # Loss functions
│   └── ground_station/           # Diagnostic tools
│       └── inspect_physics.py   # Physics visualization
├── scripts/                      # Training and inference
│   ├── train.py                 # Training script
│   └── export_features.py       # Feature export script
├── tests/                        # Unit tests
│   └── test_interface_contract.py
├── .claude/skills/polar-guide/   # Project specifications
│   ├── FRAMEWORK.md             # Physics framework
│   └── CLAUDE.md                # Engineering standards
└── requirements.txt              # Dependencies
```

---

## 🔬 Physics Principles

### 1. Stokes Vector Input
- **S0**: Total intensity (texture information)
- **S1**: Horizontal-vertical polarization difference (water reflection signature)
- **S2**: Diagonal polarization difference

### 2. Normalization Red Line
**NEVER use InstanceNorm on S1/S2 channels!**
- InstanceNorm performs `(x - mean) / std`, destroying physical zero-crossing
- Use learnable scaling instead: `S1 * polar_scale`

### 3. Sharpness Rule
**NEVER use bilinear interpolation for masks!**
- Reflections are high-frequency signals
- Bilinear blur → missed reflections
- Use `F.max_pool2d` (downsample) or `mode='nearest'` (upsample)

### 4. Interface Contract
**Output dictionary must contain:**
- `detection_scores`: Raw geometric response
- `quality_map`: Physics-guided heatmap (core deliverable)
- `descriptors`: L2-normalized descriptors
- `suppress_mask`: Internal loss mask

---

## 📊 Model Architecture

```
Input: Stokes (B, 9, H, W)
    ↓
StokesPreprocessor (polar_scale)
    ↓
DualStemEncoder
    ├─ Intensity Stem (S0)
    └─ Polarization Stem (S1/S2)
    ↓
PolarizationAttentionModule
    ├─ DoLP Predictor
    └─ Spatial Attention
    ↓
TripleHeadDecoder
    ├─ Detection Head
    ├─ Reliability Head
    └─ Descriptor Head
    ↓
Output: {detection_scores, quality_map, descriptors, suppress_mask}
```

---

## 🧪 Testing

### Interface Contract Tests
```bash
python tests/test_interface_contract.py
```

**Tests include:**
1. ✓ Output dictionary keys
2. ✓ Shape alignment (quality_map == detection_scores)
3. ✓ Broadcast compatibility
4. ✓ Value range [0, 1]
5. ✓ Gradient flow
6. ✓ Suppress mask complement (Q = 1 - M_supp)
7. ✓ Descriptor L2 normalization
8. ✓ Batch consistency
9. ✓ Direct model compatibility

---

## 📖 Documentation

- **FRAMEWORK.md**: Mathematical framework and physics principles
- **CLAUDE.md**: Engineering standards and coding rules
- **GEMINI_REPLY.md**: Architecture review and fixes
- **封版报告.md**: Final release report (Chinese)

---

## 🎓 Citation

If you use this code in your research, please cite:

```bibtex
@software{polar_r2d2_v2,
  title={Polar-R2D2-v2: Physics-Guided Feature Detection for Polarization Imaging},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/PolarR2D2_Project}
}
```

---

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

- Architecture design reviewed by Gemini (Google DeepMind)
- Implementation assisted by Claude Sonnet 4.5 (Anthropic)
- Physics framework based on Stokes vector polarimetry

---

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact:
- Email: your.email@example.com
- GitHub: [@yourusername](https://github.com/yourusername)

---

**Status**: ✅ Production Ready (v3.1 Final)
# Code Review Test
