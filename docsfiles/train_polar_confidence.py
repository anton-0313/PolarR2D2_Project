"""
偏振置信度图生成网络
用于指导SuperPoint特征点选择

输出：单通道置信度图 [0,1]
- 1.0 = 高置信度区域（建筑边缘、结构化区域）
- 0.0 = 低置信度区域（天空、动态物体、噪声区域）

使用方式：
1. SuperPoint检测特征点
2. 用本网络生成置信度图
3. 置信度图 * SuperPoint得分 = 最终得分
4. 按最终得分筛选点送入LightGlue
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import os
import argparse
from tqdm import tqdm
from pathlib import Path
import sys

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

import importlib.util
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

device_module = load_module("device", os.path.join(project_root, 'utils', 'device.py'))
setup_wsl_environment = device_module.setup_wsl_environment
get_device = device_module.get_device


# ============================================================================
# 1. 语义配置
# ============================================================================
FORBIDDEN_CLASSES = {6, 10, 11, 12, 13, 14, 15, 16, 17, 18, 26, 255}
SAFETY_MARGIN = 3


def create_confidence_label(rgb, semantic, dolp, img_size):
    """
    生成置信度标签：结合语义、DoLP和边缘信息

    高置信度区域：
    - 非天空/植被/动态物体
    - DoLP适中（0.05-0.5，有偏振信息但不过强）
    - 有明显边缘/纹理
    """
    # 1. 语义掩码
    semantic = cv2.resize(semantic, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
    forbidden = np.zeros_like(semantic, dtype=np.uint8)
    for cls in FORBIDDEN_CLASSES:
        forbidden[semantic == cls] = 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SAFETY_MARGIN*2+1, SAFETY_MARGIN*2+1))
    forbidden = cv2.dilate(forbidden, kernel, iterations=1)
    semantic_conf = 1.0 - forbidden.astype(np.float32)

    # 2. DoLP置信度：适中的DoLP更可靠
    dolp = cv2.resize(dolp, (img_size, img_size))
    dolp = np.clip(dolp, 0, 1)
    # DoLP在0.05-0.4范围内置信度高
    dolp_conf = np.exp(-((dolp - 0.2) ** 2) / (2 * 0.15 ** 2))
    dolp_conf = np.clip(dolp_conf, 0.3, 1.0)  # 最低0.3

    # 3. 边缘/纹理置信度
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (img_size, img_size))
    # Sobel边缘
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edge_mag = np.sqrt(sobelx**2 + sobely**2)
    edge_mag = edge_mag / (edge_mag.max() + 1e-8)
    # 边缘区域置信度高
    edge_conf = np.clip(edge_mag * 2, 0, 1)
    edge_conf = cv2.GaussianBlur(edge_conf.astype(np.float32), (5, 5), 1.0)

    # 4. 综合置信度
    confidence = semantic_conf * dolp_conf * (0.3 + 0.7 * edge_conf)
    confidence = np.clip(confidence, 0, 1).astype(np.float32)

    return confidence


# ============================================================================
# 2. 数据集
# ============================================================================
class PolarConfidenceDataset(Dataset):
    """偏振置信度数据集"""

    def __init__(self, root_dir, img_size=256, split='train'):
        self.root_dir = Path(root_dir)
        self.img_size = img_size
        self.split = split

        # 读取文件列表
        list_file = self.root_dir / 'list_folder' / f'{split}.txt'
        with open(list_file, 'r') as f:
            self.file_list = [line.strip() for line in f.readlines()]

        self.rgb_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.rgb_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        print(f"[Dataset] {split}: {len(self.file_list)} images")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_id = self.file_list[idx]

        # 加载RGB
        rgb = cv2.imread(str(self.root_dir / 'polL_color' / f'{file_id}.png'))
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        rgb_resized = cv2.resize(rgb, (self.img_size, self.img_size))

        # 加载语义
        semantic = cv2.imread(str(self.root_dir / 'SS' / f'{file_id}.png'), cv2.IMREAD_GRAYSCALE)

        # 加载DoLP
        dolp = np.load(str(self.root_dir / 'polL_dolp' / f'{file_id}.npy'))

        # 加载AoLP
        aolp_sin = np.load(str(self.root_dir / 'polL_aolp_sin' / f'{file_id}.npy'))
        aolp_cos = np.load(str(self.root_dir / 'polL_aolp_cos' / f'{file_id}.npy'))
        aolp_sin = cv2.resize(aolp_sin, (self.img_size, self.img_size))
        aolp_cos = cv2.resize(aolp_cos, (self.img_size, self.img_size))

        # 生成置信度标签
        confidence_label = create_confidence_label(rgb, semantic, dolp, self.img_size)

        # 归一化
        rgb_norm = rgb_resized.astype(np.float32) / 255.0
        rgb_norm = (rgb_norm - self.rgb_mean) / self.rgb_std

        dolp = cv2.resize(dolp, (self.img_size, self.img_size))
        dolp = np.clip(dolp, 0, 1).astype(np.float32)

        # 转tensor
        rgb_t = torch.from_numpy(rgb_norm.transpose(2, 0, 1))
        dolp_t = torch.from_numpy(dolp).unsqueeze(0)
        aolp_t = torch.from_numpy(np.stack([aolp_sin, aolp_cos], axis=0).astype(np.float32))
        conf_t = torch.from_numpy(confidence_label).unsqueeze(0)

        return {
            'rgb': rgb_t,
            'dolp': dolp_t,
            'aolp': aolp_t,
            'confidence': conf_t,
            'file_id': file_id
        }


# ============================================================================
# 3. 网络架构 - 轻量级
# ============================================================================
class DoLPGate(nn.Module):
    """DoLP门控融合"""
    def __init__(self, tau=5.0):
        super().__init__()
        self.tau = nn.Parameter(torch.tensor(tau))

    def forward(self, rgb_feat, polar_feat, dolp):
        dolp_down = F.interpolate(dolp, size=rgb_feat.shape[2:], mode='bilinear', align_corners=False)
        gate = torch.exp(-self.tau.abs() * dolp_down)
        return rgb_feat * gate + polar_feat * (1 - gate)


class PolarConfidenceNet(nn.Module):
    """
    偏振置信度网络 - 轻量级设计
    输出：单通道置信度图 [0, 1]
    """
    def __init__(self, tau=5.0):
        super().__init__()

        # RGB编码器
        self.rgb_enc = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )

        # 偏振编码器
        self.polar_enc = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )

        # DoLP门控
        self.gate = DoLPGate(tau)

        # 解码器
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, rgb, dolp, aolp):
        polar_input = torch.cat([dolp, aolp], dim=1)

        rgb_feat = self.rgb_enc(rgb)
        polar_feat = self.polar_enc(polar_input)

        fused = self.gate(rgb_feat, polar_feat, dolp)
        confidence = self.decoder(fused)

        return confidence


# ============================================================================
# 4. 损失函数 - 简单BCE + 平滑
# ============================================================================
class ConfidenceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCELoss()

    def forward(self, pred, target):
        # BCE损失
        bce_loss = self.bce(pred, target)

        # 平滑损失：鼓励空间连续性
        dx = torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1])
        dy = torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :])
        smooth_loss = (dx.mean() + dy.mean()) * 0.1

        return bce_loss + smooth_loss


# ============================================================================
# 5. 可视化
# ============================================================================
def save_visualization(rgb, pred, label, save_path):
    import matplotlib.pyplot as plt

    rgb_mean = np.array([0.485, 0.456, 0.406])
    rgb_std = np.array([0.229, 0.224, 0.225])

    if isinstance(rgb, torch.Tensor):
        rgb = rgb.detach().cpu().numpy().transpose(1, 2, 0)
    rgb = rgb * rgb_std + rgb_mean
    rgb = np.clip(rgb, 0, 1)

    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy().squeeze()
    if isinstance(label, torch.Tensor):
        label = label.detach().cpu().numpy().squeeze()

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    axes[0].imshow(rgb)
    axes[0].set_title('RGB')
    axes[0].axis('off')

    axes[1].imshow(label, cmap='hot', vmin=0, vmax=1)
    axes[1].set_title('GT Confidence')
    axes[1].axis('off')

    axes[2].imshow(pred, cmap='hot', vmin=0, vmax=1)
    axes[2].set_title(f'Pred Confidence (max={pred.max():.2f})')
    axes[2].axis('off')

    # 叠加显示
    overlay = rgb.copy()
    overlay[:, :, 0] = np.clip(overlay[:, :, 0] + pred * 0.5, 0, 1)
    axes[3].imshow(overlay)
    axes[3].set_title('Overlay')
    axes[3].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ============================================================================
# 6. 训练
# ============================================================================
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0

    for batch in tqdm(loader, desc="Training"):
        rgb = batch['rgb'].to(device)
        dolp = batch['dolp'].to(device)
        aolp = batch['aolp'].to(device)
        target = batch['confidence'].to(device)

        optimizer.zero_grad()
        pred = model(rgb, dolp, aolp)
        loss = criterion(pred, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def validate(model, loader, criterion, device, save_dir, epoch):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for i, batch in enumerate(loader):
            rgb = batch['rgb'].to(device)
            dolp = batch['dolp'].to(device)
            aolp = batch['aolp'].to(device)
            target = batch['confidence'].to(device)

            pred = model(rgb, dolp, aolp)
            loss = criterion(pred, target)
            total_loss += loss.item()

            if i == 0:
                vis_dir = os.path.join(save_dir, 'visualizations')
                os.makedirs(vis_dir, exist_ok=True)
                save_visualization(rgb[0], pred[0], target[0],
                                   os.path.join(vis_dir, f'epoch_{epoch}.png'))

    return total_loss / len(loader)


def main(args):
    setup_wsl_environment()
    device = get_device()

    print("\n" + "="*60)
    print("PolarConfidenceNet - 偏振置信度图生成")
    print("="*60)

    train_dataset = PolarConfidenceDataset(args.data_dir, args.img_size, 'train')
    val_dataset = PolarConfidenceDataset(args.data_dir, args.img_size, 'val')

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)

    model = PolarConfidenceNet(tau=args.tau).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = ConfidenceLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(args.save_dir, exist_ok=True)

    best_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = validate(model, val_loader, criterion, device, args.save_dir, epoch)

        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        scheduler.step()

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': best_loss,
            }, os.path.join(args.save_dir, 'best_model.pth'))
            print("Saved best model!")

    print("\nTraining complete!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--img_size', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--tau', type=float, default=5.0)
    parser.add_argument('--save_dir', type=str, default='experiments/polar_confidence')
    args = parser.parse_args()
    main(args)
