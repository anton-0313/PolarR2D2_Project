"""
偏振引导的角点检测训练脚本 v4 - 修复欠拟合

1. 语义级物理屏蔽 (Hard Semantic Decoupling)
2. 指数级DoLP门控 (Exponential DoLP-Gate) - τ可学习
3. U-Net跳跃连接 (Skip-Connection Architecture)
4. 渐进式稀疏损失 (Progressive Sparsity Loss) - 权重退火
5. 正样本增益 (Positive Sample Boosting)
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
# 1. 语义级物理屏蔽配置
# ============================================================================
# 禁止区域：天空(6,10,26)、植被(14)、动态物体(11-18)
FORBIDDEN_CLASSES = {6, 10, 11, 12, 13, 14, 15, 16, 17, 18, 26, 255}
SAFETY_MARGIN = 5  # 5像素安全边界


def create_hard_semantic_mask(semantic, img_size):
    """
    创建硬语义掩码，禁止区域及其5像素边界内不允许任何角点

    Args:
        semantic: 语义标签图 (H, W)
        img_size: 目标尺寸
    Returns:
        mask: 二值掩码 (H, W), 1=允许, 0=禁止
    """
    semantic = cv2.resize(semantic, (img_size, img_size), interpolation=cv2.INTER_NEAREST)

    # 初始化禁止区域
    forbidden = np.zeros_like(semantic, dtype=np.uint8)
    for cls in FORBIDDEN_CLASSES:
        forbidden[semantic == cls] = 1

    # 膨胀5像素作为安全边界
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SAFETY_MARGIN*2+1, SAFETY_MARGIN*2+1))
    forbidden_dilated = cv2.dilate(forbidden, kernel, iterations=1)

    # 允许区域 = 1 - 禁止区域
    mask = 1.0 - forbidden_dilated.astype(np.float32)
    return mask


def detect_corners_strict(image, semantic_mask, method='harris', threshold=0.01):
    """
    严格角点检测：语义禁止区域强制置0

    Args:
        image: 灰度图 (H, W), float32, [0, 1]
        semantic_mask: 语义掩码 (H, W), 1=允许, 0=禁止
        method: 'harris' 或 'shi-tomasi'
        threshold: 响应阈值
    Returns:
        corners: 角点热图 (H, W), float32, [0, 1]
    """
    img_uint8 = (image * 255).astype(np.uint8)

    if method == 'harris':
        response = cv2.cornerHarris(img_uint8, blockSize=2, ksize=3, k=0.04)
        # 硬截断：禁止区域响应强制为0
        response = response * semantic_mask
        response = cv2.dilate(response, None)
        if response.max() > response.min():
            response = (response - response.min()) / (response.max() - response.min() + 1e-8)
        corners = np.zeros_like(response)
        corners[response > threshold] = response[response > threshold]
    else:  # shi-tomasi
        # 在掩码区域检测角点
        img_masked = (img_uint8 * semantic_mask).astype(np.uint8)
        corners_pts = cv2.goodFeaturesToTrack(
            img_masked, maxCorners=500, qualityLevel=threshold,
            minDistance=5, blockSize=3
        )
        corners = np.zeros_like(image)
        if corners_pts is not None:
            for pt in corners_pts:
                x, y = int(pt[0, 0]), int(pt[0, 1])
                if 0 <= x < corners.shape[1] and 0 <= y < corners.shape[0]:
                    if semantic_mask[y, x] > 0:
                        corners[y, x] = 1.0

    # 最小高斯模糊 -> 改为更宽的收敛漏斗
    corners = cv2.GaussianBlur(corners.astype(np.float32), (7, 7), 1.5)
    if corners.max() > 0:
        corners = corners / corners.max()

    # 最终硬截断
    corners = corners * semantic_mask
    return corners


# ============================================================================
# 2. 数据集
# ============================================================================
class PolarCornerDataset(Dataset):
    """偏振角点检测数据集 - 带硬语义屏蔽"""

    def __init__(self, root_dir, img_size=256, split='train', corner_method='harris'):
        self.root_dir = Path(root_dir)
        self.img_size = img_size
        self.split = split
        self.corner_method = corner_method

        # 检测目录结构
        self.dir_type = 'mcubes' if (self.root_dir / 'polL_color').exists() else 'simple'

        # 读取文件列表
        list_file = self.root_dir / 'list_folder' / f'{split}.txt'
        if not list_file.exists():
            list_file = self.root_dir / 'list_folder' / 'all.txt'
        if list_file.exists():
            with open(list_file, 'r') as f:
                self.file_list = [line.strip() for line in f.readlines()]
        else:
            rgb_dir = self.root_dir / ('polL_color' if self.dir_type == 'mcubes' else 'rgb')
            self.file_list = [f.stem for f in rgb_dir.glob('*.png')]

        # 检查语义标签
        self.has_semantic = (self.root_dir / 'SS').exists()

        # ImageNet归一化
        self.rgb_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.rgb_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        print(f"[Dataset] {split}: {len(self.file_list)} images, semantic={self.has_semantic}")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_id = self.file_list[idx]

        # 加载RGB
        rgb_path = self.root_dir / ('polL_color' if self.dir_type == 'mcubes' else 'rgb') / f'{file_id}.png'
        rgb = cv2.imread(str(rgb_path))
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.img_size, self.img_size))

        # 加载语义掩码
        if self.has_semantic:
            sem_path = self.root_dir / 'SS' / f'{file_id}.png'
            semantic = cv2.imread(str(sem_path), cv2.IMREAD_GRAYSCALE)
            semantic_mask = create_hard_semantic_mask(semantic, self.img_size)
        else:
            semantic_mask = np.ones((self.img_size, self.img_size), dtype=np.float32)

        # 生成角点标签（带硬语义屏蔽）
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        corner_label = detect_corners_strict(gray, semantic_mask, method=self.corner_method)

        # RGB归一化
        rgb = rgb.astype(np.float32) / 255.0
        rgb = (rgb - self.rgb_mean) / self.rgb_std

        # 加载DoLP
        dolp_path = self.root_dir / ('polL_dolp' if self.dir_type == 'mcubes' else 'dolp') / f'{file_id}.npy'
        dolp = np.load(str(dolp_path))
        dolp = cv2.resize(dolp, (self.img_size, self.img_size))
        dolp = np.clip(dolp, 0, 1).astype(np.float32)

        # 加载AoLP
        if self.dir_type == 'mcubes':
            aolp_sin = np.load(str(self.root_dir / 'polL_aolp_sin' / f'{file_id}.npy'))
            aolp_cos = np.load(str(self.root_dir / 'polL_aolp_cos' / f'{file_id}.npy'))
        else:
            aolp_raw = np.load(str(self.root_dir / 'aolp' / f'{file_id}.npy'))
            aolp_sin = np.sin(2 * aolp_raw)
            aolp_cos = np.cos(2 * aolp_raw)
        aolp_sin = cv2.resize(aolp_sin, (self.img_size, self.img_size))
        aolp_cos = cv2.resize(aolp_cos, (self.img_size, self.img_size))
        aolp = np.stack([aolp_sin, aolp_cos], axis=0).astype(np.float32)

        # 转换为tensor
        rgb = torch.from_numpy(rgb.transpose(2, 0, 1))
        dolp = torch.from_numpy(dolp).unsqueeze(0)
        aolp = torch.from_numpy(aolp)
        corner_label = torch.from_numpy(corner_label).unsqueeze(0)
        semantic_mask = torch.from_numpy(semantic_mask).unsqueeze(0)

        return {
            'rgb': rgb, 'dolp': dolp, 'aolp': aolp,
            'corner_label': corner_label, 'semantic_mask': semantic_mask,
            'file_id': file_id
        }


# ============================================================================
# 3. 指数级DoLP门控融合 - τ可学习
# ============================================================================
class ExponentialDoLPGate(nn.Module):
    """
    指数级DoLP门控：Gate = exp(-τ * DoLP)
    τ为可学习参数，初始值5.0，让模型自动学习最优切换点
    """
    def __init__(self, tau=5.0):
        super().__init__()
        # τ可学习，初始值降为5.0
        self.tau = nn.Parameter(torch.tensor(tau, dtype=torch.float32))

    def forward(self, rgb_feat, polar_feat, dolp):
        dolp_down = F.interpolate(dolp, size=rgb_feat.shape[2:], mode='bilinear', align_corners=False)
        # 指数门控：DoLP高 -> Gate低 -> 偏振权重高
        gate = torch.exp(-self.tau.abs() * dolp_down)  # abs确保τ为正
        fused = rgb_feat * gate + polar_feat * (1 - gate)
        return fused


# ============================================================================
# 4. U-Net风格网络架构
# ============================================================================
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.conv(x)


class PolarCornerNet(nn.Module):
    """
    偏振引导角点检测网络 - U-Net架构
    - 指数级DoLP门控
    - 完整跳跃连接
    """
    def __init__(self, tau=10.0):
        super().__init__()

        # RGB Encoder
        self.rgb_enc1 = ConvBlock(3, 32)           # H
        self.rgb_enc2 = ConvBlock(32, 64, stride=2) # H/2
        self.rgb_enc3 = ConvBlock(64, 128, stride=2) # H/4

        # Polar Encoder (DoLP + AoLP = 3ch)
        self.polar_enc1 = ConvBlock(3, 32)
        self.polar_enc2 = ConvBlock(32, 64, stride=2)
        self.polar_enc3 = ConvBlock(64, 128, stride=2)

        # 指数级DoLP门控
        self.gate1 = ExponentialDoLPGate(tau)
        self.gate2 = ExponentialDoLPGate(tau)
        self.gate3 = ExponentialDoLPGate(tau)

        # Bottleneck
        self.bottleneck = ConvBlock(128, 256, stride=2)  # H/8

        # Decoder with Skip Connections
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)  # H/4
        self.dec3 = ConvBlock(128 + 128, 128)  # +skip from enc3

        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)   # H/2
        self.dec2 = ConvBlock(64 + 64, 64)     # +skip from enc2

        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)    # H
        self.dec1 = ConvBlock(32 + 32, 32)     # +skip from enc1

        # 输出头
        self.head = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid()
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, rgb, dolp, aolp):
        polar_input = torch.cat([dolp, aolp], dim=1)

        # Encoder
        rgb1 = self.rgb_enc1(rgb)           # (B, 32, H, W)
        polar1 = self.polar_enc1(polar_input)
        fused1 = self.gate1(rgb1, polar1, dolp)

        rgb2 = self.rgb_enc2(rgb1)          # (B, 64, H/2, W/2)
        polar2 = self.polar_enc2(polar1)
        fused2 = self.gate2(rgb2, polar2, dolp)

        rgb3 = self.rgb_enc3(rgb2)          # (B, 128, H/4, W/4)
        polar3 = self.polar_enc3(polar2)
        fused3 = self.gate3(rgb3, polar3, dolp)

        # Bottleneck
        x = self.bottleneck(fused3)         # (B, 256, H/8, W/8)

        # Decoder with Skip Connections
        x = self.up3(x)                     # (B, 128, H/4, W/4)
        x = torch.cat([x, fused3], dim=1)   # Skip connection
        x = self.dec3(x)

        x = self.up2(x)                     # (B, 64, H/2, W/2)
        x = torch.cat([x, fused2], dim=1)
        x = self.dec2(x)

        x = self.up1(x)                     # (B, 32, H, W)
        x = torch.cat([x, fused1], dim=1)
        x = self.dec1(x)

        return self.head(x)


# ============================================================================
# 5. 渐进式稀疏损失函数 - 权重退火 + 正样本增益
# ============================================================================
class ProgressiveSparseCornerLoss(nn.Module):
    """
    渐进式稀疏损失：解决欠拟合问题

    - Warm-up阶段(前15 epoch): 只用基础Focal Loss，让模型先学会产生热图
    - 退火阶段(15 epoch后): 逐步增加稀疏惩罚项
    - 正样本增益: 强制拉高GT区域的响应
    """
    def __init__(self, focal_gamma=2.0, focal_alpha=0.75,
                 sparse_weight=0.5, sharp_weight=0.1, spatial_weight=0.2,
                 pos_gain=20.0, warmup_epochs=15, anneal_epochs=20):
        super().__init__()
        # 基础参数
        self.base_gamma = focal_gamma
        self.alpha = focal_alpha
        # 目标权重（退火后的最终值）
        self.target_sparse_weight = sparse_weight
        self.target_sharp_weight = sharp_weight
        self.target_spatial_weight = spatial_weight
        # 正样本增益
        self.pos_gain = pos_gain
        # 退火配置
        self.warmup_epochs = warmup_epochs
        self.anneal_epochs = anneal_epochs
        # 当前epoch（通过step方法更新）
        self.current_epoch = 0
        # 当前有效权重
        self.gamma = focal_gamma
        self.sparse_weight = 0.0
        self.sharp_weight = 0.0
        self.spatial_weight = 0.0
        # 空间排他性池化
        self.pool = nn.AvgPool2d(5, stride=1, padding=2)

    def step(self, epoch):
        """更新当前epoch，计算退火后的权重"""
        self.current_epoch = epoch

        if epoch <= self.warmup_epochs:
            # Warm-up阶段：只用基础Focal Loss
            self.gamma = self.base_gamma
            self.sparse_weight = 0.0
            self.sharp_weight = 0.0
            self.spatial_weight = 0.0
        else:
            # 退火阶段：线性增加权重
            progress = min(1.0, (epoch - self.warmup_epochs) / self.anneal_epochs)
            self.gamma = self.base_gamma + progress * 3.0  # 2.0 -> 5.0
            self.sparse_weight = progress * self.target_sparse_weight
            self.sharp_weight = progress * self.target_sharp_weight
            self.spatial_weight = progress * self.target_spatial_weight

        return {
            'gamma': self.gamma,
            'sparse': self.sparse_weight,
            'sharp': self.sharp_weight,
            'spatial': self.spatial_weight
        }

    def forward(self, pred, target, mask=None):
        # 1. Focal Loss with 正样本增益
        bce = -(target * torch.log(pred + 1e-8) + (1 - target) * torch.log(1 - pred + 1e-8))
        pt = torch.where(target > 0.5, pred, 1 - pred)
        focal_weight = (1 - pt) ** self.gamma
        alpha_weight = torch.where(target > 0.5, self.alpha, 1 - self.alpha)

        # 正样本增益：对GT>0.5的像素施加额外增益，强制拉高响应
        pos_boost = torch.where(target > 0.5,
                                torch.ones_like(target) * self.pos_gain,
                                torch.ones_like(target))
        focal_loss = alpha_weight * focal_weight * bce * pos_boost

        if mask is not None:
            focal_loss = focal_loss * mask
        focal_loss = focal_loss.mean()

        # 2. 空间排他性损失（退火后生效）
        spatial_loss = torch.mean(pred * self.pool(pred)) * self.spatial_weight

        # 3. L1稀疏正则（退火后生效）
        sparse_loss = torch.mean(pred) * self.sparse_weight

        # 4. 锐化项（退火后生效）
        sharp_loss = torch.mean(4 * pred * (1 - pred)) * self.sharp_weight

        total = focal_loss + spatial_loss + sparse_loss + sharp_loss
        return total


# ============================================================================
# 6. 可视化
# ============================================================================
def save_visualization(rgb, pred, label, mask, save_path):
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
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy().squeeze()

    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title('RGB')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(mask, cmap='gray')
    axes[0, 1].set_title('Semantic Mask (white=allowed)')
    axes[0, 1].axis('off')

    # 预测叠加
    pred_overlay = rgb.copy()
    pred_overlay[:, :, 0] = np.clip(pred_overlay[:, :, 0] + pred * 0.8, 0, 1)
    axes[1, 0].imshow(pred_overlay)
    axes[1, 0].set_title(f'Prediction (max={pred.max():.3f})')
    axes[1, 0].axis('off')

    # 标签叠加
    label_overlay = rgb.copy()
    label_overlay[:, :, 0] = np.clip(label_overlay[:, :, 0] + label * 0.8, 0, 1)
    axes[1, 1].imshow(label_overlay)
    axes[1, 1].set_title('Ground Truth')
    axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ============================================================================
# 7. 训练循环 - 增加Max Pred监控
# ============================================================================
def train_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0.0
    max_preds = []

    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    for batch in pbar:
        rgb = batch['rgb'].to(device)
        dolp = batch['dolp'].to(device)
        aolp = batch['aolp'].to(device)
        label = batch['corner_label'].to(device)
        mask = batch['semantic_mask'].to(device)

        optimizer.zero_grad()
        pred = model(rgb, dolp, aolp)
        pred = pred * mask

        loss = criterion(pred, label, mask)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        batch_max = pred.max().item()
        max_preds.append(batch_max)
        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'max': f"{batch_max:.3f}"})

    avg_max_pred = np.mean(max_preds)
    return total_loss / len(loader), avg_max_pred


def validate(model, loader, criterion, device, save_dir, epoch):
    model.eval()
    total_loss = 0.0
    max_preds = []

    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, desc="Validating")):
            rgb = batch['rgb'].to(device)
            dolp = batch['dolp'].to(device)
            aolp = batch['aolp'].to(device)
            label = batch['corner_label'].to(device)
            mask = batch['semantic_mask'].to(device)

            pred = model(rgb, dolp, aolp)
            pred = pred * mask

            loss = criterion(pred, label, mask)
            total_loss += loss.item()
            max_preds.append(pred.max().item())

            if i == 0:
                vis_dir = os.path.join(save_dir, 'visualizations')
                os.makedirs(vis_dir, exist_ok=True)
                save_visualization(
                    rgb[0], pred[0], label[0], mask[0],
                    os.path.join(vis_dir, f'epoch_{epoch}.png')
                )

    avg_max_pred = np.mean(max_preds)
    return total_loss / len(loader), avg_max_pred


def main(args):
    setup_wsl_environment()
    device = get_device()

    print("\n" + "="*60)
    print("PolarCornerNet v4 - 修复欠拟合")
    print("="*60)

    # 数据
    train_dataset = PolarCornerDataset(
        args.data_dir, img_size=args.img_size, split='train',
        corner_method=args.corner_method
    )
    val_dataset = PolarCornerDataset(
        args.data_dir, img_size=args.img_size, split='val',
        corner_method=args.corner_method
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    # 模型 - τ初始值降为5.0
    model = PolarCornerNet(tau=args.tau).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 渐进式损失函数
    criterion = ProgressiveSparseCornerLoss(
        focal_gamma=args.focal_gamma,
        focal_alpha=args.focal_alpha,
        sparse_weight=args.sparse_weight,
        sharp_weight=args.sharp_weight,
        spatial_weight=args.spatial_weight,
        pos_gain=args.pos_gain,
        warmup_epochs=args.warmup_epochs,
        anneal_epochs=args.anneal_epochs
    )
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    os.makedirs(args.save_dir, exist_ok=True)

    # 训练
    best_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        # 更新损失函数权重（退火）
        loss_weights = criterion.step(epoch)

        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"Loss weights: γ={loss_weights['gamma']:.2f}, sparse={loss_weights['sparse']:.3f}, "
              f"sharp={loss_weights['sharp']:.3f}, spatial={loss_weights['spatial']:.3f}")
        print(f"{'='*60}")

        train_loss, train_max = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        print(f"Train Loss: {train_loss:.4f}, Max Pred: {train_max:.3f}")

        val_loss, val_max = validate(model, val_loader, criterion, device, args.save_dir, epoch)
        print(f"Val Loss: {val_loss:.4f}, Max Pred: {val_max:.3f}")

        # 获取当前τ值
        tau_values = [model.gate1.tau.item(), model.gate2.tau.item(), model.gate3.tau.item()]
        print(f"τ values: {[f'{t:.2f}' for t in tau_values]}")

        scheduler.step()
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")

        # 检查Max Pred是否突破0.5
        if val_max > 0.5:
            print("✓ Max Pred > 0.5 达成!")

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': best_loss,
            }, os.path.join(args.save_dir, 'best_model.pth'))
            print("Saved best model!")

        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
            }, os.path.join(args.save_dir, f'checkpoint_{epoch}.pth'))

    print("\nTraining complete!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PolarCornerNet v4 - 修复欠拟合')

    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--img_size', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--corner_method', type=str, default='harris', choices=['harris', 'shi-tomasi'])

    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)

    # 指数门控参数 - τ初始值降为5.0
    parser.add_argument('--tau', type=float, default=5.0)

    # 损失函数参数
    parser.add_argument('--focal_gamma', type=float, default=2.0)
    parser.add_argument('--focal_alpha', type=float, default=0.75)
    parser.add_argument('--sparse_weight', type=float, default=0.3)
    parser.add_argument('--sharp_weight', type=float, default=0.1)
    parser.add_argument('--spatial_weight', type=float, default=0.1)

    # 正样本增益
    parser.add_argument('--pos_gain', type=float, default=20.0)

    # 退火参数
    parser.add_argument('--warmup_epochs', type=int, default=15)
    parser.add_argument('--anneal_epochs', type=int, default=20)

    parser.add_argument('--save_dir', type=str, default='experiments/polar_corner_v5')

    args = parser.parse_args()
    main(args)
