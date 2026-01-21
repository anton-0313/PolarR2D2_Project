"""
Polar-R2D2-v2 损失函数 - 物理约束版
包含: Circle Loss, 斯托克斯流形约束, 物理门控抑制
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

class CircleLoss(nn.Module):
    """
    Circle Loss (Sun et al., CVPR 2020)
    用于强监督描述符学习，无需修改
    """
    def __init__(self, m: float = 0.25, gamma: float = 256.0):
        super().__init__()
        self.m = m
        self.gamma = gamma

    def forward(self, sp: torch.Tensor, sn: torch.Tensor) -> torch.Tensor:
        # 自适应边界
        alpha_p = torch.clamp_min(1.0 + self.m - sp.detach(), min=0.0)
        alpha_n = torch.clamp_min(sn.detach() + self.m, min=0.0)

        # Logits
        logit_p = -self.gamma * alpha_p * (sp - 1.0 + self.m)
        logit_n = self.gamma * alpha_n * (sn - self.m)

        # 数值稳定性截断 (防止 NaN)
        logit_p = torch.clamp(logit_p, max=80.0)
        logit_n = torch.clamp(logit_n, max=80.0)

        # Softplus 形式
        loss = torch.log1p(
            torch.sum(torch.exp(logit_n), dim=-1) * torch.exp(logit_p)
        )
        return loss.mean()

class StokesManifoldLoss(nn.Module):
    """
    [NEW] 斯托克斯流形损失
    替代输出层的 Softplus/Sqrt 硬约束。
    惩罚违背 S0 >= sqrt(S1^2 + S2^2) 的预测点。
    """
    def __init__(self, epsilon: float = 1e-6):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, stokes_pred: torch.Tensor) -> torch.Tensor:
        """
        Args:
            stokes_pred: (B, 9, H, W) 或 (B, 3, H, W) 的预测张量
                         假设通道顺序为 [S0, S1, S2] 或 [S0_RGB, S1_RGB, S2_RGB]
        """
        # 假设输入是 9 通道: [S0_rgb, S1_rgb, S2_rgb]
        # 我们按 RGB 分别计算，或者取平均
        if stokes_pred.shape[1] == 9:
            s0 = stokes_pred[:, 0:3, :, :]
            s1 = stokes_pred[:, 3:6, :, :]
            s2 = stokes_pred[:, 6:9, :, :]
        elif stokes_pred.shape[1] == 3: # 假设是单通道偏振
            s0, s1, s2 = stokes_pred[:, 0:1], stokes_pred[:, 1:2], stokes_pred[:, 2:3]
        else:
            return torch.tensor(0.0, device=stokes_pred.device) # 如果没有斯托克斯输出，跳过

        # 计算线偏振强度 P_lin
        p_lin = torch.sqrt(s1**2 + s2**2 + self.epsilon)

        # 物理约束: S0 必须大于等于 P_lin
        # Loss = ReLU(P_lin - S0)^2
        # 只有当 P_lin > S0 (违背物理) 时才产生 Loss
        violation = F.relu(p_lin - s0)
        loss = torch.mean(violation ** 2)
        
        return loss

class PolarLoss(nn.Module):
    """
    Polar-R2D2-v2 主损失函数
    集成: 描述符学习 + 检测一致性 + 物理抑制 + 流形约束
    """
    def __init__(
        self,
        lambda_det: float = 1.0,   # 检测一致性权重
        lambda_phy: float = 0.5,   # 物理抑制权重
        lambda_mani: float = 0.1,  # [NEW] 流形约束权重
        margin: float = 0.25,
        gamma: float = 256.0,
        penalty: float = 1.0       # 描述符对不可靠点的惩罚
    ):
        super().__init__()
        self.lambda_det = lambda_det
        self.lambda_phy = lambda_phy
        self.lambda_mani = lambda_mani
        self.penalty = penalty

        self.circle_loss = CircleLoss(m=margin, gamma=gamma)
        self.manifold_loss = StokesManifoldLoss()

    def forward(
        self,
        output_source: Dict[str, torch.Tensor],
        output_target: Dict[str, torch.Tensor],
        warp_matrix: torch.Tensor,
        valid_mask: torch.Tensor = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        
        B = warp_matrix.shape[0]
        device = warp_matrix.device

        # 1. 解包模型输出
        # 描述符 (B, C, H, W)
        D1, D2 = output_source['descriptors'], output_target['descriptors']
        # 可靠性 (B, 1, H, W)
        R1, R2 = output_source['reliability'], output_target['reliability']
        # 检测热图 (B, 1, H, W)
        H1, H2 = output_source['detection'], output_target['detection']
        # 抑制掩码 (B, 1, H, W) - 这里的 mask 应该是 M_supp (1代表反光/坏点)
        M_supp1 = output_source.get('mask_supp', None) 
        
        # [NEW] 斯托克斯预测 (如果有重建头)
        S_pred1 = output_source.get('stokes_pred', None)

        _, C, H, W = D1.shape

        # ==========================================
        # Step 1: 几何变换 (SE(2) Compatible)
        # ==========================================
        # 生成网格
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=device),
            torch.linspace(-1, 1, W, device=device),
            indexing='ij'
        )
        # (B, H, W, 3) 齐次坐标
        grid_homo = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
        
        # 应用变换矩阵 (B, 3, 3)
        # 注意: 如果是 SE(2)，最后一行是 [0,0,1]，除法不改变结果，但保留除法以兼容性更好
        warped_grid_flat = torch.bmm(grid_homo.reshape(B, -1, 3), warp_matrix.transpose(1, 2))
        warped_grid = warped_grid_flat.reshape(B, H, W, 3)
        # 归一化坐标 (u/w, v/w)
        warped_grid = warped_grid[..., :2] / (warped_grid[..., 2:3] + 1e-8)

        # 计算几何有效掩码 (在图像边界内)
        geom_mask = (warped_grid[..., 0] > -1) & (warped_grid[..., 0] < 1) & \
                    (warped_grid[..., 1] > -1) & (warped_grid[..., 1] < 1) # (B, H, W)

        # ==========================================
        # Step 2: 采样与一致性 (Sampling)
        # ==========================================
        # 将 target 的图 warp 回 source 的视角进行对比
        D2_warped = F.grid_sample(D2, warped_grid, align_corners=False, padding_mode='zeros')
        R2_warped = F.grid_sample(R2, warped_grid, align_corners=False, padding_mode='zeros')
        H2_warped = F.grid_sample(H2, warped_grid, align_corners=False, padding_mode='zeros')

        # 联合有效性: 几何有效 & 外部掩码
        if valid_mask is not None:
             # 确保 mask 尺寸匹配
            if valid_mask.shape[-2:] != (H, W):
                valid_mask = F.interpolate(valid_mask, (H, W), mode='nearest')
            final_mask = geom_mask & (valid_mask.squeeze(1) > 0.5)
        else:
            final_mask = geom_mask

        # ==========================================
        # Step 3: 计算各部分损失
        # ==========================================
        
        # --- Loss 1: 描述符损失 (Circle Loss) ---
        # 联合可靠性: 只有两张图都认为可靠的地方，才计算描述符 Loss
        R_joint = R1 * R2_warped * final_mask.unsqueeze(1)
        
        loss_desc = torch.tensor(0.0, device=device)
        # 为了节省显存，这里随机采样部分点计算，或者展平计算
        # 这里简化为展平计算 (实际工程中可能限制采样点数)
        valid_indices = final_mask.view(-1)
        if valid_indices.sum() > 0:
            # 展平
            d1_flat = D1.permute(0, 2, 3, 1).reshape(-1, C)[valid_indices]
            d2_flat = D2_warped.permute(0, 2, 3, 1).reshape(-1, C)[valid_indices]
            r_flat = R_joint.view(-1)[valid_indices]

            # 简单的 Batch 内 Circle Loss (实际可能需要更复杂的挖掘)
            # 计算相似度
            sim_mat = torch.matmul(d1_flat, d2_flat.T)
            
            # 正样本 (对角线)
            pos_mask = torch.eye(sim_mat.shape[0], device=device).bool()
            sp = sim_mat[pos_mask]
            sn = sim_mat[~pos_mask].view(sim_mat.shape[0], -1)

            # 基础 Loss
            raw_loss = self.circle_loss(sp, sn)
            
            # 不确定性加权: 可靠性高的地方权重高，可靠性低的地方惩罚网络
            # Loss = L_circle * R + penalty * (1 - R)
            loss_desc = raw_loss * r_flat.mean() + self.penalty * (1.0 - r_flat.mean())

        # --- Loss 2: 检测一致性 (Peaky Consistency) ---
        # 强制 Source 和 Target 在相同物理位置的 Heatmap 响应一致
        diff_h = (H1 - H2_warped) ** 2
        loss_det = (diff_h * final_mask.unsqueeze(1)).sum() / (final_mask.sum() + 1e-8)

        # --- Loss 3: 物理抑制 (Suppression) ---
        # 如果 M_supp 很高(反光)，强制 H (检测) 和 R (可靠性) 为 0
        loss_phy = torch.tensor(0.0, device=device)
        if M_supp1 is not None:
            # M_supp 是 1 代表反光/坏点
            # 我们希望在 M_supp=1 的地方，H 和 R 趋近于 0
            # 损失 = mask * (H^2 + R^2)
            suppression_target = (H1 ** 2 + R1 ** 2)
            loss_phy = (M_supp1 * suppression_target).mean()

        # --- Loss 4: [NEW] 流形约束 (Manifold Constraint) ---
        # 替代 Softplus，强制输出符合物理
        loss_mani = torch.tensor(0.0, device=device)
        if S_pred1 is not None:
            loss_mani = self.manifold_loss(S_pred1)

        # ==========================================
        # 总损失
        # ==========================================
        total_loss = loss_desc + \
                     self.lambda_det * loss_det + \
                     self.lambda_phy * loss_phy + \
                     self.lambda_mani * loss_mani

        loss_dict = {
            'loss_total': total_loss.item(),
            'loss_desc': loss_desc.item(),
            'loss_det': loss_det.item(),
            'loss_phy': loss_phy.item(),
            'loss_mani': loss_mani.item()
        }

        return total_loss, loss_dict