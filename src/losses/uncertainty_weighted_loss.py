"""
自动加权多任务损失 - 解决损失函数量级不平衡
使用Uncertainty Weighting (Cipolla et al.)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class UncertaintyWeightedLoss(nn.Module):
    """
    自动学习多任务损失的权重平衡
    避免手动调参地狱

    原理: L_total = Σ (1/(2σ²)) · L_i + log(σ)
    网络会自动学习每个任务的不确定性σ
    """

    def __init__(self):
        super().__init__()

        # 可学习的log(σ²)参数
        self.log_var_reliability = nn.Parameter(torch.zeros(1))
        self.log_var_descriptor = nn.Parameter(torch.zeros(1))
        self.log_var_suppress = nn.Parameter(torch.zeros(1))

    def forward(self, losses_dict):
        """
        输入: dict with keys ['reliability', 'descriptor', 'suppress']
        输出: 加权后的总损失
        """
        L_rel = losses_dict['reliability']
        L_desc = losses_dict['descriptor']
        L_sup = losses_dict['suppress']

        # 自动加权
        precision_rel = torch.exp(-self.log_var_reliability)
        precision_desc = torch.exp(-self.log_var_descriptor)
        precision_sup = torch.exp(-self.log_var_suppress)

        total_loss = (
            precision_rel * L_rel + self.log_var_reliability +
            precision_desc * L_desc + self.log_var_descriptor +
            precision_sup * L_sup + self.log_var_suppress
        )

        return total_loss, {
            'weight_reliability': precision_rel.item(),
            'weight_descriptor': precision_desc.item(),
            'weight_suppress': precision_sup.item()
        }


class SmoothAPLoss(nn.Module):
    """
    Smooth-AP Loss (替代难实现的Parameterized AP Loss)
    使用可微分的sigmoid近似排序
    """

    def __init__(self, temperature=0.01):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(temperature))

    def forward(self, scores, labels):
        """
        scores: (N,) 预测的可靠性得分
        labels: (N,) 二值标签 (1=正样本, 0=负样本)
        """
        # 确保temperature在合理范围
        temp = torch.clamp(self.temperature, 0.001, 1.0)

        # 计算所有样本对的得分差
        diff = scores.unsqueeze(1) - scores.unsqueeze(0)  # (N, N)

        # Sigmoid近似阶跃函数
        rank_weights = torch.sigmoid(diff / temp)

        # 计算AP (简化版)
        pos_mask = labels.unsqueeze(1)  # (N, 1)
        neg_mask = 1 - labels.unsqueeze(0)  # (1, N)

        # 正样本排在负样本前面的概率
        correct_pairs = rank_weights * pos_mask * neg_mask
        ap = correct_pairs.sum() / (pos_mask.sum() * neg_mask.sum() + 1e-8)

        return 1.0 - ap  # 最小化损失


class CircleLoss(nn.Module):
    """
    Circle Loss for descriptor learning
    动态加权Hard Negatives
    """

    def __init__(self, m=0.25, gamma=256):
        super().__init__()
        self.m = m      # margin
        self.gamma = gamma  # scale factor

    def forward(self, embeddings, labels):
        """
        embeddings: (N, D) L2归一化的描述子
        labels: (N,) 样本ID
        """
        # 计算余弦相似度矩阵
        sim_mat = torch.matmul(embeddings, embeddings.t())  # (N, N)

        # 正负样本掩膜
        labels = labels.unsqueeze(1)
        pos_mask = (labels == labels.t()).float()
        neg_mask = (labels != labels.t()).float()

        # Circle Loss的动态权重
        pos_optimal = 1 - self.m
        neg_optimal = self.m

        # 正样本: 希望相似度接近1-m
        alpha_p = torch.clamp(pos_optimal - sim_mat.detach(), min=0)
        logit_p = alpha_p * (sim_mat - pos_optimal) * self.gamma

        # 负样本: 希望相似度低于m
        alpha_n = torch.clamp(sim_mat.detach() - neg_optimal, min=0)
        logit_n = alpha_n * (sim_mat - neg_optimal) * self.gamma

        # 组合损失
        loss = torch.logsumexp(logit_p * pos_mask, dim=1) + \
               torch.logsumexp(logit_n * neg_mask, dim=1)

        return loss.mean()


class SemanticSuppressionLoss(nn.Module):
    """
    语义抑制损失: 强制不稳定区域输出为零
    """

    def forward(self, detection, reliability, unstable_mask):
        """
        detection: (B, 1, H, W)
        reliability: (B, 1, H, W)
        unstable_mask: (B, 1, H, W) 水面/天空/动态物体=1
        """
        # 在不稳定区域,H和R应该为0
        suppress_loss = (
            (detection ** 2) * unstable_mask +
            (reliability ** 2) * unstable_mask
        ).mean()

        return suppress_loss


class PolarR2D2LossFixed(nn.Module):
    """
    完整的损失函数系统 (修正版)
    """

    def __init__(self):
        super().__init__()

        self.smooth_ap_loss = SmoothAPLoss()
        self.circle_loss = CircleLoss(m=0.25, gamma=256)
        self.suppress_loss = SemanticSuppressionLoss()
        self.uncertainty_weighting = UncertaintyWeightedLoss()

    def forward(self, outputs, targets):
        """
        outputs: 模型输出字典
        targets: 标签字典
        """
        # 1. 可靠性损失 (Smooth-AP)
        L_reliability = self.smooth_ap_loss(
            outputs['reliability'].flatten(),
            targets['repeatability_labels'].flatten()
        )

        # 2. 描述符损失 (Circle Loss)
        L_descriptor = self.circle_loss(
            outputs['descriptors_sampled'],  # 采样的描述子
            targets['correspondence_ids']
        )

        # 3. 语义抑制损失
        L_suppress = self.suppress_loss(
            outputs['detection'],
            outputs['reliability'],
            targets['unstable_mask']
        )

        # 4. 自动加权
        losses_dict = {
            'reliability': L_reliability,
            'descriptor': L_descriptor,
            'suppress': L_suppress
        }

        total_loss, weights = self.uncertainty_weighting(losses_dict)

        return total_loss, {
            'total': total_loss.item(),
            'reliability': L_reliability.item(),
            'descriptor': L_descriptor.item(),
            'suppress': L_suppress.item(),
            **weights
        }
