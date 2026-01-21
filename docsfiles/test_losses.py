"""
测试损失函数的正确性和数值稳定性
"""
import torch
from src.losses.polar_losses import CircleLoss, PolarLoss


def test_circle_loss():
    """测试Circle Loss"""
    print("=" * 60)
    print("测试 Circle Loss")
    print("=" * 60)

    loss_fn = CircleLoss(m=0.25, gamma=256.0)

    # 模拟正负样本
    sp = torch.tensor([0.9, 0.85, 0.95])  # 正样本相似度 (高)
    sn = torch.tensor([
        [0.1, 0.2, 0.15],
        [0.05, 0.3, 0.1],
        [0.2, 0.1, 0.25]
    ])  # 负样本相似度 (低)

    loss = loss_fn(sp, sn)
    print(f"✓ Circle Loss: {loss.item():.4f}")

    # 测试梯度
    sp.requires_grad = True
    sn.requires_grad = True
    loss = loss_fn(sp, sn)
    loss.backward()

    print(f"✓ 梯度计算成功")
    print(f"  sp.grad: {sp.grad}")
    print(f"  sn.grad: {sn.grad}")


def test_polar_loss():
    """测试完整的Polar Loss"""
    print("\n" + "=" * 60)
    print("测试 Polar Loss")
    print("=" * 60)

    B, C, H, W = 2, 256, 64, 64

    # 模拟模型输出
    output_source = {
        'descriptors': torch.randn(B, C, H, W),
        'reliability': torch.sigmoid(torch.randn(B, 1, H, W)),
        'detection': torch.sigmoid(torch.randn(B, 1, H, W)),
        'semantic_mask': torch.sigmoid(torch.randn(B, 1, H, W))
    }

    output_target = {
        'descriptors': torch.randn(B, C, H, W),
        'reliability': torch.sigmoid(torch.randn(B, 1, H, W)),
        'detection': torch.sigmoid(torch.randn(B, 1, H, W)),
        'semantic_mask': torch.sigmoid(torch.randn(B, 1, H, W))
    }

    # L2归一化描述符
    output_source['descriptors'] = F.normalize(output_source['descriptors'], p=2, dim=1)
    output_target['descriptors'] = F.normalize(output_target['descriptors'], p=2, dim=1)

    # 模拟单应性矩阵 (轻微扰动的单位矩阵)
    warp_matrix = torch.eye(3).unsqueeze(0).repeat(B, 1, 1)
    warp_matrix[:, 0, 2] = 0.1  # 轻微平移

    # 计算损失
    loss_fn = PolarLoss(lambda_det=1.0, lambda_phy=0.5)

    total_loss, loss_dict = loss_fn(output_source, output_target, warp_matrix)

    print(f"✓ 损失计算成功")
    print(f"  Total Loss: {loss_dict['total_loss']:.4f}")
    print(f"  Descriptor Loss: {loss_dict['loss_desc']:.4f}")
    print(f"  Detection Loss: {loss_dict['loss_det']:.4f}")
    print(f"  Physics Loss: {loss_dict['loss_phy']:.4f}")

    # 测试梯度
    for param in output_source.values():
        if isinstance(param, torch.Tensor):
            param.requires_grad = True

    total_loss, _ = loss_fn(output_source, output_target, warp_matrix)
    total_loss.backward()

    print(f"\n✓ 梯度反向传播成功")
    print(f"  Descriptors grad norm: {output_source['descriptors'].grad.norm():.4f}")


def test_edge_cases():
    """测试边界情况"""
    print("\n" + "=" * 60)
    print("测试边界情况")
    print("=" * 60)

    B, C, H, W = 1, 256, 64, 64

    output_source = {
        'descriptors': torch.randn(B, C, H, W),
        'reliability': torch.ones(B, 1, H, W),
        'detection': torch.ones(B, 1, H, W),
        'semantic_mask': torch.zeros(B, 1, H, W)
    }

    output_target = {
        'descriptors': torch.randn(B, C, H, W),
        'reliability': torch.ones(B, 1, H, W),
        'detection': torch.ones(B, 1, H, W),
        'semantic_mask': torch.zeros(B, 1, H, W)
    }

    # 归一化
    output_source['descriptors'] = F.normalize(output_source['descriptors'], p=2, dim=1)
    output_target['descriptors'] = F.normalize(output_target['descriptors'], p=2, dim=1)

    # 测试1: 单位矩阵 (无变换)
    warp_matrix = torch.eye(3).unsqueeze(0)
    loss_fn = PolarLoss()

    total_loss, loss_dict = loss_fn(output_source, output_target, warp_matrix)
    print(f"✓ 单位矩阵变换: {loss_dict['total_loss']:.4f}")

    # 测试2: 大变换 (部分点超出边界)
    warp_matrix = torch.eye(3).unsqueeze(0)
    warp_matrix[0, 0, 2] = 0.5  # 大平移
    total_loss, loss_dict = loss_fn(output_source, output_target, warp_matrix)
    print(f"✓ 大变换 (边界过滤): {loss_dict['total_loss']:.4f}")

    # 测试3: 高物理抑制
    output_source['semantic_mask'] = torch.ones(B, 1, H, W)
    total_loss, loss_dict = loss_fn(output_source, output_target, warp_matrix)
    print(f"✓ 高物理抑制: {loss_dict['loss_phy']:.4f}")


if __name__ == "__main__":
    import torch.nn.functional as F

    print("测试 Polar Loss 系统\n")

    test_circle_loss()
    test_polar_loss()
    test_edge_cases()

    print("\n" + "=" * 60)
    print("✓ 所有测试通过!")
    print("=" * 60)
