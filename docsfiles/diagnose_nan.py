"""
诊断NaN损失的根本原因
检查模型输出和损失计算的数值稳定性
"""
import torch
import torch.nn.functional as F

from src.models.polar_r2d2_v2 import PolarR2D2V2
from src.losses.polar_losses import PolarLoss, CircleLoss


def check_model_outputs():
    """检查模型输出的数值范围"""
    print("=" * 60)
    print("检查模型输出")
    print("=" * 60)

    B, C, H, W = 2, 9, 64, 64
    model = PolarR2D2V2(output_stride=8, descriptor_dim=256, use_instance_norm=True)
    model.eval()

    # 创建输入
    stokes = torch.randn(B, C, H, W)

    with torch.no_grad():
        outputs = model({'stokes': stokes})

    # 检查每个输出
    for key, value in outputs.items():
        if isinstance(value, torch.Tensor):
            print(f"\n{key}:")
            print(f"  形状: {value.shape}")
            print(f"  范围: [{value.min():.6f}, {value.max():.6f}]")
            print(f"  均值: {value.mean():.6f}")
            print(f"  标准差: {value.std():.6f}")
            print(f"  是否有NaN: {torch.isnan(value).any()}")
            print(f"  是否有Inf: {torch.isinf(value).any()}")

            # 特别检查描述符归一化
            if key == 'descriptors':
                norms = torch.norm(value, p=2, dim=1)
                print(f"  L2范数: [{norms.min():.6f}, {norms.max():.6f}]")
                print(f"  L2范数均值: {norms.mean():.6f}")
                if not torch.allclose(norms, torch.ones_like(norms), atol=1e-5):
                    print(f"  ⚠️ 警告: 描述符未正确归一化!")


def check_circle_loss():
    """检查Circle Loss的数值稳定性"""
    print("\n" + "=" * 60)
    print("检查Circle Loss")
    print("=" * 60)

    loss_fn = CircleLoss(m=0.25, gamma=256.0)

    # 测试1: 正常范围 [-1, 1]
    print("\n测试1: 归一化相似度 [-1, 1]")
    sp = torch.tensor([0.9, 0.85, 0.95])
    sn = torch.tensor([[0.1, 0.2], [0.05, 0.15], [0.2, 0.1]])

    loss = loss_fn(sp, sn)
    print(f"  损失: {loss.item():.6f}")
    print(f"  是否有NaN: {torch.isnan(loss)}")

    # 测试2: 未归一化 (大数值)
    print("\n测试2: 未归一化相似度 (大数值)")
    sp_large = torch.tensor([10.0, 8.5, 9.5])
    sn_large = torch.tensor([[1.0, 2.0], [0.5, 1.5], [2.0, 1.0]])

    try:
        loss_large = loss_fn(sp_large, sn_large)
        print(f"  损失: {loss_large.item():.6f}")
        print(f"  是否有NaN: {torch.isnan(loss_large)}")
        print(f"  是否有Inf: {torch.isinf(loss_large)}")
    except Exception as e:
        print(f"  ❌ 错误: {e}")

    # 测试3: 极端情况
    print("\n测试3: 极端相似度")
    sp_extreme = torch.tensor([1.0, 1.0, 1.0])
    sn_extreme = torch.tensor([[-1.0, -1.0], [-1.0, -1.0], [-1.0, -1.0]])

    loss_extreme = loss_fn(sp_extreme, sn_extreme)
    print(f"  损失: {loss_extreme.item():.6f}")
    print(f"  是否有NaN: {torch.isnan(loss_extreme)}")


def check_loss_computation():
    """检查完整损失计算"""
    print("\n" + "=" * 60)
    print("检查完整损失计算")
    print("=" * 60)

    B, C, H, W = 2, 9, 64, 64
    model = PolarR2D2V2(output_stride=8, descriptor_dim=256, use_instance_norm=True)
    model.eval()

    # 创建输入
    stokes1 = torch.randn(B, C, H, W)
    stokes2 = torch.randn(B, C, H, W)

    # 单应性矩阵
    H_norm = torch.eye(3).unsqueeze(0).repeat(B, 1, 1)
    H_norm[:, 0, 2] = 0.1

    with torch.no_grad():
        out1 = model({'stokes': stokes1})
        out2 = model({'stokes': stokes2})

    # 检查描述符归一化
    print("\n描述符检查:")
    D1 = out1['descriptors']
    D2 = out2['descriptors']
    norms1 = torch.norm(D1, p=2, dim=1)
    norms2 = torch.norm(D2, p=2, dim=1)
    print(f"  D1 L2范数: [{norms1.min():.6f}, {norms1.max():.6f}]")
    print(f"  D2 L2范数: [{norms2.min():.6f}, {norms2.max():.6f}]")

    # 计算相似度
    D1_flat = D1.reshape(B, 256, -1).transpose(1, 2)  # (B, N, C)
    D2_flat = D2.reshape(B, 256, -1).transpose(1, 2)
    sim = torch.bmm(D1_flat, D2_flat.transpose(1, 2))  # (B, N, N)

    print(f"\n相似度矩阵:")
    print(f"  范围: [{sim.min():.6f}, {sim.max():.6f}]")
    print(f"  均值: {sim.mean():.6f}")
    print(f"  是否有NaN: {torch.isnan(sim).any()}")

    # 计算损失
    criterion = PolarLoss(lambda_det=1.0, lambda_phy=0.5)

    try:
        loss, loss_dict = criterion(out1, out2, H_norm)
        print(f"\n损失计算:")
        print(f"  Total: {loss_dict['total_loss']:.6f}")
        print(f"  Descriptor: {loss_dict['loss_desc']:.6f}")
        print(f"  Detection: {loss_dict['loss_det']:.6f}")
        print(f"  Physics: {loss_dict['loss_phy']:.6f}")
        print(f"  是否有NaN: {torch.isnan(loss)}")
    except Exception as e:
        print(f"  ❌ 损失计算失败: {e}")
        import traceback
        traceback.print_exc()


def check_gradient_flow():
    """检查梯度流"""
    print("\n" + "=" * 60)
    print("检查梯度流")
    print("=" * 60)

    B, C, H, W = 2, 9, 64, 64
    model = PolarR2D2V2(output_stride=8, descriptor_dim=256, use_instance_norm=True)
    model.train()

    stokes1 = torch.randn(B, C, H, W)
    stokes2 = torch.randn(B, C, H, W)
    H_norm = torch.eye(3).unsqueeze(0).repeat(B, 1, 1)

    criterion = PolarLoss(lambda_det=1.0, lambda_phy=0.5)

    out1 = model({'stokes': stokes1})
    out2 = model({'stokes': stokes2})
    loss, _ = criterion(out1, out2, H_norm)

    print(f"损失值: {loss.item():.6f}")

    loss.backward()

    # 检查梯度
    has_nan_grad = False
    for name, param in model.named_parameters():
        if param.grad is not None:
            if torch.isnan(param.grad).any():
                print(f"  ⚠️ {name}: 梯度包含NaN")
                has_nan_grad = True
            elif torch.isinf(param.grad).any():
                print(f"  ⚠️ {name}: 梯度包含Inf")
                has_nan_grad = True

    if not has_nan_grad:
        print("  ✓ 所有梯度正常")


if __name__ == "__main__":
    print("NaN损失诊断工具\n")

    check_model_outputs()
    check_circle_loss()
    check_loss_computation()
    check_gradient_flow()

    print("\n" + "=" * 60)
    print("诊断完成")
    print("=" * 60)
