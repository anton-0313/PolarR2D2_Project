"""
接口契约单元测试 - "律师"
用途：防御性编程，确保接口不被未来的修改破坏
"""
import torch
import pytest
from typing import Dict

from src.models.polar_r2d2_v2 import PolarR2D2V2
from src.models.polar_r2d2_v2_direct import PolarR2D2V2Direct
from src.models.fusion import TripleHeadDecoder


class TestInterfaceContract:
    """
    接口契约测试套件

    根据 GEMINI_REPLY.md 的要求：
    - 检查形状对齐
    - 检查数值契约
    - 检查输出字典
    """

    @pytest.fixture
    def dummy_stokes(self):
        """创建虚拟 Stokes 输入"""
        return torch.randn(2, 9, 480, 640)  # (B, 9, H, W)

    @pytest.fixture
    def model_v2(self):
        """创建 PolarR2D2V2 模型"""
        model = PolarR2D2V2(
            output_stride=8,
            descriptor_dim=256,
            polar_scale=1.0
        )
        model.eval()
        return model

    @pytest.fixture
    def model_direct(self):
        """创建 PolarR2D2V2Direct 模型"""
        model = PolarR2D2V2Direct(
            output_stride=8,
            descriptor_dim=256,
            polar_scale=1.0
        )
        model.eval()
        return model

    def test_output_keys(self, model_v2, dummy_stokes):
        """
        测试1: 输出字典必须包含所有必需的键

        根据 GEMINI_REPLY.md:
        必须包含: detection_scores, quality_map, descriptors, suppress_mask
        """
        with torch.no_grad():
            outputs = model_v2({'stokes': dummy_stokes})

        required_keys = ['detection_scores', 'quality_map', 'descriptors', 'suppress_mask']

        for key in required_keys:
            assert key in outputs, f"❌ 缺少必需的键: {key}"

        print("✅ 测试1通过: 输出字典包含所有必需的键")

    def test_shape_alignment(self, model_v2, dummy_stokes):
        """
        测试2: 形状对齐

        根据 GEMINI_REPLY.md:
        - quality_map 和 detection_scores 形状必须严格相等
        - 标准目标: (B, 1, H/8, W/8)
        """
        B, _, H, W = dummy_stokes.shape

        with torch.no_grad():
            outputs = model_v2({'stokes': dummy_stokes})

        detection_scores = outputs['detection_scores']
        quality_map = outputs['quality_map']

        # 检查形状相等
        assert detection_scores.shape == quality_map.shape, \
            f"❌ 形状不匹配: detection_scores {detection_scores.shape} vs quality_map {quality_map.shape}"

        # 检查标准目标形状
        expected_shape = (B, 1, H // 8, W // 8)
        assert detection_scores.shape == expected_shape, \
            f"❌ 形状不符合标准: {detection_scores.shape} vs {expected_shape}"

        print(f"✅ 测试2通过: 形状对齐 {detection_scores.shape}")

    def test_broadcast_compatibility(self, model_v2, dummy_stokes):
        """
        测试3: 广播兼容性

        根据 GEMINI_REPLY.md:
        - quality_map 可以直接与 detection_scores 进行逐元素相乘
        - 无需用户手动 view 或 permute
        """
        with torch.no_grad():
            outputs = model_v2({'stokes': dummy_stokes})

        detection_scores = outputs['detection_scores']
        quality_map = outputs['quality_map']

        # 尝试逐元素相乘（不应该报错）
        try:
            result = detection_scores * quality_map
            assert result.shape == detection_scores.shape, \
                f"❌ 相乘后形状改变: {result.shape} vs {detection_scores.shape}"
        except RuntimeError as e:
            pytest.fail(f"❌ 广播兼容性失败: {e}")

        print("✅ 测试3通过: 广播兼容性正常")

    def test_value_range(self, model_v2, dummy_stokes):
        """
        测试4: 数值契约

        根据 GEMINI_REPLY.md:
        - quality_map 值域必须严格在 [0, 1] 之间
        - 必须经过 Sigmoid()
        """
        with torch.no_grad():
            outputs = model_v2({'stokes': dummy_stokes})

        quality_map = outputs['quality_map']

        # 检查值域
        min_val = quality_map.min().item()
        max_val = quality_map.max().item()

        assert min_val >= 0.0, f"❌ quality_map 最小值 {min_val} < 0"
        assert max_val <= 1.0, f"❌ quality_map 最大值 {max_val} > 1"

        print(f"✅ 测试4通过: 值域 [{min_val:.4f}, {max_val:.4f}] ∈ [0, 1]")

    def test_gradient_flow(self, model_v2, dummy_stokes):
        """
        测试5: 梯度流

        根据 GEMINI_REPLY.md:
        - quality_map 在推理模式下依然保留计算图（如果下游需要反向传播微调）
        """
        # 注意：在 eval() 模式下，某些层（如 Dropout）会关闭，但计算图仍然保留
        model_v2.train()  # 切换到训练模式以测试梯度

        outputs = model_v2({'stokes': dummy_stokes})
        quality_map = outputs['quality_map']

        # 检查是否需要梯度
        assert quality_map.requires_grad, "❌ quality_map 不需要梯度"

        # 尝试反向传播
        loss = quality_map.sum()
        loss.backward()

        print("✅ 测试5通过: 梯度流正常")

    def test_suppress_mask_complement(self, model_v2, dummy_stokes):
        """
        测试6: 抑制掩膜与质量图的互补关系

        根据 FRAMEWORK.md:
        - Q = 1.0 - M_supp
        """
        with torch.no_grad():
            outputs = model_v2({'stokes': dummy_stokes})

        quality_map = outputs['quality_map']
        suppress_mask = outputs['suppress_mask']

        # 检查互补关系
        reconstructed_quality = 1.0 - suppress_mask
        diff = torch.abs(quality_map - reconstructed_quality).max().item()

        assert diff < 1e-5, f"❌ Q ≠ 1 - M_supp, 最大差异: {diff}"

        print(f"✅ 测试6通过: Q = 1 - M_supp (最大差异: {diff:.2e})")

    def test_descriptor_normalization(self, model_v2, dummy_stokes):
        """
        测试7: 描述子 L2 归一化

        描述子必须是 L2 归一化的（单位向量）
        """
        with torch.no_grad():
            outputs = model_v2({'stokes': dummy_stokes})

        descriptors = outputs['descriptors']  # (B, D, H/8, W/8)

        # 计算 L2 范数
        norms = torch.norm(descriptors, p=2, dim=1)  # (B, H/8, W/8)

        # 检查是否接近 1.0
        mean_norm = norms.mean().item()
        max_deviation = torch.abs(norms - 1.0).max().item()

        assert max_deviation < 0.01, f"❌ 描述子未正确归一化, 最大偏差: {max_deviation}"

        print(f"✅ 测试7通过: 描述子 L2 归一化 (平均范数: {mean_norm:.4f})")

    def test_batch_consistency(self, model_v2):
        """
        测试8: 批次一致性

        不同批次大小应该产生一致的结果
        """
        # 创建相同的输入
        single_input = torch.randn(1, 9, 480, 640)
        batch_input = single_input.repeat(4, 1, 1, 1)

        with torch.no_grad():
            single_output = model_v2({'stokes': single_input})
            batch_output = model_v2({'stokes': batch_input})

        # 检查第一个样本是否一致
        for key in ['detection_scores', 'quality_map']:
            single_val = single_output[key][0]
            batch_val = batch_output[key][0]

            diff = torch.abs(single_val - batch_val).max().item()
            assert diff < 1e-5, f"❌ 批次不一致 ({key}): {diff}"

        print("✅ 测试8通过: 批次一致性正常")

    def test_direct_model_compatibility(self, model_direct, dummy_stokes):
        """
        测试9: Direct 模型兼容性

        PolarR2D2V2Direct 应该产生相同的接口
        """
        with torch.no_grad():
            outputs = model_direct(dummy_stokes)

        required_keys = ['detection_scores', 'quality_map', 'descriptors', 'suppress_mask']

        for key in required_keys:
            assert key in outputs, f"❌ Direct 模型缺少键: {key}"

        print("✅ 测试9通过: Direct 模型接口兼容")


def run_all_tests():
    """运行所有测试"""
    print("="*60)
    print("Polar-R2D2-v2 接口契约测试")
    print("="*60)

    # 创建测试实例
    test = TestInterfaceContract()

    # 创建 fixtures
    dummy_stokes = torch.randn(2, 9, 480, 640)
    model_v2 = PolarR2D2V2(output_stride=8, descriptor_dim=256, polar_scale=1.0)
    model_v2.eval()
    model_direct = PolarR2D2V2Direct(output_stride=8, descriptor_dim=256, polar_scale=1.0)
    model_direct.eval()

    # 运行测试
    tests = [
        ("输出字典键名", lambda: test.test_output_keys(model_v2, dummy_stokes)),
        ("形状对齐", lambda: test.test_shape_alignment(model_v2, dummy_stokes)),
        ("广播兼容性", lambda: test.test_broadcast_compatibility(model_v2, dummy_stokes)),
        ("数值契约", lambda: test.test_value_range(model_v2, dummy_stokes)),
        ("梯度流", lambda: test.test_gradient_flow(model_v2, dummy_stokes)),
        ("抑制掩膜互补", lambda: test.test_suppress_mask_complement(model_v2, dummy_stokes)),
        ("描述子归一化", lambda: test.test_descriptor_normalization(model_v2, dummy_stokes)),
        ("批次一致性", lambda: test.test_batch_consistency(model_v2)),
        ("Direct 模型兼容", lambda: test.test_direct_model_compatibility(model_direct, dummy_stokes)),
    ]

    passed = 0
    failed = 0

    for name, test_func in tests:
        try:
            test_func()
            passed += 1
        except AssertionError as e:
            print(f"❌ {name} 失败: {e}")
            failed += 1
        except Exception as e:
            print(f"❌ {name} 错误: {e}")
            failed += 1

    print("\n" + "="*60)
    print(f"测试结果: {passed} 通过, {failed} 失败")
    print("="*60)

    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    exit(0 if success else 1)
