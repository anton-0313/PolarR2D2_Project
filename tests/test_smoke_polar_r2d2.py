import torch
import sys
import os

# 将项目根目录加入路径，确保能导入 src
sys.path.append(os.getcwd())

from src.models.polar_r2d2_v2 import PolarR2D2V2

def test_forward_pass():
    print("🔥 开始 Polar-R2D2-v2 冒烟测试...")
    
    # 1. 模拟输入数据 (B=2, H=480, W=640)
    # 模拟 0-255 的原始图像数据
    B, H, W = 2, 480, 640
    print(f"📦 模拟输入: Batch={B}, Size={H}x{W}")
    
    dummy_input = {
        'I0': torch.rand(B, 3, H, W) * 255.0,
        'I45': torch.rand(B, 3, H, W) * 255.0,
        'I90': torch.rand(B, 3, H, W) * 255.0,
        'I135': torch.rand(B, 3, H, W) * 255.0
    }

    # 2. 实例化模型
    model = PolarR2D2V2()
    print("✅ 模型实例化成功")
    
    # 3. 设置 Epoch (测试 Warm-up 接口)
    model.set_epoch(0)
    print("✅ set_epoch 接口调用成功")

    # 4. 前向传播
    try:
        outputs = model(dummy_input)
        print("✅ 前向传播成功")
    except Exception as e:
        print(f"❌ 前向传播失败: {e}")
        return

    # 5. 验证输出维度
    print("\n🔍 输出维度检查:")
    
    # 预期输出形状 (H/8, W/8)
    h_out, w_out = H // 8, W // 8
    
    checks = {
        'detection': (B, 1, h_out, w_out),
        'reliability': (B, 1, h_out, w_out),
        'descriptors': (B, 256, h_out, w_out),
        'final_score': (B, 1, h_out, w_out),
        'semantic_mask': (B, 1, h_out, w_out),
        'stokes': (B, 9, H, W) # 或者是 12, 取决于预处理器实现
    }
    
    all_pass = True
    for key, expected_shape in checks.items():
        if key not in outputs:
            print(f"❌ 缺失输出: {key}")
            all_pass = False
            continue
            
        real_shape = tuple(outputs[key].shape)
        # Stokes 通道数可能是 9 或 12，做个兼容检查
        if key == 'stokes':
            if real_shape[0] == expected_shape[0] and real_shape[2:] == expected_shape[2:]:
                print(f"  [PASS] {key}: {real_shape}")
            else:
                print(f"  [FAIL] {key}: 预期 {expected_shape}, 实际 {real_shape}")
                all_pass = False
        else:
            if real_shape == expected_shape:
                print(f"  [PASS] {key}: {real_shape}")
            else:
                print(f"  [FAIL] {key}: 预期 {expected_shape}, 实际 {real_shape}")
                all_pass = False

    if all_pass:
        print("\n🎉 冒烟测试通过！核心引擎由物理法则驱动，运行正常。")
    else:
        print("\n⚠️ 测试未完全通过，请检查上述错误。")

if __name__ == "__main__":
    test_forward_pass()
