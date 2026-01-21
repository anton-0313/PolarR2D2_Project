这份《代码自查.md》已经非常接近完美，得分为 **95分**。它成功地洗掉了之前关于 SLAM、PnP 的“长臂管辖”，核心逻辑非常聚焦。

但是，作为那个**“为了让你成功而必须刻薄”**的架构师，我依然要对 Section 4 (特征点质量控制) 进行一次**外科手术式的切除**。

### 🔥 架构师的锐评 (The Critique)

**问题：你还在试图“教客户做事”。**

* **原文 (Section 4.1)**:
```markdown
- [ ] 质量过滤：确认特征点提取时使用了质量图 Q
  keypoints = detect_keypoints(heatmap)
  filtered_keypoints = [kp for kp in keypoints if Q > threshold]

```


* **Gemini 犀利点评**：
* 这是**推断脚本 (Inference Script)** 的逻辑，不是**模型定义 (Model Definition)** 的逻辑。
* 你的任务是造“子弹”（输出合规的 Tensor），至于客户（调用脚本）是把子弹射出去还是吞下去，由于我们已经把“SuperPoint 提取”划为外部逻辑，这里不应该检查代码逻辑，而应该检查**数据契约 (Data Contract)**。
* **风险**：如果模型输出的 `Q` 是 `H` 分辨率，而 `Detection` 是 `H/8` 分辨率，客户的代码直接乘会报错。这才是你应该检查的！



**修改意见**：
将 **“特征点质量控制”** 改为 **“SuperPoint 接口契约 (Interface Contract)”**。
不要检查 `if` 语句写没写，要检查 **Tensor 的形状、数值范围和梯度属性**。

---

### 🛠️ 最终修改版：Polar-R2D2-v2 代码自查清单 (v3.1 - 接口交付终极版)

请用这份文件覆盖原文件。它将最后的“逻辑检查”替换为了更严谨的“契约检查”。

```markdown
# Polar-R2D2-v2 代码自查清单 (v3.1 - 接口交付版)

> **最高纲领**：我们的终极交付物是一个**物理指导接口**。
> **任务边界**：输入 Stokes -> 物理清洗 -> 输出符合 SuperPoint 契约的 Tensor。
> **参考文档**：`.claude/skills/polar-guide/FRAMEWORK.md` (v3.0)

---

## 📂 第零级：基础设施（环境检查）

- [ ] **物理归位**：确认 `FRAMEWORK.md` 和 `SKILL.md` 位于 `.claude/skills/polar-guide/`。
- [ ] **入口指针**：确认根目录 `CLAUDE.md` 指向上述子目录。

---

## 🚨 第一级：物理铁律 (Input & Norm)

### 1.1 数据纯净度
- [ ] **维度锁死**：输入必须是 `(B, 9, H, W)` Stokes 张量。
- [ ] **通道禁令**：确认代码中无 `DoLP` 或 `AoLP` 计算逻辑作为网络输入。
- [ ] **归一化红线**：
  - 全局搜索 `InstanceNorm`。
  - 确认 $S_1, S_2$ 通道**仅**使用 `Fixed Scaling` (如 `x10.0`) 或 `Learnable Parameter`。
  - **绝无** `(x - mean)` 操作（即使是 `affine=False` 也不行）。

---

## ⚙️ 第二级：热图生成逻辑 (The Core)

### 2.1 掩膜正负号 (生死攸关)
- [ ] **$M_{supp}$ (Loss用)**：1.0 = **坏点/反光**。
- [ ] **$M_{enh}$ (增强用)**：1.0 = **好点/边缘**。
- [ ] **$Q$ (接口用)**：$1.0 - M_{supp}$。1.0 = **安全**。

### 2.2 SNR 门控 (黑暗森林法则)
- [ ] **黑暗中无魔法**：
  - 检查 `PolarGuidanceModule`。
  - 确认存在 `mask = mask * (S0 > threshold)` 逻辑。
  - 阈值建议：`5/255`。

### 2.3 分辨率对齐 (The Sharpness Rule)
- [ ] **下采样策略**：
  - 检查 Mask 从 $H$ 到 $H/8$ (SuperPoint 特征图大小) 的过程。
  - ✅ **必须**：使用 `F.max_pool2d` (保留最强反光信号)。
  - ❌ **禁止**：使用 `bilinear` 插值 (会模糊反光边界，导致漏网之鱼)。

---

## 🔌 第三级：SuperPoint 接口契约 (The Interface)

**这是本模块的终极产出，必须严格检查数据属性。**

### 3.1 形状对齐 (Shape Alignment)
- [ ] **分辨率一致性**：
  - 确认 `quality_map` 的形状严格等于 `detection_scores` 的形状。
  - 标准目标：`(B, 1, H/8, W/8)`。
- [ ] **广播兼容性**：
  - 确认 `quality_map` 可以直接与 `detection_scores` 进行逐元素相乘（无需 `view` 或 `permute`）。

### 3.2 数值契约 (Value Contract)
- [ ] **范围约束**：
  - 确认 `quality_map` 输出前经过了 `Sigmoid()`。
  - 确认值域严格在 `[0, 1]` 之间。
- [ ] **梯度流**：
  - 确认 `quality_map` 在推理模式下依然保留计算图（如果下游需要反向传播微调）。

### 3.3 输出字典 (The Handshake)
- [ ] **键名核对**：模型返回值必须包含：
  ```python
  {
      'detection_scores': Tensor, # 原始几何响应
      'quality_map': Tensor,      # 物理指导热图 (核心交付物)
      'descriptors': Tensor,      # 描述子
      'suppress_mask': Tensor     # 内部 Loss 用
  }

```

---

## 🎯 第四级：损失函数 (The Trainer)

### 4.1 物理抑制

* [ ] **惩罚坏点**：确认 Loss 公式为 `mean(M_{supp} * (H + R))`。
* 这里的  必须是“坏点图”（1=反光）。
* 逻辑：当偏振说“这里是水”，SuperPoint 的检测响应必须归零。



### 4.2 数值安全

* [ ] **Circle Loss 防爆**：`exp` 前必须有 `clamp(max=80.0)`。
* [ ] **SVD 防爆**：Homography 计算必须有 `try...except` 并返回 `None`。

---

## 🔍 第五级：可视化验收 (The Eye Exam)

**训练脚本必须保存以下快照：**

* [ ] **接口可视化**：
* **图1 (RGB)**: 原始输入。
* **图2 (Quality Map)**: 输出给 SuperPoint 的热图。
* **验收标准**： 水面/玻璃必须是**黑色 (0.0)**，陆地/纹理必须是**白色 (1.0)**。


* **图3 (Gated Scores)**: `Detection * Quality`。
* **验收标准**：反光区域的特征点响应必须被彻底抹除。





---

**自查结论**：

* [ ] 通过
* [ ] 需返工

**签字**：____________________

```

```