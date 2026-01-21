
---

### 🔥 架构师的锐评：关于《代码自查.md》

既然我们要把“只做接口，不碰逻辑”作为严肃纲领，那么 Claude 生成的这份《代码自查.md》**只有 80 分**。它在 **第四级 (Section 4)** 犯了严重的**“越界指挥”**错误。

#### 1. 越界指挥 (Strategic Overreach)

* **原文 (Section 4.1)**:
```python
keypoints = detect_keypoints(heatmap)
filtered_keypoints = [kp for kp in keypoints if Q > threshold]

```


* **Gemini 暴怒**：**这是在教 SuperPoint 做事吗？**
* 你的任务是生产“子弹”（合规的 Tensor），而不是教客户（SuperPoint 脚本）怎么“开枪”。
* 这种代码检查属于**推断脚本**的逻辑，不属于**模型定义**的自查。模型只要吐出 `quality_map` 就完成任务了。去检查 `if` 语句只会分散对模型物理核心的注意力。



#### 2. 接口契约缺失 (Contract Missing)

* **批评**：它检查了“有没有过滤”，却没检查**“能不能过滤”**。
* 如果 `quality_map` 是  分辨率，而 `detection_scores` 是  分辨率，用户拿到手一乘直接报错，这才是架构师的失职。
* **必须检查**：形状是否严格对齐？是否可以直接广播乘法？



---

### 🛠️ 修正后的代码自查清单 (v3.1 - 接口交付终极版)

我删除了所有关于“如何提取特征点”的逻辑检查，将其替换为**“数据契约检查”**。这才是作为上游供应商（前端）该干的事。

请用这份文件覆盖原文件：

```markdown
# Polar-R2D2-v2 代码自查清单 (v3.1 - 接口交付版)

> **最高纲领**：我们的终极交付物是一个**物理指导接口**。
> **任务边界**：输入 Stokes -> 物理清洗 -> 输出符合 SuperPoint 契约的 Tensor。
> **参考文档**：`.claude/skills/polar-guide/FRAMEWORK.md` (v3.0)

---

## 📂 第零级：基础设施（环境检查）

- [ ] **物理归位**：确认 `FRAMEWORK.md` 和 `SKILL.md` 位于 `.claude/skills/polar-guide/`。
- [ ] **入口指针**：确认 **项目根目录** 下存在 `CLAUDE.md`，且指向上述子目录。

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
- [ ] **$Q$ (接口用)**：$1.0 - M_{supp}$。1.0 = **安全/可用**。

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

**这是本模块的终极产出，必须严格检查数据属性，而非提取逻辑。**

### 3.1 形状对齐 (Shape Alignment)
- [ ] **分辨率一致性**：
  - 确认 `quality_map` 的形状严格等于 `detection_scores` 的形状。
  - 标准目标：`(B, 1, H/8, W/8)`。
- [ ] **广播兼容性**：
  - 确认 `quality_map` 可以直接与 `detection_scores` 进行逐元素相乘（无需用户手动 `view` 或 `permute`）。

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
* **验收标准**：水面/玻璃必须是**黑色 (0.0)**，陆地/纹理必须是**白色 (1.0)**。


* **图3 (Gated Scores)**: `Detection * Quality`。
* **验收标准**：反光区域的特征点响应必须被彻底抹除，只留下真实的物理角点。





---

**自查结论**：

* [ ] 通过
* [ ] 需返工

**签字**：____________________

```

```