# 05 · GRPO（DeepSeek-R1 的强化学习）

> GRPO = Group Relative Policy Optimization。
> DeepSeek-R1 靠它把「会推理」变成「真的会推理」。本篇讲清数学和实现。

---

## 1. 它替代了什么

传统 RLHF 要同时维护**四个模型**：

| 模型 | 作用 |
|---|---|
| Policy（当前策略） | 生成回答 |
| Reference（参考策略） | 算 KL，防止跑偏 |
| Critic（价值网络） | 估计每一步的基线 |
| Reward model | 打分 |

GRPO 的关键改动：**把 Critic 扔了**。

---

## 2. 流程

```
1. 对同一个 prompt 采样 G 个回答（G=64）
        │
2. 每个回答算 reward（可以是规则验证器，也可以是奖励模型）
        │
3. 组内归一化 → advantage
        │
4. 用 PPO clipped surrogate + KL 算损失
```

「组内归一化」就是 GRPO 的灵魂：不用 Critic 估计基线，
而是**用同一个 prompt 下其他回答的平均 reward 当基线**。

---

## 3. 优势归一化

```
A_i = (r_i − mean(r)) / std(r)
```

代码：

```java
public float[] advantages(float[] rewards) {
    // 组内归一化：减均值、除标准差
    // ...
}
```

**为什么这一步是关键？**

- 如果所有回答的 reward 都一样（比如全是 1 分），`std = 0`，
  优势全为 0 → **没有梯度信号**，模型学不到任何东西
- 如果不做归一化，advantage 的绝对尺度会随任务剧烈波动，学习率很难调

代码里对 std = 0 做了保护（返回全 0），测试里有对应断言：

```java
@Test
void grpoAdvantagesAreZeroWhenRewardsEqual() {
    GRPO g = GRPO.tiny();
    float[] adv = g.advantages(new float[]{0.5f, 0.5f, 0.5f, 0.5f});
    for (float a : adv) {
        assertEquals(0f, a, 1e-6f, "奖励全相同时不应产生梯度信号");
    }
}
```

---

## 4. 损失函数

```
L = -mean[ min( r_t · A, clip(r_t, 1-ε, 1+ε) · A ) ] + β · KL
```

其中 `r_t = π_θ(y|x) / π_old(y|x)`。

- `ε = 0.2`（clip 范围）
- `β = 0.04`（KL 系数）
- `G = 64`（组大小）

### KL 用 k3 估计量

```
KL ≈ r_t − 1 − log(r_t)
```

这个估计器**无偏**，且在 r_t 接近 1 时方差小。

代码：

```java
// KL(k3 估计量)：ratio − 1 − log(ratio)
if (refLogProbs != null && klCoefficient > 0f) {
    float kl = ratio - 1f - logRatio;
    klSum += kl;
}
```

---

## 5. 关键超参

```java
/** DeepSeek-R1 风格默认：G=64, β=0.04, ε=0.2。 */
public static GRPO deepseekR1() {
    return new GRPO(64, 0.04f, 0.2f);
}
```

---

## 6. 工具方法

```java
/** 序列 log 概率：{@code Σ_t log π(y_t | y_{<t}, x)}。 */
public static float sequenceLogProb(Tensor logits, int[] tokens) { ... }

public static Tensor logSoftmax(Tensor logits) { ... }
public static Tensor probs(Tensor logits) { ... }
```

`sequenceLogProb` 把一整条序列的 log 概率算出来——GRPO 里每个回答对应一个标量，
用它和 reward 配对。

---

## 7. 关键验证

| 断言 | 说明 |
|---|---|
| 优势零均值 | 归一化后组内均值 ≈ 0（float 舍入残差 ~1e-8） |
| 优势单位方差 | 归一化后组内方差 ≈ 1 |
| 奖励全同时无梯度 | 优势全为 0 |
| 优势保序 | reward 高的优势一定高 |
| 长度校验 | 数组长度不等于 groupSize → 抛异常 |
| clipFraction 正确 | 被裁剪的比例计算正确 |
| KL 是组内平均 | 不是求和 |
| ratio=1 且 A>0 时损失为负 | 鼓励加大好回答的概率 |

---

## 8. 相关文件

- `modules/deepseek-train/src/main/java/.../GRPO.java`
- `modules/deepseek-train/src/main/java/.../AdamW.java`
- `modules/deepseek-train/src/main/java/.../Schedule.java`
- 测试：`modules/deepseek-train/src/test/java/.../TrainTest.java`（27 个）
- 例子：`examples/Example06Training.java`
- 详见 [phase5-train](phase5-train.md) 第 4 节
