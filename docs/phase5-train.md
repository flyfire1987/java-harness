# Phase 5 · 训练脚手架（AdamW / LR 调度 / GRPO / SFT）

> 对应模块：`modules/deepseek-train`
> 核心类：`AdamW` `Schedule` `GRPO` `SFTData` `AuxLossFreeBalancer`
> 测试：27 个，全绿

---

## 1. 一句话概括

这个模块**不训练 671B 的模型**（那是集群的活），
它只做一件事：把「训练时真正需要算对的那几个公式」用纯 Java 写清楚、写对、写成可测的代码。

DeepSeek-V3 的训练配方有四块：

| 配方 | 对应类 | 为什么重要 |
|---|---|---|
| AdamW 优化器 | `AdamW` | 解耦权重衰减，衰减力度与梯度大小无关 |
| warmup + cosine LR | `Schedule` | 前几千步不把模型带偏 |
| 无辅助损失均衡 | `AuxLossFreeBalancer` | MoE 专家不塌缩，且不污染主梯度 |
| GRPO 强化学习 | `GRPO` | DeepSeek-R1 的推理能力是怎么来的 |

---

## 2. AdamW：为什么必须「解耦」

### 2.1 两种写法

**耦合 L2（Adam + L2 penalty）**：

```text
g ← g + λ·p          ← L2 项塞进梯度
m ← β₁m + (1-β₁)g
v ← β₂v + (1-β₂)g²
p ← p - lr·(m̂/(√v̂+ε))
```

**解耦（AdamW）**：

```text
g = ∇L               ← 只有主损失
m ← β₁m + (1-β₁)g
v ← β₂v + (1-β₂)g²
p ← p - lr·(m̂/(√v̂+ε) + λ·p)     ← λ·p 直接乘在参数上
```

### 2.2 差在哪

耦合写法里，L2 项混在 `g` 里，于是整个梯度（含 L2）一起被 `1/√v̂` 缩放：

- 训练早期梯度大 → `√v̂` 大 → **L2 被稀释**，正则几乎不起作用
- 训练后期梯度小 → `√v̂` 小 → **L2 被放大**，参数被猛地往 0 拉

也就是说「正则力度随训练阶段漂移」，不可预测。

解耦后：`p ← p·(1 − lr·λ)`，**每一��都收缩固定比例**，与梯度大小无关。

### 2.3 Java 侧的实现要点

```java
m[i] = beta1 * m[i] + (1 - beta1) * g;
v[i] = beta2 * v[i] + (1 - beta2) * g * g;
float mHat = m[i] / (1 - beta1^t);     // 偏差修正
float vHat = v[i] / (1 - beta2^t);
float denom = sqrt(vHat) + eps;
params[i] -= lr * (mHat / denom + weightDecay * params[i]);   // ← 衰减不进 denom
```

- **偏差修正**：`t=1` 时 `m̂ = g`、`v̂ = g²`，于是第一步更新量 ≈ `lr·sign(g)`，
  正好走满一步（测试 `adamwBiasCorrectionHandlesFirstStep` 验证了这点）。
- **状态按参数隔离**：每个参数张量一份 `(m, v, t)`，
  和 PyTorch 的 `optimizer.state[p]` 一致。
  只要每个 step 都更新全部参数，各参数的 `t` 就都等于全局步数。

---

## 3. Schedule：warmup + cosine

```text
step ≤ warmup:   lr = lr_max · step / warmup       （线性升温）
step >  warmup:   lr = lr_min + (lr_max-lr_min) · 0.5·(1+cos(π·p))
                   p = (step - warmup) / (total - warmup) ∈ [0,1]
```

**为什么要 warmup**：训练最初几步的梯度极不稳定（MoE + 大 batch 尤其明显），
直接用满学习率容易把模型带偏。warmup 让 Adam 的一阶/二阶矩先积累起来。

**为什么用 cosine 而不是线性**：cosine 中段衰减慢、末段衰减快，
末段的「慢速收敛」有利于模型稳定在极小值附近。

DeepSeek-V3 官方训练用的是 **2000 步 warmup + cosine**。

> **与 HuggingFace 的一个细节差异**：HF 的 `get_cosine_schedule_with_warmup`
> 生成的曲线覆盖 `step = 0..num_training_steps-1`，**精确的 `lr_min` 在
> `step == num_training_steps` 处才取到**。Java 侧 `Schedule` 与之对齐。

---

## 4. GRPO：DeepSeek-R1 的强化学习

### 4.1 它替代了什么

PPO 要额外训练一个**价值网络（value network）**来估计每个状态的期望回报。
这东西难训、吃显存、还容易不稳定。

GRPO 的做法：**同一个问题采样一组（G 个）回答，用组内回答的相对好坏当优势**，
完全不需要价值网络。

### 4.2 流程

```text
1. 对每条 prompt 采样 G 个回答（temperature > 0）
2. 用 reward model / 规则打分 r₁..r_G
3. 组内归一化算优势：
       A_i = (r_i − mean(r)) / (std(r) + ε)
4. 用 PPO 式 clipped surrogate 更新策略（+ KL 惩罚）
```

### 4.3 损失函数

```text
ratio_i = π_θ(y_i|·) / π_old(y_i|·)          （用 log 概率差算）
L_i = −min( ratio_i·A_i , clip(ratio_i, 1−ε, 1+ε)·A_i )
L   = (1/G)·Σ L_i  +  β·KL(π_θ ‖ π_ref)
```

KL 用 **k3 估计量**：`KL ≈ ratio − 1 − log(ratio)`。
这样只需要「当前策略」和「参考策略」的 log 概率，不需要额外的 KL 网络。

### 4.4 优势归一化为什么是关键

同一个 group 里如果所有回答奖励都差不多（比如都是 0.5），
标准化后的优势全是 0，**这个 group 对梯度没有任何贡献**。

归一化把「相对好坏」放大到单位尺度：

- 奖励的**绝对值**被消掉（0.5 和 0.6 和 0.7 与 1.0 和 1.1 是同一件事）
- 只有**组内的相对差异**起作用

这正是 R1 那种「推理对了奖励高、错了奖励低」的直接偏好优化味道。

**实现细节**：标准差用**总体标准差**（除以 G 而不是 G−1），
因为整组就是一个「样本」，不是在估计某个更大总体的方差。
全部奖励相同时 `std = 0`，除以 `(std + eps)` 避免 0/0，优势全部为 0。

### 4.5 DeepSeek-R1 超参

| 参数 | 值 |
|---|---|
| G（每题采样数） | 64 |
| KL 系数 β | 0.04 |
| 裁剪范围 ε | 0.2 |

---

## 5. SFTData：监督微调的数据接口

SFT 数据的最小形态是「prompt + response」，
训练时拼成 `prompt + response` 送进模型，**只在 response 部分计算损失**。

### 为什么要屏蔽 prompt 的损失

prompt 是给定条件，不是要学的东西。
如果对 prompt 也算损失，模型会被训练去「预测用户已经说过的话」，
既浪费信号又稀释了真正要学的回复质量。

### EOS

每条样本末尾要补一个结束符，否则模型学不会停下来，生成时会一路说下去。

Java 侧的 `SFTData.Example` 支持多轮对话（`user`/`assistant`），
展平时自动生成 loss mask：**assistant 段与 EOS 掩码为 1，其余为 0**。

```java
SFTData.Example ex = SFTData.singleTurn("问题", "回答", eosId);
SFTData.Flat flat = ex.flatten(tokenizer);
// flat.tokens()   → [prompt tokens..., answer tokens..., eos]
// flat.lossMask() → [0, 0, ..., 1, 1, ..., 1]
```

---

## 6. AuxLossFreeBalancer：训练侧的均衡

Phase 3 的 `LoadBalancer` 只提供「按负载更新 bias」这一条**机制**；
**什么时候更新、用什么负载**由训练循环决定。
`AuxLossFreeBalancer` 把两件事合起来：

1. 把一个 batch 的路由选择统计成专家负载
2. 调用 `LoadBalancer.update(load)` 更新均衡偏置

### 关键纪律（Phase 3 已经踩过）

均衡偏置**只能在训练循环里更新**，推理前向必须传 `updateBias=false`。
原因很实在：前向偷偷改状态 → 模型不再是纯函数 →
贪心解码不确定、**增量解码不再等于全量解码**。

### 更新规则

```text
b_i += u · sign(mean_load − f_i)
```

负载低于平均的专家 bias 加上 u（更容易被选中），
负载高于平均的专家 bias 减去 u（更难被选中），恰好等于平均的不动。

DeepSeek-V3 官方：`n_routed_experts = 256`，`update_rate = 0.001`（论文里的 u）。

---

## 7. 与 PyTorch 的对照表

| PyTorch | Java |
|---|---|
| `torch.optim.AdamW(params, lr, betas, eps, weight_decay)` | `new AdamW(lr, β₁, β₂, eps, wd)` |
| `get_cosine_schedule_with_warmup(optimizer, num_warmup, num_training)` | `new Schedule(lrMax, warmup, total)` |
| `optimizer.state[p]`（per-param m/v/t） | `AdamW` 按参数名隔离的 `State` |
| `torch.nn.utils.clip_grad_norm_` | （本模块未实现，训练循环层的事） |
| `trl.GRPOConfig(beta, epsilon, num_generations)` | `new GRPO(G, β, ε)` |
| `sft_dataset` + `DataCollatorForCompletionOnlyLM` | `SFTData.Example.flatten()` 的 loss mask |
| DeepSeek 的 `aux_loss_free_load_balancing` | `AuxLossFreeBalancer` |

---

## 8. 本 Phase 的测试清单（27 个）

**AdamW（6）**
- 二次目标上收敛到极小点
- 第一步的偏差修正正确（更新量 ≈ lr·sign(g)）
- 解耦衰减与梯度尺度无关（零梯度下按固定比例收缩）
- 每个参数状态独立、步数独立推进
- 非法超参被拒
- Tensor 重载与数组重载结果一致

**Schedule（5）**
- warmup 线性上升，结束处正好到峰值
- warmup 之后单调不增，终点等于 lrMin
- 全程落在 [lrMin, lrMax] 区间
- 曲线长度与首尾形状（对齐 HF 的 step 语义）
- 非法参数被拒

**GRPO（8）**
- 优势零均值、单位方差
- 奖励全相同时优势全为 0（无梯度信号）
- 优势保持奖励排序
- group size 不匹配被拒
- ratio=1、优势为正时 policy loss = −1
- 大 ratio 被裁剪到 1+ε，clipFraction 正确
- KL 用 k3 估计量且是组内平均
- 序列 log 概率 = 逐位置 log prob 之和；log-softmax 概率和为 1

**SFTData（2）**
- 掩码只覆盖 assistant 段 + EOS
- 多轮对话展平正确

**AuxLossFreeBalancer（4）**
- 过载专家偏置被压低、欠载被抬高
- 多轮后负载差收敛
- token 数 / 分配次数统计正确
- 偏置只影响「选谁」不影响「权重多少」

---

## 9. 踩坑记录

- **`Tensor.of(float[], dims)` 不复制底层数组**——它只是包一层。
  写「Tensor 版与数组版结果一致」的测试时，如果两边共用同一个数组，
  第二次 `step` 改的是同一块内存，断言就失去意义了。测试里必须各给一份数组。
- **cosine 曲线的「终点」语义要对齐 HF**：HF 的曲线覆盖 `step 0..N-1`，
  精确的 `lr_min` 在 `step == N` 取到。写 `assertEquals(lrMin, curve[N-1])` 会差一点点。
- **GRPO 的 KL 是组内平均**，不是单条值。测试里最容易写成「期望 = 单条 KL」。
- **std 用总体标准差**（除以 G 而不是 G−1）：整组是一个样本，不是更大总体的样本。
