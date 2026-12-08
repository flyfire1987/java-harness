# Phase 3 · 细粒度 MoE（DeepSeek-V3 的「稀疏专家」）

> 对应模块：`modules/deepseek-moe`
> 核心类：`MoeConfig` `SwiGLU` `Expert` `Router` `LoadBalancer` `MoE`
> 测试：24 个，全绿

---

## 1. 一句话概括

MoE 把「一个大 FFN」拆成「256 个小 FFN + 1 个共享 FFN」，
每个 token 只激活其中 9 个，于是**参数量涨到 671B，但每 token 的计算量只相当于 37B 的稠密模型**。

---

## 2. 关键超参数（DeepSeek-V3 官方 config.json）

| 参数 | 值 | 含义 |
|---|---|---|
| `hidden_size` | 7168 | 模型隐藏维度 |
| `moe_intermediate_size` | 2048 | **每个专家**的 FFN 中间维度 |
| `n_routed_experts` | 256 | 路由专家数量 |
| `n_shared_experts` | 1 | 共享专家数量 |
| `num_experts_per_tok` | 8 | 每 token 激活的路由专家数 |
| `first_k_dense_replace` | 1 | 前 1 层用稠密 FFN |

对比稠密模型：DeepSeek 的稠密 FFN 中间维度是 `7168 × 2.875 ≈ 20572`。
**专家的 2048 只有稠密版的 1/10**——这就是「细粒度」的含义：
专家多、每个小、组合空间大。

参数量（Java 侧已实现并测试）：

- 路由专家：`3 × 7168 × 2048 × 256 = 11,274,289,152`（约 112.7 亿）
- 共享专家：`3 × 7168 × 2048 = 44,040,192`
- 门控矩阵：`256 × 7168 = 1,835,008`

---

## 3. 数据流

```
输入 x  [rows, dim]
  │
  ├──→ Router.scores(x)
  │      亲和度 s_i = W_g[i] · x       （点积，无 bias）
  │      → softmax → 概率 p_i
  │
  ├──→ Router.select(p, k, bias)
  │      按 (p_i + bias_i) 排序取 top-k
  │      权重 = 原始 p_i 重新归一化
  │
  ├──→ 逐专家计算
  │      Expert_e(x) 只处理「路由到 e 的 token」
  │      out += w_e · Expert_e(x)
  │
  └──→ 共享专家
         out += SharedExpert(x)          （每个 token 都过，权重固定 1）
```

对应 PyTorch 里的 `MoEGate` + `DeepseekV2MoE`。

---

## 4. 三个容易搞错的地方

### 4.1 门控是点积，不是矩阵乘法

`W_g ∈ R^{256×7168}`，对 token 向量 x（长度 7168）算的是 **每个专家一行与 x 的点积**，
得到 256 个标量。**没有 bias，softmax 前也不加温度缩放。**

这和 GShard/Switch Transformer 不一样，那些实现常用线性层 + softmax（等价于有 bias 的点积）。

### 4.2 均衡偏置只影响「选谁」，不影响「权重多少」

这是 DeepSeek-V3 无辅助损失均衡法的关键。路由时：

```
排序比较用：  p_i + bias_i      ← bias 在这里生效
权重取值用：  p_i（原始概率）    ← bias 不参与
```

所以 bias 调整只改变「哪几个专家被选中」，不改变「模型认为每个专家有多好」。
这正是它能替代辅助损失、又不污染主任务梯度的原因。

**Java 实现位置**：`Router.select()` 里，排序用 `sd[off+a] + bias[a]`，
但权重取 `sd[off+idx[j]] / sum`，`sum` 也是原始概率之和。

### 4.3 共享专家的中间维度要乘以数量

DeepSeek-V3 的共享专家总参数量与**一个**路由专家相当，所以：

```java
sharedInterDim() = interDim * max(1, nShared)   // 2048 * 1 = 2048
```

---

## 5. 无辅助损失均衡（auxiliary-loss-free）

传统做法（GShard / Switch）在主损失上加辅助项：

```
L_aux = α · N · Σᵢ fᵢ · Pᵢ
       fᵢ = 专家 i 被路由到的 token 数
       Pᵢ = 专家 i 拿到的平均概率
```

**问题**：辅助损失的梯度会污染主任务梯度。DeepSeek 论文明确指出，
aux loss 系数设不好会让模型效果明显变差。

**DeepSeek-V3 的替代方案**：一组可动态调整的偏置向量 `b ∈ R^256`。

每次前向后：

```
统计各专家本批负载 fᵢ
理想负载 = 总 token 数 × k / 专家数
若 fᵢ > 理想 → bᵢ -= u   （降权，更难被选中）
若 fᵢ < 理想 → bᵢ += u   （升权，更容易被选中）
若恰好     → bᵢ 不动
```

其中 `u = 0.001`（论文里的 `update_rate`）。

Java 实现：`LoadBalancer.update(int[] load)`，用 `sign(mean - fᵢ)` 语义。

**为什么这个测试要小心**：如果用随机输入构造偏斜门控，
`sum(x)` 的符号会随机翻转，专家 0 的优势方向会跟着翻，
多轮负载正负相抵，看起来像「bias 不收敛」——那是**测试设计问题，不是实现问题**。
本项目用 `Tensor.ones()`（全 1 输入）保证优势方向稳定。

---

## 6. 代码结构

```
modules/deepseek-moe/
├── MoeConfig.java      只存超参数，不分配权重
├── SwiGLU.java         down(silu(gate(x)) * up(x))
├── Expert.java         单个路由专家 = 一个 SwiGLU
├── Router.java         门控打分 + softmax + top-k 选择
├── LoadBalancer.java   无辅助损失均衡（bias 动态调整）
└── MoE.java            整体前向：路由 → 专家计算 → 加权 → 共享专家
```

---

## 7. ⚠️ 一个必须记住的坑：配置和权重要分开

`MoE.deepseekV3()` 会分配 256 专家 × 3 投影 × 7168 × 2048 ≈ **45 GB**。
在普通机器上直接 OOM。

所以本项目把配置独立成 `MoeConfig`（只存超参，不 new 任何权重），
测试里要验证「V3 配置对不对」时**只碰 `MoeConfig.deepseekV3()`，绝不实例化 `MoE.deepseekV3()`**。

> 这条已经踩过一次：初版测试直接 `MoE.deepseekV3(1L)`，
> surefire 报 `Java heap space`，排查后才发现是 45 GB 权重。

Java 侧对应 `MlaConfig` 的做法——配置类永远是「零分配」的。

---

## 8. 测试覆盖（24 个）

| 分组 | 数量 | 验证内容 |
|---|---|---|
| SwiGLU | 3 | 形状保持、手算逐元素比对、维度不匹配报错 |
| 路由 | 6 | 概率归一化、选择确定性、top-k 选最高分、权重和为 1、**bias 只影响选择不影响权重**、非法 k 报错 |
| 均衡 | 4 | 过载降权、均衡不动、**多轮收敛**、spread 度量 |
| MoE 整体 | 8 | 形状保持、每 token 恰好激活 k 个、负载总数、确定性、**shared expert 恒定参与**、非法参数、输入维度校验 |
| V3 配置 | 3 | 官方超参比对、参数量校验、细粒度专家小于稠密 FFN |

---

## 9. 对照 PyTorch

| Java | PyTorch |
|---|---|
| `MoeConfig` | `config.json` 里的 moe 相关字段 |
| `Router.scores` | `MoEGate` 的 `logits = F.linear(hidden_state, self.weight)` |
| `Router.select` | `topk_idx = torch.topk(scores, k)` + `scores_norm` |
| `LoadBalancer.update` | DeepSeek 论文里的 bias 更新规则（不是标准 HF 实现） |
| `MoE.forward` | `DeepseekV2MoE.forward`（含 shared_experts） |

---

## 10. 下一步

Phase 4 把这些部件组装成完整的 DeepSeek-V3 解码器：
MLA + MoE + MTP（Multi-Token Prediction）+ 生成循环 + BPE 分词。

<!-- project: path:/root/.openclaw/workspace -->
