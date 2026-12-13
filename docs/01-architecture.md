# 01 · 整体架构与 PyTorch 对照

> 这一篇讲**整体骨架**：数据怎么流、每一层对应 PyTorch 的哪段代码、以及
> 为什么这个仓库把模块切成了现在这六块。

---

## 1. 一句话概括

DeepSeek-V3 的解码器 = **Pre-norm Transformer 骨架** + **MLA 注意力** + **稀疏 MoE 前馈**，
外加两个可选旁路：**MTP**（多头预测）和 **GRPO**（强化学习对齐）。

```
token ids
   │
   ├─► Embedding ─────────────────────────────────┐
   │                                                │
   │   ┌──── Layer 0..N-1 ──────────────────────┐   │
   │   │  x → RMSNorm → Attention → x += h      │   │
   │   │  x → RMSNorm → FFN(MoE|SwiGLU) → x += f│   │
   │   └────────────────────────────────────────┘   │
   │                                                │
   ├─► final RMSNorm → lm_head ──► logits          │
   │                                                │
   └─► hidden_states ──► MTP head ──► logits(t+2) ─┘
```

---

## 2. 数据流（精确到张量形状）

以 DeepSeek-V3 官方超参为例（`hiddenSize=7168`、`vocabSize=129280`、`nHeads=128`）：

| 步骤 | 输入 | 输出 | 代码位置 |
|---|---|---|---|
| Embedding | `int[] (T)` | `Tensor (T, 7168)` | `Transformer.forward` → `embedding.forward` |
| 每层 pre-norm | `(T, 7168)` | `(T, 7168)` | `DecoderLayer.forward` → `inputNorm.apply` |
| Q 下投影 | `(T, 7168)` | `(T, 1536)` | `LatentAttention.forward` → `qDown` |
| KV 下投影 | `(T, 7168)` | `(T, 512)` | `kvDown` |
| RoPE 分支 | `(T, 7168)` | `(T, 64)` | `ropeDown` |
| Q 上投影 + 拆头 | `(T, 1536)` | nope `(T, 128×128)` / rope `(T, 128×64)` | `qUp` + `sliceHeads` |
| KV 上投影 | `(T, 512)` | K `(T, 128×128)` / V `(T, 128×128)` | `kUp` / `vUp` |
| 缓存写入 | — | `compressedKv (T, 512)` + `ropeK (T, 64)` | `MlaCache.append` |
| 注意力 | — | `(T, 7168)` | 输出投影 `oProj` |
| FFN | `(T, 7168)` | `(T, 7168)` | `MoE.forward` 或 `SwiGLU.forward` |
| final norm + head | `(T, 7168)` | `(T, 129280)` | `finalNorm` + `lmHead` |

**注意最后一列**：MLA 的缓存里**没有**存 K/V 的上投影结果，只存 `(512 + 64)` 个元素。
这是整个 MLA 的意义所在，详见 [02-mla](02-mla.md)。

---

## 3. Pre-norm 残差结构

DeepSeek-V3 用的是 **pre-norm**（归一化在子层之前）：

```java
// DecoderLayer.forward —— 这是整个模型的骨架
Tensor h = inputNorm.apply(x);        // pre-norm
h = attention.forward(h, startPos, cache);
x = Ops.add(x, h);                     // 残差

Tensor f = postAttentionNorm.apply(x); // pre-norm
f = moeLayer ? moe.forward(f, false) : denseFfn.forward(f);
x = Ops.add(x, f);                     // 残差
```

对比 post-norm（原始 Transformer）：

| | pre-norm（DeepSeek-V3） | post-norm（原始 Transformer） |
|---|---|---|
| 顺序 | `x → norm → f(x) → x +=` | `x → f(x) → norm → x +=` |
| 训练稳定性 | 好（梯度路径不被 norm 截断） | 较差，需要 warmup |
| 最终输出 | 还要再 norm 一次 | 不需要 |

> 本仓库的 `Transformer` 在所有层结束后还有一个 `finalNorm`——
> 这正是 pre-norm 的代价：最后的隐藏状态需要再归一化一次才能喂给 lm_head。

---

## 4. 稠密层 vs MoE 层的分布

DeepSeek-V3 不是**所有层都用 MoE**。规则在 `Config.usesMoeAt`：

```java
public boolean usesMoeAt(int layerIndex) {
    if (layerIndex < firstKDenseReplace) {
        return false;                                        // 前 1 层是稠密
    }
    return ((layerIndex - firstKDenseReplace) % moeLayerFreq) == 0;
}
```

官方配置：`first_k_dense_replace=1`、`moe_layer_freq=1`，共 61 层。
所以**第 0 层稠密，第 1~60 层全是 MoE 层**。

**为什么第一层要稠密？** 因为第一层的隐藏状态是后续所有专家的输入基底，
用稠密 FFN 让它更「通用」一点，路由上去的分布会更稳。

```
层 0    : [RMSNorm → Attention → + ] → [RMSNorm → SwiGLU(dense) → + ]
层 1..60: [RMSNorm → Attention → + ] → [RMSNorm → MoE(256选8+1共享) → + ]
```

小配置 `Config.tiny()` 里是 2 层、`firstKDenseReplace=1`，所以是「1 稠密 + 1 MoE」——
测试时能同时覆盖两条路径。

---

## 5. 与 PyTorch 实现的逐层对照

官方仓库 `modeling_deepseek.py` 的类结构 → 本仓库的类：

| PyTorch | 本仓库 | 备注 |
|---|---|---|
| `DeepseekV3Config` | `Config` | 本仓库自带零依赖 JSON 解析器 |
| `DeepseekV3Attention` | `LatentAttention` | 含训练/推理两种模式 |
| `DeepseekV3MLAAttention` | 同上 | 官方也是同一个类里分支 |
| `DeepseekV3MoE` | `MoE` | |
| `DeepseekV3MLP` | `SwiGLU` | |
| `DeepseekV3TopkRouter` | `Router` + `LoadBalancer` | 官方一个类，本仓库拆成「选谁」和「均衡偏置」两个 |
| `DeepseekV3DecoderLayer` | `DecoderLayer` | |
| `DeepseekV3Model` | `Transformer` | |
| `DeepseekV3ForCausalLM` | `Transformer` + `Generator` | 本仓库把「模型」和「生成循环」分开了 |
| `DeepseekV3MultiTokenPrediction` | `MultiTokenPrediction` | |
| （无对应） | `Tokenizer` | 官方用 HuggingFace tokenizers，本仓库自己实现 byte-level BPE |

### 三个刻意的结构差异

**1. 前向函数带 `updateBias` 参数。**

官方在 `moe_infer` 和 `moe_train` 里走两条不同的路。本仓库用重载统一：

```java
public Tensor forward(Tensor x) { return forward(x, true); }

public Tensor forward(Tensor x, boolean updateBias) {
    // ...
    Tensor sel = router.select(scores, topK, balancer.bias());
    // ...
    if (updateBias) {
        balancer.update(load);     // 只在训练路径执行
    }
}
```

**为什么这么设计？** 见 [03-moe](03-moe.md) 的「前向必须是纯函数」。

**2. `Transformer` 和 `Generator` 分开。**

PyTorch 里生成循环写在 `generate()` 里，和模型绑死。本仓库把 `Generator` 独立出来，
好处是：模型可以单独做全量前向（训练/评测），生成器只管采样和 KV 缓存生命周期。

**3. `LoadBalancer` 和 `Router` 分开。**

路由的「打分 + top-k 选专家」是一回事，「负载均衡偏置的维护」是另一回事。
官方用同一个类里的两套函数，本仓库拆成两个类后，
`Router` 变成**无状态**的（除了门控权重），`LoadBalancer` 单独持有偏置。

---

## 6. 关键验证（不只是「能跑」）

| 性质 | 断言 | 在哪 |
|---|---|---|
| 前向是纯函数 | 同输入两次前向，logits 完全一致 | `ModelTest` |
| 增量 == 全量 | 逐位置 logit 一致（误差 ~1e-6，浮点累加顺序差异） | `ModelTest` |
| 生成确定性 | 同 seed 同 prompt → 同输出 | `ModelTest` |
| 每 token 恰好 k 个专家 | 路由结果数量恒定 | `MoeTest` |
| 共享专家恒定参与 | 无论怎么路由，共享专家的贡献始终在 | `MoeTest` |
| bias 不影响权重 | 加 bias 前后权重分布不变，只换「选谁」 | `MoeTest` |

其中「**增量 == 全量**」是最有价值的检验：任何缓存逻辑、RoPE 位置偏移、
因果掩码 off-by-one 的 bug 都会在这里暴露。

---

## 7. 下一步

- 想理解 MLA 的压缩原理 → [02-mla](02-mla.md)
- 想从 PyTorch 迁过来 → [06-from-pytorch](06-from-pytorch.md)
- 想看实现细节和踩坑 → [phase3-moe](phase3-moe.md) / [phase4-model](phase4-model.md) / [phase5-train](phase5-train.md)
