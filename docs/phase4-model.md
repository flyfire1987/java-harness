# Phase 4 · 完整解码器（DeepSeek-V3 的骨架）

> 对应模块：`modules/deepseek-model`
> 核心类：`Config` `DecoderLayer` `Transformer` `MultiTokenPrediction` `Generator` `Tokenizer`
> 测试：31 个，全绿

---

## 1. 一句话概括

Phase 1~3 分别造好了「零件」（张量、MLA、MoE），Phase 4 把它们**按官方顺序装起来**：
embedding → N 层 decoder → final norm → lm_head，再套上自回归生成循环。

---

## 2. 完整数据流

```
token ids  [T]
   │
   ├──→ Embedding            → (T, 7168)
   ├──→ DecoderLayer × 61
   │      ├── input_layernorm (RMSNorm)
   │      ├── self_attn (MLA)         ← Phase 2
   │      ├── residual add
   │      ├── post_attention_layernorm
   │      ├── mlp (MoE 或 稠密 SwiGLU) ← Phase 3
   │      └── residual add
   ├──→ final RMSNorm
   └──→ lm_head (Linear)     → (T, 129280) logits
```

对照 PyTorch：`DeepseekV3Model` ↔ `Transformer`，`DeepseekV2DecoderLayer` ↔ `DecoderLayer`。

---

## 3. Pre-norm 残差结构

```
x ──→ RMSNorm ──→ attention ──→ (+) ──→ x
                 └────────────────↑

x ──→ RMSNorm ──→ MoE/FFN   ──→ (+) ──→ x
                 └────────────────↑
```

**为什么是 Pre-norm**：LLaMA / DeepSeek 都把归一化放在子层**之前**，
残差流（residual stream）本身保持原始激活不被缩放。
好处是梯度可以直接穿过 61 层不被反复缩放，训练更稳。

---

## 4. 稠密层 vs MoE 层的分布

官方 `config.json` 里两个参数决定哪一层用 MoE：

| 参数 | V3 值 | 含义 |
|---|---|---|
| `first_k_dense_replace` | 1 | 前 1 层（第 0 层）用稠密 FFN |
| `moe_layer_freq` | 1 | 之后每隔 1 层放一个 MoE 层 |

代码里就是一个纯函数：

```java
public boolean usesMoeAt(int layerIndex) {
    if (layerIndex < firstKDenseReplace) return false;
    return ((layerIndex - firstKDenseReplace) % moeLayerFreq) == 0;
}
```

V3 的结果是：**第 0 层稠密，第 1~60 层全是 MoE**（60 个 MoE 层 + 1 个稠密层）。

---

## 5. Config：从 config.json 到对象

`Config` 只存超参、**不分配任何权重**（Phase 3 的教训：
V3 规模一实例化就是几百 GB，测试只能校验配置本身）。

内置两个解析入口：

```java
Config.deepseekV3();          // 官方超参
Config.fromJson(jsonText);    // HuggingFace 风格 config.json
```

因为要保持「零第三方运行时依赖」，本模块自带一个**递归下降 JSON 解析器**
（`Config.Json`，约 200 行），不引入 Jackson/Gson。
它支持对象/数组/字符串/数字/布尔/null，未知字段忽略，缺失字段保留默认值。

关键点：官方 V3 的 `q_lora_rank` 是 `null`（Q 不走 LoRA 降维），
此时保留默认的 1536（与 V2 一致），因为本项目的 MLA 实现固定走 LoRA 路径。

---

## 6. MTP（Multi-Token Prediction）

V3 的「深度优化」：让模型**一次预测好几个 token**，每个预测位置有独立的头。

```
主模型：  h_t     → 预测 t+1
MTP 模块：h_t     → 预测 t+2
```

结构：

```
主模型隐藏状态 h_t  →  enorm (RMSNorm)  ──┐
                                          ├─→ 拼接 (T, 2*dim)
embedding(token t+1) →  ───────────────────┘        │
                                                     ↓
                                              proj (2*dim → dim)
                                                     ↓
                                              Transformer.Block
                                                     ↓
                                                lm_head → t+2
```

两个收益：

1. **训练信号更密集**——每个位置同时提供 1 步和 2 步监督，表征更「前瞻」，利好 CoT 任务；
2. **投机解码的天然载体**——MTP 头一次吐 2 个候选，配合验证机制把接受率提高约 1.8 倍（论文数据）。

官方实现里 MTP 层**共享主模型的 embedding 与 lm_head**，
所以 `MultiTokenPrediction` 的构造函数支持传入共享的 `Embedding` / `Linear`。

---

## 7. 生成循环与采样

```
prompt ──→ prefill（全量前向）──→ logits
                                      │
                    ┌─────────────────┘
                    ↓
              采样下一个 token
                    │
                    ↓ （把新 token 喂回去，缓存增长）
              增量前向 → logits → 采样 → ...
```

`Generator.Options` 支持：

| 参数 | 作用 |
|---|---|
| `temperature` | 0 = 贪心（argmax）；>0 走 softmax 随机采样 |
| `top-k` | 只在概率最高的 k 个 token 里采样 |
| `top-p` | nucleus：按概率降序累加，取累计概率刚超过 p 的最小集合 |
| `repetitionPenalty` | 已出现过的 token 被惩罚（正数除、负数乘），避免复读 |
| `maxNewTokens` | 生成上限 |
| `seed` | 采样随机源——**同 seed 同 prompt 必得同输出** |

---

## 8. 本 Phase 抓到的真实 bug

### 8.1 前向不是纯函数（MoE 的均衡偏置在前向里被更新）

**现象**：`greedyGenerationIsStable` 测试失败——同一个模型、贪心解码，两次生成的 token 不同。

**根因**：`MoE.forward()` 每次前向都会统计负载并 `balancer.update(lastLoad)`，
也就是**前向过程偷偷改了模型状态**。偏置一变，下一次路由选中的专家就变了。

后果有两个：

- 生成不确定（贪心也不确定）；
- **增量解码 ≠ 全量解码**——因为增量路径多跑了几次前向，偏置被更新了更多次。

**修法**：

```java
// MoE.java
public Tensor forward(Tensor x, boolean updateBias) { ... }

// DecoderLayer.java —— 推理路径不更新偏置
f = moeLayer ? moe.forward(f, false) : denseFfn.forward(f);
```

这其实**更贴近官方实现**：官方把均衡偏置的更新放在**训练循环**里，前向本身不改状态。

### 8.2 BPE 合并的顺序错了

第一版 `applyMerges` 实现的是「从左到右找到第一个可合并对就合并」，
这**不是**标准 BPE。标准语义是「每一轮选 **rank 最小**（最优先）的可合并对」，
rank 来自 `tokenizer.json` 的 `merges` 数组顺序。

修法：每轮扫描所有相邻对，选 rank 最小的那个合并。

### 8.3 合并出来的 token 解不回原文

第一版 `decode()` 假设每个 token 就是一个字节，但合并出来的 token 是**多个字节符号的拼接**。

修法：沿合并规则**递归展开**回原始字节：

```java
private byte[] bytesOf(String token) {
    if (token.length() == 1) return new byte[]{(byte) tokenByte(token)};
    String[] parts = mergeSource.get(token);   // 它的两个来源
    byte[] a = bytesOf(parts[0]);
    byte[] b = bytesOf(parts[1]);
    // 拼接
}
```

### 8.4 BPE 训练没在语料上应用合并

第一版 `train()` 只是统计频率、记下合并规则，但**没有把合并应用到语料序列上**，
所以第二轮统计的仍然是原始字节对，永远学不到多字节 token。

修法：标准 BPE 训练流程——合并最高频对后，**在语料上应用这次合并**，再重新统计。

### 8.5 未使用的 token 解码会静默返回垃圾

`<|unused_0|>` 这种占位 token 没有字节来源，
解码时应当明确报错，而不是抛一个看不懂的「索引越界」。

---

## 9. 关键验证

| 验证 | 结论 |
|---|---|
| **前向是纯函数** | 同样输入两次前向，106 个 logit 全部一致（1e-4 内） |
| **增量 == 全量** | 逐 token 增量解码与一次性全量前向**逐位置**一致 |
| **层数可堆叠** | Transformer 层数 == 配置层数；第 0 层稠密、其余 MoE |
| **config 解析** | 官方 config.json 全字段解析正确，`q_lora_rank: null` 保留默认 |
| **生成确定性** | 同 seed 同 prompt 两次生成完全一致；贪心解码同样确定 |
| **EOS 停止** | 构造固定输出头，生成在 EOS 处立即停止（0 个 token） |
| **分词器往返** | 中英文 encode→decode 完全还原；学到的合并规则生效（token 数 < 字符数） |
| **MTP** | 两步预测头输出 (T, vocabSize)，共享主模型 embedding 与 lm_head |

---

## 10. 对照表（Java ↔ PyTorch）

| PyTorch | Java |
|---|---|
| `DeepseekV3Config` | `Config` |
| `DeepseekV3Model` | `Transformer` |
| `DeepseekV2DecoderLayer` | `DecoderLayer` |
| `DeepseekV3MTPLayer` | `MultiTokenPrediction` |
| `LlamaForCausalLM.generate` | `Generator` |
| `tokenizers` (BPE) | `Tokenizer` |
