# DeepSeek-V3 Java 复刻

> 用**纯 Java 17** 复刻 DeepSeek-V3 的核心架构：MLA、细粒度 MoE、MTP、GRPO。
> 核心模块**零第三方运行时依赖**——不引 PyTorch、不引 NDArray、不引任何数值库。
> 代码量不大，但每个设计决策都对着官方实现和论文逐条核对过。

仓库：<https://github.com/flyfire1987/java-harness>

---

## 为什么写这个

DeepSeek-V3 的开源代码是 **Python + PyTorch**。但工程落地时你未必想为了跑一个注意力变体就装一整套 CUDA 环境。

这个仓库做的是同一件事的另一条路：**用 Java 把「架构本身」表达清楚**。

- 每一步都能和 PyTorch 的对应代码逐行对照
- 每个关键性质都有测试钉住（不是「看起来对」，是「断言过」）
- 不做性能竞赛——Java 的定位是**读懂架构、改架构、验证架构**

---

## 快速开始

```bash
git clone https://github.com/flyfire1987/java-harness.git
cd java-harness

mvn -B compile     # 编译（默认零依赖）
mvn -B test        # 跑 133 个测试
```

跑一个例子：

```bash
mvn -B -q compile
CP=$(ls -d modules/*/target/classes | tr '\n' ':')
javac -encoding UTF-8 -cp "$CP" -d out examples/*.java
java -cp "$CP:out" io.github.flyfire1987.deepseek.examples.Example04Transformer
```

> **不装 Maven 也能跑**：核心代码零依赖，`javac` 直接编译即可。
> JUnit 只在测试阶段需要。

---

## 架构一览

```
输入 token ids
      │
      ▼
┌─────────────────────────────────────────────┐
│  Embedding                                  │  token → 向量
└─────────────────────────────────────────────┘
      │
      ▼  × N 层（61 层）
┌─────────────────────────────────────────────┐
│  RMSNorm (pre-norm)                         │
│      ↓                                      │
│  LatentAttention  ←── MLA                   │  Q/KV 低秩压缩 + 解耦 RoPE
│      ↓                                      │
│  + 残差                                     │
│      ↓                                      │
│  RMSNorm (pre-norm)                         │
│      ↓                                      │
│  SwiGLU (稠密层)  或  MoE (稀疏层)          │  256 专家选 8 + 1 共享
│      ↓                                      │
│  + 残差                                     │
└─────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────┐
│  final RMSNorm → lm_head                    │  → logits
└─────────────────────────────────────────────┘
      │
      ▼
   采样（temperature / top-p / top-k / 重复惩罚）

旁路：MultiTokenPrediction（MTP）—— 主干隐藏状态 → 预测 t+2
```

---

## 模块索引

| 模块 | 内容 | 测试 |
|---|---|---|
| [`deepseek-core`](modules/deepseek-core) | `Tensor` / `Shape` / `MatMul` / `Ops` / `RMSNorm` / `RotaryEmbedding` / `Linear` / `Embedding` / `KvCache` | 26 |
| [`deepseek-attention`](modules/deepseek-attention) | `MlaConfig` / `MlaCache` / `LatentAttention`（含 Absorb 模式） | 14 |
| [`deepseek-moe`](modules/deepseek-moe) | `MoeConfig` / `SwiGLU` / `Expert` / `Router` / `LoadBalancer` / `MoE` | 24 |
| [`deepseek-model`](modules/deepseek-model) | `Config` / `DecoderLayer` / `Transformer` / `MultiTokenPrediction` / `Generator` / `Tokenizer` | 31 |
| [`deepseek-train`](modules/deepseek-train) | `AdamW` / `Schedule` / `GRPO` / `SFTData` / `AuxLossFreeBalancer` | 27 |
| [`agent-harness`](modules/agent-harness) | 独立的 Java agent harness（工具、权限、记忆、循环） | 11 |
| **合计** | | **133** |

依赖方向是单向的，没有环：

```
core ← attention ← model ← train
  └──── moe ─────┘
```

---

## 文档

| 文档 | 内容 |
|---|---|
| [01-architecture](docs/01-architecture.md) | 整体架构与 PyTorch 实现的逐层对照 |
| [02-mla](docs/02-mla.md) | MLA 详解：低秩 KV 压缩 + 解耦 RoPE + Absorb 模式 |
| [03-moe](docs/03-moe.md) | 细粒度 MoE 与无辅助损失均衡 |
| [04-mtp](docs/04-mtp.md) | Multi-Token Prediction |
| [05-grpo](docs/05-grpo.md) | GRPO：DeepSeek-R1 的强化学习 |
| [06-from-pytorch](docs/06-from-pytorch.md) | **给 Java 工程师的迁移指南**（建议先看这个） |
| [07-harness](docs/07-harness.md) | agent harness 手册（Java 版） |
| [phase3-moe](docs/phase3-moe.md) / [phase4-model](docs/phase4-model.md) / [phase5-train](docs/phase5-train.md) | 各阶段的实现笔记与踩坑记录 |

---

## 例子

[`examples/`](examples) 下 6 个可直接运行的例子：

| 文件 | 演示什么 |
|---|---|
| `Example01Tensor.java` | 张量、广播、softmax、矩阵乘（朴素 vs 分块） |
| `Example02Mla.java` | MLA 注意力与 KV 缓存压缩比 |
| `Example03Moe.java` | MoE 路由、top-k 语义、均衡偏置演化 |
| `Example04Transformer.java` | 全量 vs 增量解码、贪心生成、确定性 |
| `Example05Tokenizer.java` | byte-level BPE 与 BPE 训练 |
| `Example06Training.java` | AdamW、LR 调度、GRPO 优势、SFT 掩码 |

---

## 三个最值得记住的点

**1. 前向必须是纯函数。**
MoE 的负载均衡偏置如果在前向里偷偷更新，模型就不再是纯函数：贪心解码会变得不确定，增量解码也不再等于全量解码。偏置更新必须放在训练循环里——本仓库的 `MoE.forward(x, boolean updateBias)` 就是为此拆开的。

**2. 均衡偏置只影响「选谁」，不影响「权重多少」。**
这是 DeepSeek-V3 无辅助损失均衡法能「不改变模型输出」的关键。路由用 `score + bias` 排序取 top-k，但权重仍然取**无 bias 的原始概率**再归一化。

**3. 增量解码必须等于全量解码。**
这是检验注意力实现是否正确的金标准。任何缓存逻辑、RoPE 偏移、因果掩码的 bug 都会在这里暴露。

---

## 状态

| Phase | 内容 | 状态 |
|---|---|---|
| 0 | 骨架与规范 | ✅ |
| 1 | deepseek-core：张量与基础算子 | ✅ |
| 2 | deepseek-attention：MLA | ✅ |
| 3 | deepseek-moe：细粒度 MoE | ✅ |
| 4 | deepseek-model：完整解码器 | ✅ |
| 5 | deepseek-train：训练脚手架 | ✅ |
| 6 | 文档与示例 | ✅ |
| 7 | 工程化（CI / LICENSE / 贡献指南） | ✅ |
| 8 | 门户与发布 | ✅ |

更多细节见 [PLAN.md](PLAN.md) 与 [STATUS.json](STATUS.json)。

---

## License

[MIT](LICENSE)

## 致谢

- [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437)
- [DeepSeek-V3 官方仓库](https://github.com/deepseek-ai/DeepSeek-V3)
- [DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1)
