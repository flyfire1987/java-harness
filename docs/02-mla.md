# 02 · MLA 详解（多头潜在注意力）

> MLA 是 Multi-head Latent Attention，DeepSeek-V2 引入、V3 继续用的核心结构。
> 一句话：**把 KV 缓存从「按头存」压成「按秩存」**。

---

## 1. 传统 MHA 的问题

标准多头注意力（MHA）每个头都要存自己的 K 和 V：

```
缓存量 = nHeads × (qkHeadDim + vHeadDim) × 层数 × 序列长度 × 2字节
       = 128 × (128 + 128) × 61 × 序列长度 × 2
       = 2,359,296 字节 / token / 模型
```

DeepSeek-V3 的上下文是 163840 token。照这个算，**光 KV 缓存就要 386 GB**。

---

## 2. MLA 的做法：低秩压缩 + 上投影

### 核心思路

不上投影 K/V 之前，先把它们**压缩到一个低维空间**（512 维），缓存这个压缩结果，
需要的时候再上投影回去。

```
缓存量 = (kvLoraRank + qkRopeHeadDim) × 层数 × 序列长度 × 2
       = (512 + 64) × 61 × 序列长度 × 2
       = 70,272 字节 / token / 模型
```

**压缩比 33.6×**（单层看是 32768/576 = 56.9×）。

代码里就是这两个数：

```java
public int mhaCacheSizePerToken() {
    return nHeads * (qkNopeHeadDim + vHeadDim);   // 128 × (128+128) = 32768
}

public int mlaCacheSizePerToken() {
    return kvLoraRank + qkRopeHeadDim;            // 512 + 64 = 576
}

public float cacheCompression() {
    return (float) mhaCacheSizePerToken() / mlaCacheSizePerToken();
}
```

### 但这不是免费的

上投影意味着**每次注意力计算都要把 K/V 从 512 维还原到 128×128**。
推理时序列已经很长，每一步都做这个还原，计算量不小。

**Absorb 模式**就是解决这个的（见第 5 节）。

---

## 3. 解耦 RoPE（decoupled RoPE）

这是 MLA 里最容易被忽略、也最容易写错的地方。

### 问题

RoPE 要作用在 K 和 Q 上，才能编码相对位置。但 MLA 里：

- **K 的「Nope 部分」**（位置无关的内容部分）可以走压缩路径
- **K 的「Rope 部分」**（位置相关的部分）**不能压缩**，否则位置信息被抹掉

而且逐头应用 RoPE 会让「不同头同一位置」的 RoPE K 变成 128 份，
缓存又膨胀了。

### 解法

把 Q/K 拆成两段：

| 部分 | 维度（V3） | 处理方式 |
|---|---|---|
| Nope（内容） | 128 | 参与 KV 压缩，**不施加 RoPE** |
| Rope（位置） | 64 | **不压缩**，所有头**共享一份**，施加 RoPE |

```java
// Q 上投影后按头拆开
Tensor qNope = sliceHeads(qAll, H, dk, dn, T);       // (T, H*dn)  取每头前 dn 维
Tensor qRope = sliceHeads(qAll, H, dk, dr, T, dn);   // (T, H*dr)  取每头后 dr 维

// RoPE 只作用在 qRope 上，且按 (位置, 头) 交错展开
for (int h = 0; h < H; h++) {
    for (int t = 0; t < T; t++) {
        rope.apply(qRope.data(), startPos + t, (t * H + h) * dr);
    }
}

// K 的 RoPE 分支：每个位置一份，所有头共享
for (int t = 0; t < T; t++) {
    rope.apply(kRope.data(), startPos + t, t * dr);
}
```

**缓存里存的就是**：压缩后的 KV（512 维）+ 一份 RoPE K（64 维）。

```java
// MlaCache.append
public void append(float[] compressedKv, float[] ropeK) {
    if (compressedKv.length != kvLoraRank) { ... }
    if (ropeK.length != qkRopeHeadDim) { ... }
    kvC.add(compressedKv);
    kRope.add(ropeK);
}
```

---

## 4. 完整数据流

```
输入 x (T, 7168)
   │
   ├──► qDown   ──► (T, 1536) ──► qUp ──► (T, 128×192)
   │                                      ├──► qNope (T, 128×128)   不加 RoPE
   │                                      └──► qRope (T, 128×64)    加 RoPE
   │
   ├──► kvDown  ──► (T, 512)  ──┬──► kUp ──► K (T, 128×128)
   │                            └──► vUp ──► V (T, 128×128)
   │
   └──► ropeDown ──► (T, 64) ──► 加 RoPE ──► ropeK (T, 64)

缓存写入：compressedKv (T, 512) + ropeK (T, 64)

注意力计算：
   Q_nope · K_nope^T + Q_rope · K_rope^T
   ↓
   softmax( · / sqrt(qkHeadDim) )
   ↓
   × V  →  (T, 128×128) ──► oProj ──► (T, 7168)
```

注意：**K 的 Nope 部分也要上投影**（从 512 到 128×128），这正是 Absorb 模式要消掉的。

---

## 5. Absorb 模式（推理优化）

把上投影矩阵**融进 Q 和输出投影里**，推理时就完全不需要还原 K/V 了。

```java
/**
 * 前向传播（Absorb 模式，推理优化）。
 *
 * <p>把 W_UK 融进 Q 的上投影、W_UV 融进输出投影，
 * 省掉推理时对全量 KV 的上投影计算。</p>
 */
public Tensor forwardAbsorbed(Tensor x, int startPos, MlaCache cache) {
```

数学上：
- 训练模式：( o = mathrm{softmax}(Q K^T) V )，其中 (K = W_{UK} c_K)
- Absorb：把 (W_{UK}) 吸进 (Q)：(Q' = Q W_{UK})，于是 (Q' c_K^T = Q K^T)
- 输出侧同理，把 (W_{UV}) 吸进输出投影

代价是**不能直接拿缓存里的东西算注意力**，必须走另一条路。

```java
// Transformer.Block 里的用法
public Tensor forward(Tensor x, int startPos, MlaCache cache) {
    // ...
}
```

> 本仓库两种模式都实现了，训练模式（`forward`）是主路径，
> Absorb 模式（`forwardAbsorbed`）是推理优化路径。

---

## 6. 关键超参（DeepSeek-V3 官方）

| 字段 | 值 | 含义 |
|---|---|---|
| `dim` | 7168 | 模型隐藏维度 |
| `nHeads` | 128 | 注意力头数 |
| `qLoraRank` | 1536 | Q 的低秩压缩维度 |
| `kvLoraRank` | 512 | KV 的低秩压缩维度 |
| `qkNopeHeadDim` | 128 | 每头「内容」部分维度 |
| `qkRopeHeadDim` | 64 | 每头「位置」部分维度 |
| `vHeadDim` | 128 | V 的每头维度 |
| `ropeTheta` | 10000 | RoPE 频率基数 |
| `maxPositions` | 163840 | 最大位置数 |

```java
public static MlaConfig deepseekV3() {
    return new MlaConfig(7168, 128, 1536, 512, 128, 64, 128, 10000f, 163840);
}
```

---

## 7. 关键验证

| 断言 | 说明 |
|---|---|
| 缓存压缩比正确 | `mlaCacheSizePerToken() < mhaCacheSizePerToken()` |
| 缓存只存压缩态 | 缓存里只有 `(kvLoraRank + qkRopeHeadDim)` 个元素 |
| 增量 == 全量 | 逐位置 logits 一致（误差 ~1e-6） |
| RoPE 位置正确 | 相同偏移下的增量解码与全量一致 |
| Absorb 模式等价 | 两种模式输出在误差范围内一致 |

增量 == 全量这条最关键：**RoPE 的位置偏移如果算错（比如忘了 `startPos`），
全量前向和增量解码就会给出不同结果**，测试立刻能抓到。

---

## 8. 一个容易踩的坑

RoPE 应用时**每个头的偏移量不同**：

```java
rope.apply(qRope.data(), startPos + t, (t * H + h) * dr);   // Q：按 (位置, 头) 交错
rope.apply(kRope.data(), startPos + t, t * dr);               // K：按位置
```

Q 的 rope 部分布局是 `(T, H, dr)`，所以第 `t` 个位置、第 `h` 个头的偏移是
`(t * H + h) * dr`。如果写成 `t * dr`，多头的 RoPE 位置就全错了——
而且**不会报错**，只会让模型输出变差。这种 bug 必须靠「增量 == 全量」来兜底。

---

## 9. 相关文件

- `modules/deepseek-attention/src/main/java/.../MlaConfig.java`
- `modules/deepseek-attention/src/main/java/.../MlaCache.java`
- `modules/deepseek-attention/src/main/java/.../LatentAttention.java`
- 测试：`modules/deepseek-attention/src/test/java/.../MlaTest.java`（14 个）
- 例子：`examples/Example02Mla.java`
