# 04 · MTP（Multi-Token Prediction）

> MTP 让模型在推理时**一次预测多个 token**，减少自回归的串行步数。
> 本篇讲它怎么接在主模型上，以及为什么要按官方的顺序做。

---

## 1. 一句话概括

MTP 是个**旁路**：主模型在位置 t 产出隐藏状态，MTP 头拿这个隐藏状态 + 位置 t+1 的
token embedding，预测位置 **t+2** 的分布。

---

## 2. 为什么需要它

标准自回归解码：生成 N 个 token 就要跑 N 次前向，每次只能往前推进一步。

MTP 的思路：在训练时就让模型「习惯」提前预测下一两个 token，
推理时就能用**推测解码（speculative decoding）**的方式一次验证多个 token。

DeepSeek-V3 官方配置：`num_nextn_predict = 1`，即深度为 1（预测 t+2）。

---

## 3. 数据流

```
主模型 hiddenState (T, 7168)     ← 位置 t 的隐藏状态
nextToken        (T)              ← 位置 t+1 的 token id
        │
        ├──► RMSNorm(hiddenState)          → (T, 7168)
        ├──► Embedding(nextToken)          → (T, 7168)
        │
        └──► 拼接 → (T, 14368)
                 │
                 ▼
          Linear proj: 14368 → 7168      → (T, 7168)
                 │
                 ▼
          Transformer.Block (一层)        → (T, 7168)
                 │
                 ▼
          lm_head: 7168 → 129280         → (T, 129280)  预测 t+2
```

---

## 4. 官方顺序不能改

```java
public Tensor forward(Tensor hiddenState, int[] nextToken) {
    int dim = config.hiddenSize();
    // ...
    // 官方顺序：先对隐藏状态做 enorm，再与下一 token 的 embedding 拼接
    Tensor normalized = norm.apply(hiddenState);
    Tensor tokEmb = embedding.forward(nextToken);
    float[] merged = new float[rows * dim * 2];
    System.arraycopy(normalized.data(), 0, merged, 0, rows * dim);
    System.arraycopy(tokEmb.data(), 0, merged, rows * dim, rows * dim);

    // 投影回 dim，再过一个 block
    Tensor x = proj.forward(new Tensor(merged, Shape.of(rows, dim * 2)));
    x = block.forward(x, 0, null);
    return lmHead.forward(x);
}
```

三个容易搞错的点：

1. **必须先 RMSNorm 再拼接**。官方是 `enorm(hidden_state)` 然后和 embedding 拼。
   顺序反了数值就不对。
2. **拼接顺序是 [归一化后的隐藏状态, token embedding]**。
3. **拼接后要投影回 dim**（14368 → 7168），不是直接进 block。

---

## 5. 共享 vs 独立权重

```java
public MultiTokenPrediction(Config config, long seed, int depth,
                            Embedding embedding, Linear lmHead) {
    // ...
    this.embedding = embedding != null
            ? embedding
            : Embedding.randn(config.vocabSize(), config.hiddenSize(), seed);
    // ...
    this.lmHead = lmHead != null
            ? lmHead
            : Linear.randn(config.hiddenSize(), config.vocabSize(), seed * 31L + 11L);
}
```

传 `null` 表示自建，传非 null 表示**共享主模型的权重**。
官方实现里 MTP 头是共享 embedding 和 lm_head 的——这样 MTP 参数量才小得多。

---

## 6. Transformer.Block

MTP 里的「一层」用的是 `Transformer.Block`，不是完整的 `DecoderLayer`：

```java
public static final class Block {
    public Block(Config config, long seed) { ... }
    public Block(Config config, long seed, boolean moeLayer) { ... }
    public Tensor forward(Tensor x, int startPos, MlaCache cache) { ... }
}
```

区别：`DecoderLayer` 有**两个** RMSNorm（attention 前 + FFN 前），
`Block` 是可配置的精简版。MTP 用它是因为 MTP 头本身已经是个「轻量预测头」，
不需要完整的双层结构。

---

## 7. 关键验证

| 断言 | 说明 |
|---|---|
| 输出形状 | `(T, vocabSize)` |
| 深度正确 | `depth()` 返回构造时的值 |
| 输入校验 | 隐藏状态形状错 / token 数量不匹配 → 抛异常 |
| proj 形状 | `proj.in() == hiddenSize * 2` |

---

## 8. 相关文件

- `modules/deepseek-model/src/main/java/.../MultiTokenPrediction.java`
- `modules/deepseek-model/src/main/java/.../Transformer.java`（`Block` 内部类）
- 测试：`modules/deepseek-model/src/test/java/.../ModelTest.java`
- 详见 [phase4-model](phase4-model.md) 第 6 节
