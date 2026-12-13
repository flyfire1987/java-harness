# 03 · MoE 与无辅助损失均衡

> 细粒度 MoE（Fine-grained Mixture-of-Experts）是 DeepSeek-V3 的核心。
> 本篇讲清三件事：**怎么路由**、**怎么在不影响输出的前提下均衡**、**为什么前向必须是纯函数**。

---

## 1. 一句话概括

256 个路由专家，每个 token 只激活 8 个（+1 个共享专家常驻）。
难点不在「稀疏」，而在**怎么让专家负载均衡，又不改变模型的数学行为**。

---

## 2. 关键超参

| 字段 | V3 值 | 含义 |
|---|---|---|
| `nExperts` | 256 | 路由专家数 |
| `nShared` | 1 | 共享专家数 |
| `topK` | 8 | 每 token 激活的路由专家数 |
| `moe_intermediate_size` | 2048 | 专家 FFN 中间维度 |
| `first_k_dense_replace` | 1 | 前几层用稠密 FFN |
| `moe_layer_freq` | 1 | 每隔几层放一个 MoE 层 |
| `aux_loss_alpha` | 0.001 | 均衡 update_rate |

**每 token 实际激活 9 个专家**（8 路由 + 1 共享），但**总共有 256 个**——
这就是「细粒度」的含义：专家多、单专家小、组合多。

---

## 3. 数据流

```
x (T, 7168)
   │
   ├──► Router.scores(x)         点积门控 → (T, 256)
   │        │
   │        └──► softmax → 路由概率 (T, 256)
   │
   ├──► Router.select(probs, k=8, bias)
   │        │
   │        ├──► 每 token 选中 8 个专家 + 8 个归一化权重
   │        │
   │        └──► 专家们各自只处理「路由到自己的 token」
   │
   ├──► 加权累加 → (T, 7168)
   │
   └──► 共享专家：处理**全部** token，恒定参与
            │
            └──► 加上共享专家的输出
```

### 门控是点积，不是矩阵乘法

```java
public Router(int nExperts, int dim, float[] gateWeight) { ... }
```

路由分数 = **x 与门控权重的点积**（每个专家一个门控向量），不是 `x @ W` 这种
「所有专家一起算」的矩阵乘。区别在于：

- 点积：每个专家独立打分，复杂度 O(T × nExperts × dim)
- 矩阵乘：一次算完所有专家的「输出」，复杂度一样但语义不同

DeepSeek-V3 用的是点积门控 + softmax + top-k。

---

## 4. 核心机制：bias 只影响「选谁」

这是整个设计里最关键、也最容易写错的一点。

### 无辅助损失均衡（auxiliary-loss-free）

传统做法：往损失里加一个「辅助损失」惩罚负载不均。这会**改变模型的优化目标**。

DeepSeek-V3 的做法：维护一个偏置向量 `b`，更新规则是

```
b_i += u · sign(mean_load − f_i)
```

即：负载低于平均的专家 bias 加上 u（更容易被选中），负载高于平均的减去 u。

代码：

```java
public void update(int[] load) {
    double mean = sum / nExperts;
    for (int i = 0; i < nExperts; i++) {
        if (load[i] > mean) {
            bias[i] -= updateRate;   // 过载 → 降权
        } else if (load[i] < mean) {
            bias[i] += updateRate;   // 欠载 → 升权
        }
    }
}
```

### 为什么这不改变模型输出

因为 **bias 只参与「比较大小」，不参与「算权重」**：

```java
/**
 * 按分数选 top-k 专家。
 *
 * <p><b>注意</b>：{@code bias} 只用来比较大小（决定「选谁」），
 * 权重仍然取<b>无 bias 的原始概率</b>并重新归一化。
 * 这正是 DeepSeek-V3 无辅助损失均衡法能做到「不改变模型输出」的原因。
 */
public Selection select(Tensor scores, int k, float[] bias) {
    // ...
    // 用 (原始分数 + bias) 排序取 top-k
    java.util.Arrays.sort(idx, (a, c) -> {
        float fa = sd[rowOff + a] + (b == null ? 0f : b[a]);
        float fc = sd[rowOff + c] + (b == null ? 0f : b[c]);
        // ...
    });
    // 但权重取的是无 bias 的原始概率，重新归一化
}
```

**一句话**：偏置改变的是「选哪 8 个专家」，不是「这 8 个专家各占多少权重」。
所以均衡偏置可以在训练中自由调整，而模型的数学行为保持不变。

---

## 5. 共享专家

除了 8 个路由专家，还有一个**共享专家**，它处理**所有** token，恒定参与。

- 共享专家的中间维度 = `moe_intermediate_size × nShared`（因为 1 个共享专家）
- 它的作用是「兜底」：token 总能在共享专家这里学到一些通用知识，
  路由专家则负责专业化

```java
public int activeExpertsPerToken() {
    return numExpertsPerTok + nShared;   // 8 + 1 = 9
}
```

---

## 6. ⚠️ 前向必须是纯函数

**这是本项目最重要的一条纪律，Phase 4 抓到的真 bug 就是它。**

### 问题

如果 MoE 的前向里更新了均衡偏置：

1. **贪心解码不再确定**——同一个 prompt 跑两次，输入相同但偏置变了，输出可能不同
2. **增量解码 ≠ 全量解码**——增量路径前向次数更多，偏置被更新更多次
   （全量前向 1 次更新，增量解码 N 次更新 N 次，数值必然不同）

### 解决

把偏置更新从前向里拆出来：

```java
public Tensor forward(Tensor x, boolean updateBias) {
    // ...
    if (updateBias) {
        balancer.update(load);
    }
    return out;
}
```

推理路径一律传 `false`：

```java
// DecoderLayer.forward
// 推理不做负载均衡更新：均衡偏置只在训练里调整，
// 前向保持纯函数性质（同样输入必得同样输出，增量解码才等于全量解码）
f = moeLayer ? moe.forward(f, false) : denseFfn.forward(f);
```

**训练循环里**才手动调 `balancer.update(load)`。

### 踩坑记录

Phase 4 写 `DecoderLayer` 时，直接调了 `moe.forward(f)`（默认 `updateBias=true`），
结果：

- 贪心解码测试 flaky（同 seed 同 prompt 偶发不一致）
- 增量 == 全量的断言在某些 seed 下失败

修复就是把 `DecoderLayer` 里的调用改成 `moe.forward(f, false)`，
均衡偏置的更新挪到训练侧（`AuxLossFreeBalancer`）。

---

## 7. 配置和权重要分开

```java
// 只存参数，不分配权重
public static MoeConfig deepseekV3() {
    return new MoeConfig(7168, 256, 2048, 8, 1, 1, 1, 0.001f);
}
```

`MoeConfig.deepseekV3()` **不会**分配 45 GB 权重，只是一个配置对象。
真要实例化：

```java
/**
 * DeepSeek-V3 规模的 MoE。
 *
 * <p><b>警告</b>：会分配约 45 GB 权重，普通机器必然 OOM。
 * 仅在真实训练/推理环境使用；单测请用 {@link MoeConfig#deepseekV3()}。
 */
public static MoE deepseekV3(long seed) {
    return new MoE(MoeConfig.deepseekV3(), seed);
}
```

单测用 `MoE.tiny(seed)`。

---

## 8. 关键验证

| 断言 | 说明 |
|---|---|
| 路由确定性 | 同输入 + 同 bias → 同选中的专家 |
| 每 token 恰好 k 个 | 路由结果数量恒定 |
| 权重和为 1 | 选中专家的权重归一化 |
| bias 不影响权重 | 加 bias 前后权重分布不变，只换「选谁」 |
| 均衡偏置收敛 | 反复前向后偏置把负载推向均匀 |
| 共享专家恒定参与 | 无论怎么路由，共享专家的贡献始终在 |
| 前向是纯函数 | 推理路径（`updateBias=false`）两次前向结果一致 |

「**均衡偏置收敛**」这条要注意：`updateRate` 默认只有 0.001，
真实训练要跑上万步才能看出负载变匀。跑 20 轮是**看不出变化**的——
这在 `examples/Example03Moe.java` 里有明确标注，别被误导。

---

## 9. 相关文件

- `modules/deepseek-moe/src/main/java/.../MoeConfig.java`
- `modules/deepseek-moe/src/main/java/.../SwiGLU.java`
- `modules/deepseek-moe/src/main/java/.../Expert.java`
- `modules/deepseek-moe/src/main/java/.../Router.java`
- `modules/deepseek-moe/src/main/java/.../LoadBalancer.java`
- `modules/deepseek-moe/src/main/java/.../MoE.java`
- 训练侧：`modules/deepseek-train/src/main/java/.../AuxLossFreeBalancer.java`
- 测试：`modules/deepseek-moe/src/test/java/.../MoeTest.java`（24 个）
- 例子：`examples/Example03Moe.java`
