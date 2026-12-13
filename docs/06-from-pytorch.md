# 06 · 给 Java 工程师的迁移指南（从 PyTorch 过来）

> 这篇假设你会写 Java，但**没写过深度学习框架**。
> 目标：把 PyTorch 的心智模型翻译成 Java 的对应物，看完能自己改这个仓库。

---

## 1. 最重要的一个概念差异

**PyTorch 是「张量图 + 自动求导」，Java 这里是「手写前向 + 手写梯度」。**

| | PyTorch | 本仓库 |
|---|---|---|
| 前向 | 写一次，autograd 自动记录 | 写一次，手写 |
| 反向 | 自动 | **没有实现** |
| 设备 | CPU / CUDA 自动切 | 只有 CPU（纯 Java float[]） |
| 批量 | 自由 | 靠 `Shape` 描述 |

**所以这个仓库是「读架构 / 改架构」用的，不是「训大模型」用的。**
如果你想真的训 671B，那还是用 PyTorch。

但如果你想搞明白「MLA 到底怎么算的」「MoE 的均衡为什么不影响输出」，
纯 Java 有个巨大优势：**每一行都在你眼前，没有黑箱。**

---

## 2. Tensor 的对应物

| PyTorch | 本仓库 |
|---|---|
| `torch.Tensor` | `Tensor` |
| `torch.Size` | `Shape` |
| `tensor.shape` | `tensor.shape()` |
| `tensor.dim()` | `tensor.rank()` |
| `tensor.size(0)` | `tensor.dim(0)` |
| `tensor[idx]` | `tensor.get(idx...)` |
| `t1 + t2` | `Ops.add(t1, t2)` |
| `torch.softmax(x, -1)` | `Ops.softmax(x)` |
| `x.transpose(0, 1)` | `x.transpose2D()` |
| `x.reshape(...)` | `x.reshape(...)` |
| `nn.Linear` | `Linear` |
| `nn.Embedding` | `Embedding` |
| `x @ W` | `MatMul.naive(x, W)` / `MatMul.blocked(x, W)` |
| `torch.cat([a, b], dim=-1)` | 手工拼 float[]（见 MTP 的 forward） |

### 关键差异：没有 autograd

PyTorch 里 `loss.backward()` 就完事了。Java 里没有这一层。

本仓库的 `deepseek-train` 提供的是**优化器**（`AdamW`），不是自动求导。
梯度得你自己算好再传进去：

```java
AdamW opt = AdamW.defaults(0.1f);
opt.step("weight", params, grads);   // grads 你自己算
```

`AdamW.step` 会**原地修改** params。

---

## 3. 张量形状的写法差异

PyTorch：

```python
x = x.view(batch, seq, dim)
x = x.transpose(1, 2)
```

Java（本仓库）：

```java
Tensor x = ...;                 // 形状存在 Shape 里，不可变
x = x.reshape(batch, seq, dim);  // 返回新 Tensor
x = x.transpose2D();            // 只支持 2D
```

**`Tensor` 是不可变的**（除了 `set`），所有算子都返回新对象。
这比 PyTorch 的 in-place 语义安全，但也意味着你会多分配一些内存。

形状检查在运行时，不是编译期：

```java
public Tensor forward(Tensor x) {
    int d = x.dim(x.rank() - 1);
    if (d != in) {
        throw new IllegalArgumentException("输入维度应为 " + in + " 实际 " + d);
    }
    // ...
}
```

好处是**错误信息能直接告诉你期望值和实际值**，
比 PyTorch 那些看不懂的 shape 报错友好。

---

## 4. 逐层对照

### Embedding

```python
self.embed = nn.Embedding(vocab_size, hidden)
x = self.embed(input_ids)
```

```java
Embedding embedding = Embedding.randn(vocabSize, hiddenSize, seed);
Tensor x = embedding.forward(tokenIds);   // int[] → Tensor
```

### Linear

```python
self.o_proj = nn.Linear(hidden, hidden, bias=False)
y = self.o_proj(x)
```

```java
Linear oProj = new Linear(in, out, weight, bias);   // bias 可以传 null
Tensor y = oProj.forward(x);
```

注意权重是**扁平的 float[]**，不是嵌套数组：

```java
public float[] weight();   // 长度 = in * out，行主序
```

### RMSNorm

```python
self.input_layernorm = RMSNorm(hidden, eps=rms_norm_eps)
x = self.input_layernorm(x)
```

```java
RMSNorm inputNorm = new RMSNorm(config.hiddenSize(), config.rmsNormEps());
x = inputNorm.apply(x);
```

**注意命名冲突**：本仓库的 `RMSNorm` 是**DeepSeek 风格**（只除均方根，没有均值中心化），
和 PyTorch 的 `nn.RMSNorm` 语义一致，但**不是** `nn.LayerNorm`。
`Ops.layerNorm` 才是标准 LayerNorm。

### SwiGLU / MLP

```python
self.gate_proj = nn.Linear(hidden, inter, bias=False)
self.up_proj = nn.Linear(hidden, inter, bias=False)
self.down_proj = nn.Linear(inter, hidden, bias=False)
def forward(self, x):
    return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

```java
SwiGLU ffn = new SwiGLU(dim, interDim, seed);
Tensor y = ffn.forward(x);
```

等价手动写法（`SwiGLU.forward` 的内部）：

```java
Tensor g = ffn.gateProj().forward(x);
Tensor u = ffn.upProj().forward(x);
Tensor expected = ffn.downProj().forward(Ops.mul(Ops.silu(g), u));
```

这个等价性在测试里被断言了（`swigluMatchesManualComputation`）。

### 注意力

PyTorch 的 `nn.MultiheadAttention` 不用管——DeepSeek 用的是自定义的 MLA。
对照 `modeling_deepseek.py` 的 `DeepseekV3Attention.forward` 和本仓库的
`LatentAttention.forward`，一一对应即可。

---

## 5. 配置的对应

PyTorch 用 dataclass：

```python
@dataclass
class DeepseekV3Config:
    vocab_size: int = 129280
    hidden_size: int = 7168
    # ...
```

Java 用 Builder：

```java
Config cfg = Config.builder()
        .vocabSize(129280)
        .hiddenSize(7168)
        .build();
```

也支持直接解析 HuggingFace 风格的 config.json：

```java
Config cfg = Config.fromJson(jsonText);
```

**零依赖 JSON 解析器**是手写的，只认官方 config.json 里那些字段，
未知字段忽略，缺失字段用默认值。生产环境请直接用 Jackson 或 Gson。

---

## 6. 生成循环

PyTorch：

```python
with torch.no_grad():
    out = model.generate(input_ids, max_new_tokens=128)
```

Java（本仓库把模型和生成拆开了）：

```java
Transformer model = new Transformer(cfg, seed);
Generator gen = new Generator(model, Generator.Options.greedy());
int[] generated = gen.generate(prompt);
// 或带 EOS 提前停止
int[] generated = gen.generate(prompt, eosTokenId);
```

`Generator` 内部：
1. **prefill**：一次喂完整个 prompt
2. **decode**：每次只喂 1 个新 token，缓存自动增长
3. **采样**：temperature / top-p / top-k / 重复惩罚

```java
Generator.Options.defaults();   // temp 0.7 / top-p 0.9 / top-k 40 / 重复惩罚 1.1 / 最多 128 token
Generator.Options.greedy();     // temp 0，纯贪心
```

---

## 7. 没有 CUDA 会怎样

**全部在 CPU 上跑，float 精度。**

这意味着：

- 跑 DeepSeek-V3 全尺寸 → OOM（需要 ~45 GB 权重）
- 跑 `Config.tiny()` → 毫秒级
- 数值上和 PyTorch 有微小差异（累加顺序不同），误差量级 ~1e-6

本仓库的测试用 `assertEquals(expected, actual, EPS)`，
`EPS = 1e-4f` 就是按 float 累加误差定的。

```java
private static final float EPS = 1e-4f;
```

---

## 8. 性能现实

纯 Java + float[] + 单线程，性能大致是 PyTorch CPU 的 **1/3 ~ 1/10**，
但比 PyTorch + GPU 差两个数量级。

本仓库**不做性能优化**，它要的是可读性。几个具体取舍：

| 选择 | 理由 |
|---|---|
| `MatMul.naive` 三重循环 | 最直观，用作正确性基准 |
| `MatMul.blocked` i-k-j 顺序 | 缓存友好，数值结果与 naive 完全一致 |
| 不用 SIMD / 不用 MKL | 保持零依赖 |
| 前向不做原地优化 | 保持纯函数性质 |

如果你要性能，把 `MatMul.naive` 换成 `blocked` 就行——结果逐位相同。

---

## 9. 常见迁移问题

**Q：PyTorch 里 `nn.Parameter` 怎么在 Java 里表示？**

```java
// PyTorch
self.weight = nn.Parameter(torch.empty(out, in))

// Java
float[] weight = new float[out * in];   // 行主序
Linear linear = new Linear(in, out, weight, null);
```

**Q：怎么加载预训练权重？**

本仓库**没有实现**。`Embedding.randn` / `Linear.randn` 是随机初始化。
要做这件事，需要自己写一个 loader，把 safetensors 转成 `float[]` 塞进 `Linear`。

**Q：`Optimizer.step()` 为什么改的是我传进去的数组？**

```java
public void step(String name, float[] params, float[] grads) {
    // ...
    params[i] -= lr * (mHat / denom + weightDecay * params[i]);
}
```

因为 Java 没有 PyTorch 那种 autograd 图，参数必须原地更新。
`step(name, ...)` 里的 `name` 用来隔离不同参数组的优化状态（m / v 矩）。

**Q：为什么 `AdamW` 要「解耦」权重衰减？**

见 [phase5-train](phase5-train.md) 第 2 节。简言之：把衰减放进 `1/√v̂` 的分母里，
会让衰减强度随梯度尺度变化，这是 bug 不是 feature。

---

## 10. 建议的学习路径

1. 先跑 `examples/Example01Tensor.java` —— 熟悉本仓库的张量 API
2. 读 [01-architecture](01-architecture.md) —— 建立整体骨架
3. 读 [02-mla](02-mla.md) 和 [03-moe](03-moe.md) —— 两个核心结构
4. 读 `modules/deepseek-model/src/test/java/.../ModelTest.java`
   —— **测试比文档更能说明设计意图**
5. 读 [03-moe](03-moe.md) 的「前向必须是纯函数」那一节 —— 这是本项目最重要的纪律

---

## 11. 相关文件

- `docs/01-architecture.md` —— 整体架构
- `docs/02-mla.md` —— MLA
- `docs/03-moe.md` —— MoE
- `docs/phase4-model.md` —— 实现细节与踩坑
- `docs/phase5-train.md` —— 训练脚手架
