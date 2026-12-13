# DeepSeek-V3 Java 复刻 · 执行计划

> 本文件是**断点续跑的唯一事实来源**。每次续跑先读本文件的「进度状态」，从 `NEXT` 指针继续。
> 每次完成一个 Phase，立即更新「进度状态」并 `git commit`。

- 仓库：`/root/.openclaw/workspace/java-harness`
- 远端：`https://github.com/flyfire1987/java-harness.git`
- 许可证：MIT
- 目标读者：Java 工程师，想读懂 DeepSeek-V3 架构但不想读 Python/PyTorch

---

## 设计原则

1. **零第三方运行时依赖**（core/attention/moe/model 全部只依赖 JDK 17）。测试用 JUnit 5。
2. **纯 Java 实现数学**。张量是 `float[]`，形状显式传递，不用自动微分引擎。
3. **每个类都能独立跑测试**。不追求端到端训练，追求**架构忠实 + 可读**。
4. **文档与代码同源**。每个 Phase 产出一篇 `docs/` 笔记，中文。
5. **单次提交只做一个 Phase**，保持历史干净、可回滚。

---

## Phase 顺序（严格按此顺序，不得跳序）

### Phase 0 · 骨架与规范 ✅ 已完成
- [x] 多模块 Maven 骨架（parent + 6 modules）
- [x] `pom.xml` 钉 `maven-compiler-plugin 3.13.0` + `release 17` + `surefire 3.5.2`
- [x] 目录：`modules/` `docs/` `scripts/`
- [x] 保留原 agent-harness 代码

### Phase 1 · deepseek-core：张量与基础算子
目标：把「矩阵乘法」这件事在 Java 里做对、做快、可测。
- `Tensor.java` — float[] 扁平存储 + shape + stride，view/reshape/transpose/slice
- `Shape.java` — 形状校验、广播规则
- `MatMul.java` — 分块 GEMM（cache-friendly i-k-j 顺序），支持 float/double
- `Ops.java` — add/sub/mul/div/neg/abs/sqrt/rsqrt/exp/log/sigmoid/tanh/relu/gelu(silu)/softmax
- `Layernorm.java` / `RMSNorm.java` — 均值方差归一化
- `Embedding.java` — token embedding + 位置 embedding
- `RotaryEmbedding.java` — RoPE（预计算 cos/sin 表，支持 `position_interleaved`）
- `Linear.java` — 线性层（含 bias 可选）
- `Cache.java` — KV cache 容器
- 测试：形状广播、RoPE 旋转不变量、softmax 和为 1、GEMM 与朴素实现一致

### Phase 2 · deepseek-attention：MLA（多头潜在注意力）
DeepSeek-V3 的核心创新，**整个项目的重点**。
- `LatentAttention.java` — MLA 主结构
- 关键部件：
  - `qLo`/`qRope` 分离（**decoupled RoPE**）：`q = W_q` → `qLo`(压缩潜在) + `qRope`(RoPE 专用)
  - `kvDown` → `kv`(潜在缓存) + `kRope`；**只缓存 latent + rope_k，缓存量降 ~90%**
  - `kvUp` 上投影还原 per-head 的 K/V
  - **Absorb 技巧**：推理时把 `kvUp` 融进 `qLo`/`o_proj`，省掉上投影
- `AttentionMask.java` — 因果 mask + padding mask
- `InferenceCache.java` — 增量推理 KV cache
- 测试：因果性（改未来 token 不影响过去输出）、RoPE 解耦正确性、cache 增量与全量结果一致

### Phase 3 · deepseek-moe：细粒度 MoE
- `Expert.java` — 单专家（SwiGLU FFN）
- `MoE.java` — 路由 + top-k 专家 + shared expert
- `Router.java` — 门控打分 + top-k 选择
- `LoadBalancer.java` — **auxiliary-loss-free** 均衡（DeepSeek-V3 的关键技巧）
  - `bias` 向量按专家负载动态调整，不加 aux loss 也能均衡
- `SwiGLU.java` — SwiGLU 前馈
- 测试：路由确定性、负载均衡收敛、shared expert 恒定参与

### Phase 4 · deepseek-model：完整解码器 ✅ 已完成
- `DecoderLayer.java` — attention + MoE/FFN + 残差 + RMSNorm
- `Transformer.java` — embedding + N 层 + final norm
- `Config.java` — DeepSeek-V3 超参（从 HF `config.json` 对齐）
- `MultiTokenPrediction.java` — **MTP 模块**（V3 的深度优化）
- `Generator.java` — 自回归生成循环，支持 temperature/top-p/top-k/repetition penalty
- `Tokenizer.java` — BPE（最小可用实现）
- 测试：层数可堆叠、生成确定性（同 seed 同输出）、config 解析

### Phase 5 · deepseek-train：训练脚手架 ✅ 已完成
- `AdamW.java` — 解耦权重衰减
- `AuxLossFreeBalancer` 复用 Phase 3
- `GRPO.java` — DeepSeek-R1 的强化学习（组相对策略优化）
- `SFTData.java` — 监督微调数据接口
- `Schedule.java` — 学习率 warmup + cosine 衰减
- 测试：AdamW 收敛、LR schedule 形状、GRPO 优势归一化

### Phase 6 · 文档与示例
- `README.md` — 项目首页（架构图 + 快速开始 + 模块索引 + 学习路径）
- `docs/01-architecture.md` — 整体架构 + 与 PyTorch 实现的对照
- `docs/02-mla.md` — MLA 详解（含公式与图）
- `docs/03-moe.md` — MoE 与无辅助损失均衡
- `docs/04-mtp.md` — MTP
- `docs/05-grpo.md` — GRPO
- `docs/06-from-pytorch.md` — **给 Java 工程师的迁移指南**（重点）
- `docs/07-harness.md` — agent harness 手册（原 README 迁入）
- `examples/` — 可直接 `java` 跑的小例子

### Phase 7 · 工程化
- `.github/workflows/ci.yml` — JDK 17 矩阵 + `mvn -B verify`
- `.github/ISSUE_TEMPLATE/` `CONTRIBUTING.md` `LICENSE` `CODE_OF_CONDUCT.md`
- `scripts/verify.sh` — 一键全量验证

### Phase 8 · 门户与发布 ✅ 已完成
- `english-quiz/templates/portal.html` 「学习」tab 新增「DeepSeek Java」卡片 → 跳 GitHub 仓库
- 重启 english-quiz，浏览器验收（桌面 + 390px 移动端无溢出）→ 18/18 通过
- 推送 GitHub，远端 SHA 与本地逐字节核对 → blob `95e0c0e9` 一致
- `memory/` 写归档

---

## 进度状态（续跑看这里）

| 项 | 值 |
|---|---|
| **NEXT** | `DONE` |
| **当前 commit** | 见 git log（Phase 8 已完成） |
| **已完成 Phase** | Phase 0, 1, 2, 3, 4, 5, 6, 7, 8 |
| **阻塞** | 无 |
| **GitHub** | https://github.com/flyfire1987/java-harness |
| **推送通道** | `git push` 在本机会超时挂起，**必须用** `python3 scripts/push_via_api.py` |
| **测试现状** | core 26 + attention 14 + moe 24 + model 31 + train 27 + harness 11 = **133 全绿** |

### 已完成里程碑

- **Phase 8** — 门户与发布：门户「学习」tab 的「DeepSeek Java」卡片（`english-quiz` 私有仓库，远端 `main` = `4776f3ab`，`templates/portal.html` blob = `95e0c0e9`）→ 跳转 `https://github.com/flyfire1987/java-harness`。桌面（1280×900）与移动端（390×844）浏览器验收 **18/18 全通过**（卡片存在、href 正确、标题/描述正确、无横向溢出、无 JS 错误）。`memory/` 已写归档。

- **Phase 6** — 文档与示例：8 篇文档（`README.md` + `docs/01`~`docs/07`）+ 6 个可运行 example（`examples/Example01`~`06`）。原 `README.md`（agent harness 手册）整体迁入 `docs/07-harness.md`，并同步了模块化后的路径
- **Phase 7** — 工程化：`.github/workflows/ci.yml`（JDK 17/21 矩阵 + 零依赖 job）+ `LICENSE`(MIT) + `CONTRIBUTING.md` + `CODE_OF_CONDUCT.md` + Issue/PR 模板 + `scripts/verify.sh`（一键全量验证，含零第三方依赖静态检查）

- **Phase 1** — deepseek-core：`Tensor` / `Shape` / `MatMul`(朴素+分块+批量) / `Ops`(广播+softmax+layernorm+silu+gelu) / `RMSNorm` / `RotaryEmbedding` / `Linear` / `Embedding` / `KvCache`
- **Phase 2** — deepseek-attention：`MlaConfig`（对齐官方 config.json）/ `MlaCache`（只存 latent+ropeK）/ `LatentAttention`（decoupled RoPE、因果 mask、增量推理、Absorb 模式）
- 关键验证：**因果性**（改未来 token 不影响过去输出）、**增量缓存 == 全量计算**、**MLA 缓存 576 vs MHA 32768（约 57 倍压缩）**
- **Phase 3** — deepseek-moe：`MoeConfig`（V3 官方超参，零分配）/ `SwiGLU` / `Expert` / `Router`（点积门控 + softmax + top-k）/ `LoadBalancer`（无辅助损失均衡）/ `MoE`（路由 + 加权 + 共享专家）
- Phase 3 关键验证：**bias 只影响「选谁」不影响「权重多少」**（不改模型数值行为）、**均衡偏置多轮收敛**、**每 token 恰好激活 k 个专家**、**共享专家恒定参与**
- **Phase 4** — deepseek-model：`Config`（对齐官方 config.json + 自带零依赖 JSON 解析器）/ `DecoderLayer`（pre-norm 残差）/ `Transformer`（embedding + N 层 + final norm + lm_head）/ `MultiTokenPrediction`（MTP 两步预测）/ `Generator`（temperature/top-p/top-k/repetition penalty）/ `Tokenizer`（byte-level BPE）
- Phase 4 关键验证：**前向是纯函数**（同输入两次前向 logits 完全一致）、**增量解码 == 全量解码**（逐位置一致）、**生成确定性**（同 seed 同输出）、**config 解析**（官方字段全对）、**分词器 encode/decode 往返**
- 顺手修掉的真实 bug：`sliceHeads` 漏了头内偏移；`Tensor.ones/of` 缺重载；模块 pom 依赖被模板函数吞掉
- Phase 4 抓到的真 bug：**MoE 前向偷偷更新均衡偏置**（导致贪心解码不确定 + 增量≠全量，已拆成 `forward(x, updateBias)`）；**BPE 合并顺序错了**（应为 rank 最小优先，不是最靠左）；**合并 token 解不回原文**（需沿合并规则递归展开字节）；**BPE 训练没在语料上应用合并**（永远学不到多字节 token）
- **Phase 5** — deepseek-train：`AdamW`（解耦权重衰减，衰减不进 `1/√v̂`）/ `Schedule`（warmup + cosine）/ `GRPO`（组内优势归一化 + PPO clipped surrogate + k3 KL 估计）/ `SFTData`（多轮对话展平 + loss mask，只在 assistant 段计损失）/ `AuxLossFreeBalancer`（训练侧均衡偏置更新）
- Phase 5 关键验证：**AdamW 在二次目标上收敛**、**解耦衰减与梯度尺度无关**（零梯度下按固定比例收缩）、**偏差修正后第一步 ≈ lr·sign(g)**、**LR 曲线 warmup 线性升 + 之后单调降到 lrMin**、**GRPO 优势零均值单位方差**（奖励全相同时全 0 → 无梯度信号）、**clipFraction 正确**、**KL 用 k3 且是组内平均**、**SFT 掩码只覆盖 assistant + EOS**、**均衡偏置只影响「选谁」不影响「权重多少」**

### 踩坑记录

- **git push 通道在本机不可用**（`github.com` 的 git 协议会超时挂起），只有 `api.github.com` 的 HTTPS 稳定 → 已封装为 `scripts/push_via_api.py`（并发建 blob + 逐字节校验）
- **空仓库不能用 Git Data API**（返回 409 Git Repository is empty），必须先用 Contents API 写一个文件把仓库点亮
- **模块 pom 的依赖别用模板函数生成**——参数会被静默吞掉，编译期才发现
- **`pkill -f` / `pgrep -f` 会匹配到执行命令的 shell 自身**，导致自杀式 SIGTERM → 一律用精确 PID
- **API 推送产生的 commit SHA 与本地 git commit SHA 不同**（API 自己创建 commit 对象）→ 两边历史会分叉，这是正常的；判断同步状态要看**远端 tree 的 blob SHA**，不是 commit SHA
- **全量重推大仓库会被 GitHub 边缘节点拒**（HTTP 400 Bad request 返 HTML 而非 JSON）→ push 脚本必须走增量模式，先比对远端 tree 的 blob SHA 只推变更文件（english-quiz 有 442 文件 + 4.2MB 词库，全量必挂）
- **配置类绝不能分配权重**——`MoE.deepseekV3()` 会 new 出 256 专家 × 3 投影 × 7168 × 2048 ≈ **45 GB**，surefire 直接报 `Java heap space`。必须像 `MlaConfig` 那样把超参独立成零分配的 `MoeConfig`，测试只校验配置、绝不实例化权重
- **测试里的 `Tensor.get(i)` 对 2 维张量必须给满维度索引**（`get(row, col)`），只给一个索引会抛「索引维度不匹配」→ 比较元素统一用 `data()[i]`
- **前向绝不能偷偷改状态**——MoE 的均衡偏置若在前向里更新，模型就不是纯函数：贪心解码会不确定（两次同输入输出不同），**增量解码也不再等于全量解码**（增量路径前向次数更多、偏置被更新更多次）。均衡偏置的更新必须放在**训练循环**里，推理路径用 `forward(x, false)`
- **标准 BPE 的合并顺序是「rank 最小优先」**——不是「最靠左的可合并对」。rank 来自 tokenizer.json 的 merges 数组顺序
- **合并出来的 token 要沿合并规则递归展开回字节**才能解码，否则 encode/decode 不可逆
- **BPE 训练必须在语料上应用合并**——只统计不应用，第二轮统计的还是原始字节对，永远学不到多字节 token
- **均衡收敛类测试不能用随机输入**——`sum(x)` 符号随机翻转会让「专家优势方向」随机变，多轮负载正负相抵，看起来像 bias 不收敛（是测试设计问题不是实现问题）→ 用 `Tensor.ones()` 固定符号
- **`Tensor.of(float[], dims)` 不复制底层数组**——它只包一层。想对比「Tensor 版 vs 数组版」时两边共用同一块内存，第二次 `step` 改的就是同一份数据，断言失去意义 → 测试里各给一份数组
- **cosine LR 曲线的「终点」语义要对齐 HF**——HF 的 `get_cosine_schedule_with_warmup` 覆盖 `step 0..N-1`，**精确的 `lr_min` 在 `step == N` 才取到**；写 `assertEquals(lrMin, curve[N-1])` 会差一点点
- **GRPO 的 KL 是组内平均不是单条值**——测试里最容易把期望写成「单条 KL」
- **标准差用总体标准差**（除以 G 而不是 G−1）——整组是一个样本，不是在估计更大总体的方差；全部奖励相同时用 `(std + eps)` 避免 0/0

### 续跑流程
1. 读本文件「进度状态」→ 拿到 `NEXT`
2. `cd /root/.openclaw/workspace/java-harness && git status && git log --oneline -3`
3. 实现 `NEXT` 指定的 Phase
4. `mvn -B verify` 必须全绿
5. 更新本文件「进度状态」→ `NEXT` 前进一格
6. `git commit` + `git push`
7. 更新门户入口（如 Phase 8 已做则跳过）

### 额度耗尽处理
- 触发特征：模型调用返回 quota / rate limit 错误
- 动作：**立即停止**，把 `NEXT` 和当前进度写进本文件，`git commit`（不 push 也行，但尽量 push）
- 不做任何猜测性提交，不留半成品
- 续跑由人工发起（本仓库**不再挂任何自动续跑定时任务**）

### 定时任务约束
- 本仓库**没有**自动续跑定时任务（原 `deepseek-java-continue` 已按用户要求删除，不得重建）
- 判定：读本文件「进度状态」，若 `NEXT` 为 `DONE` 则不做事
