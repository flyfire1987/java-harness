package io.github.flyfire1987.deepseek.model;

import io.github.flyfire1987.deepseek.core.Embedding;
import io.github.flyfire1987.deepseek.core.Linear;
import io.github.flyfire1987.deepseek.core.RMSNorm;
import io.github.flyfire1987.deepseek.core.Shape;
import io.github.flyfire1987.deepseek.core.Tensor;

/**
 * MTP（Multi-Token Prediction）模块：DeepSeek-V3 的「深度优化」。
 *
 * <h2>MTP 是什么</h2>
 *
 * <p>普通自回归模型一次只预测一个 token，每个 token 的监督信号
 * <b>只来自下一个 token</b>（next-token prediction）。MTP 改成：</p>
 * <pre>
 *   主模型：  h_t     → 预测 t+1
 *   MTP 模块：h_t     → 预测 t+2
 * </pre>
 *
 * <p>也就是让模型<b>一次预测好几个 token</b>，每个预测位置都有独立的头。
 * DeepSeek-V3 的 {@code num_nextn_predict = 1}，即在主模型之外再接 1 个 MTP 模块，
 * 预测距离是 +2。</p>
 *
 * <h2>为什么有用</h2>
 *
 * <ol>
 *   <li><b>训练信号更密集</b>：每个位置同时提供 1 步和 2 步的监督，
 *       表征学得更「前瞻」，尤其利好 CoT（推理链）任务。</li>
 *   <li><b>推理时是投机解码的天然载体</b>：MTP 头能一次吐出 2 个候选 token，
 *       配合验证机制把接受率提高约 1.8 倍（论文数据），显著加速解码。</li>
 * </ol>
 *
 * <h2>结构</h2>
 *
 * <pre>
 *   主模型隐藏状态 h_t  →  enorm (RMSNorm)  ──┐
 *                                            ├─→ 拼接 → proj (2*dim -> dim)
 *   embedding(token t+1) →  ───────────────────┘            │
 *                                                          ↓
 *                                                  Transformer.Block
 *                                                          ↓
 *                                                lm_head → 预测 t+2
 * </pre>
 *
 * <p>官方实现里 MTP 层<b>共享主模型的 embedding 与 lm_head</b>，
 * 每个 MTP 模块有自己的 block（enorm/renorm + proj + transformer block）。
 * 本类支持传入共享的 {@link Embedding} 与 {@link Linear}（lm_head），
 * 不传时则自建一份（仅用于结构测试）。</p>
 */
public final class MultiTokenPrediction {

    private final Config config;
    private final int depth;              // 预测距离：1 = 预测 t+2
    private final Embedding embedding;
    private final RMSNorm norm;
    private final Linear proj;           // 2*dim -> dim
    private final Linear lmHead;         // dim -> vocab
    private final Transformer.Block block;

    public MultiTokenPrediction(Config config, long seed) {
        this(config, seed, config.numNextnPredict(), null, null);
    }

    /**
     * @param depth      预测距离，1 表示「再往后预测一个」（即 t → t+2）
     * @param embedding  共享的 token embedding；传 null 表示自建
     * @param lmHead     共享的输出头；传 null 表示自建
     */
    public MultiTokenPrediction(Config config, long seed, int depth,
                                Embedding embedding, Linear lmHead) {
        if (depth <= 0) {
            throw new IllegalArgumentException("MTP 深度必须为正: " + depth);
        }
        this.config = config;
        this.depth = depth;
        this.embedding = embedding != null
                ? embedding
                : Embedding.randn(config.vocabSize(), config.hiddenSize(), seed);
        this.norm = new RMSNorm(config.hiddenSize(), config.rmsNormEps());
        this.proj = Linear.randn(config.hiddenSize() * 2, config.hiddenSize(), seed * 17L + 3L);
        this.block = new Transformer.Block(config, seed * 131L + 7L);
        this.lmHead = lmHead != null
                ? lmHead
                : Linear.randn(config.hiddenSize(), config.vocabSize(), seed * 31L + 11L);
    }

    public int depth() {
        return depth;
    }

    /**
     * MTP 前向。
     *
     * @param hiddenState 主模型在位置 t 的隐藏状态，形状 (T, dim)
     * @param nextToken   位置 t+1 的 token id，长度 T
     * @return logits，形状 (T, vocabSize)，预测的是 t+2
     */
    public Tensor forward(Tensor hiddenState, int[] nextToken) {
        int dim = config.hiddenSize();
        if (hiddenState.rank() != 2 || hiddenState.dim(1) != dim) {
            throw new IllegalArgumentException(
                    "隐藏状态形状应为 (T, " + dim + ") 实际 " + hiddenState.shape());
        }
        int rows = hiddenState.dim(0);
        if (nextToken.length != rows) {
            throw new IllegalArgumentException(
                    "token 数量应与隐藏状态行数一致: " + nextToken.length + " vs " + rows);
        }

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

    public Linear proj() {
        return proj;
    }

    public Transformer.Block block() {
        return block;
    }

    public Embedding embedding() {
        return embedding;
    }

    public Linear lmHead() {
        return lmHead;
    }
}
