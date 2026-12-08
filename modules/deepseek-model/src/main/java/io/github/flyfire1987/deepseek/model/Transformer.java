package io.github.flyfire1987.deepseek.model;

import io.github.flyfire1987.deepseek.attention.LatentAttention;
import io.github.flyfire1987.deepseek.attention.MlaCache;
import io.github.flyfire1987.deepseek.core.Embedding;
import io.github.flyfire1987.deepseek.core.Linear;
import io.github.flyfire1987.deepseek.core.Ops;
import io.github.flyfire1987.deepseek.core.RMSNorm;
import io.github.flyfire1987.deepseek.core.Tensor;
import io.github.flyfire1987.deepseek.moe.MoE;
import io.github.flyfire1987.deepseek.moe.SwiGLU;

import java.util.ArrayList;
import java.util.List;

/**
 * 完整的解码器（Transformer）：embedding + N 层 decoder + final norm + lm_head。
 *
 * <pre>
 *   token ids
 *      │
 *      ├──→ Embedding            → (T, hiddenSize)
 *      ├──→ DecoderLayer × N     → 残差流
 *      ├──→ final RMSNorm
 *      └──→ lm_head (Linear)     → (T, vocabSize) logits
 * </pre>
 *
 * <p><b>与官方实现的对应关系</b>：</p>
 * <table border="1">
 *   <caption>对照表</caption>
 *   <tr><th>PyTorch</th><th>Java</th></tr>
 *   <tr><td>{@code DeepseekV3Model}</td><td>{@link Transformer}</td></tr>
 *   <tr><td>{@code DeepseekV2DecoderLayer}</td><td>{@link DecoderLayer}</td></tr>
 *   <tr><td>{@code DeepseekV3MTPLayer}</td><td>{@link MultiTokenPrediction}</td></tr>
 *   <tr><td>{@code LlamaForCausalLM}</td><td>{@link Transformer} + {@link Generator}</td></tr>
 * </table>
 *
 * <p><b>位置编码</b>：DeepSeek-V3 用 RoPE，<b>没有</b>绝对位置 embedding，
 * 所以这里只有 token embedding，位置信息在注意力层注入。</p>
 *
 * <p><b>增量推理</b>：每层一个 {@link MlaCache}，
 * {@link #forward(int[], int, List)} 一次只喂一个 token，缓存会随调用自动增长。</p>
 */
public final class Transformer {

    private final Config config;
    private final Embedding embedding;
    private final DecoderLayer[] layers;
    private final RMSNorm finalNorm;
    private Linear lmHead;

    public Transformer(Config config, long seed) {
        this.config = config;
        this.embedding = Embedding.randn(config.vocabSize(), config.hiddenSize(), seed);
        this.layers = new DecoderLayer[config.numHiddenLayers()];
        for (int i = 0; i < layers.length; i++) {
            layers[i] = new DecoderLayer(config, i, seed * 1000003L + i * 8191L);
        }
        this.finalNorm = new RMSNorm(config.hiddenSize(), config.rmsNormEps());
        this.lmHead = Linear.randn(config.hiddenSize(), config.vocabSize(), seed * 31L + 5L);
    }

    public Config config() {
        return config;
    }

    public int numLayers() {
        return layers.length;
    }

    public DecoderLayer layer(int i) {
        return layers[i];
    }

    public Embedding embedding() {
        return embedding;
    }

    public Linear lmHead() {
        return lmHead;
    }

    /** 替换输出头（测试用：构造可控 logits 以验证 EOS 停止等行为）。 */
    void overrideLmHead(Linear lmHead) {
        this.lmHead = lmHead;
    }

    /** 为增量推理新建一组每层的缓存。 */
    public List<MlaCache> newCaches() {
        List<MlaCache> caches = new ArrayList<>(layers.length);
        for (int i = 0; i < layers.length; i++) {
            caches.add(new MlaCache(config.kvLoraRank(), config.qkRopeHeadDim()));
        }
        return caches;
    }

    /**
     * 全量前向（训练 / 一次性推理）。
     *
     * @param tokenIds 输入 token
     * @return logits，形状 (T, vocabSize)
     */
    public Tensor forward(int[] tokenIds) {
        Tensor x = embedding.forward(tokenIds);
        int pos = 0;
        for (DecoderLayer layer : layers) {
            x = layer.forward(x, pos, null);
        }
        x = finalNorm.apply(x);
        return lmHead.forward(x);
    }

    /**
     * 带缓存的前向：可一次喂多个 token（prefill），也可一次喂一个（decode）。
     *
     * @param tokenIds  本次输入的 token
     * @param startPos  这些 token 的起始绝对位置
     * @param caches    每层一个缓存（由 {@link #newCaches()} 创建）
     * @return logits，形状 (T, vocabSize)
     */
    public Tensor forward(int[] tokenIds, int startPos, List<MlaCache> caches) {
        if (caches.size() != layers.length) {
            throw new IllegalArgumentException(
                    "缓存数量应为 " + layers.length + " 实际 " + caches.size());
        }
        Tensor x = embedding.forward(tokenIds);
        for (int i = 0; i < layers.length; i++) {
            x = layers[i].forward(x, startPos, caches.get(i));
        }
        x = finalNorm.apply(x);
        return lmHead.forward(x);
    }

    /**
     * 取最后一行的 logits（自回归生成时用）。
     *
     * @param logits 形状 (T, vocabSize)
     * @return 长度 vocabSize 的一维数组
     */
    public static float[] lastLogits(Tensor logits) {
        int vocab = logits.dim(1);
        float[] r = new float[vocab];
        System.arraycopy(logits.data(), (logits.dim(0) - 1) * vocab, r, 0, vocab);
        return r;
    }

    /** 隐藏状态（不过 lm_head），MTP 模块需要它。 */
    public Tensor hiddenStates(int[] tokenIds, int startPos, List<MlaCache> caches) {
        Tensor x = embedding.forward(tokenIds);
        for (int i = 0; i < layers.length; i++) {
            x = layers[i].forward(x, startPos, caches.get(i));
        }
        return finalNorm.apply(x);
    }

    /** 隐藏状态（无缓存）。 */
    public Tensor hiddenStates(int[] tokenIds) {
        Tensor x = embedding.forward(tokenIds);
        int pos = 0;
        for (DecoderLayer layer : layers) {
            x = layer.forward(x, pos, null);
        }
        return finalNorm.apply(x);
    }

    public int vocabSize() {
        return config.vocabSize();
    }

    @Override
    public String toString() {
        return "Transformer(layers=" + layers.length + ", hidden=" + config.hiddenSize()
                + ", vocab=" + config.vocabSize() + ")";
    }

    /**
     * 独立的一层 block：MTP 模块用的「额外的 Transformer 层」。
     *
     * <p>官方 {@code DeepseekV3MTPLayer} 里，每个 MTP 模块包含：</p>
     * <pre>
     *   enorm(hidden) → proj → renorm → [enorm → attention → residual]
     *                                     → [norm → MoE → residual]
     * </pre>
     *
     * <p>这里把它简化成一个自洽的 block（norm → attention → 残差 → norm → FFN → 残差），
     * 与 {@link DecoderLayer} 同构，但权重独立、层数由 MTP 决定。</p>
     */
    public static final class Block {

        private final RMSNorm inputNorm;
        private final LatentAttention attention;
        private final RMSNorm postAttentionNorm;
        private final MoE moe;
        private final SwiGLU denseFfn;

        public Block(Config config, long seed) {
            this(config, seed, false);
        }

        public Block(Config config, long seed, boolean moeLayer) {
            this.inputNorm = new RMSNorm(config.hiddenSize(), config.rmsNormEps());
            this.attention = new LatentAttention(config.mlaConfig(), seed * 131L + 17L);
            this.postAttentionNorm = new RMSNorm(config.hiddenSize(), config.rmsNormEps());
            if (moeLayer) {
                this.moe = new MoE(config.moeConfig(), seed * 7919L + 29L);
                this.denseFfn = null;
            } else {
                this.moe = null;
                this.denseFfn = new SwiGLU(config.hiddenSize(), config.intermediateSize(),
                        seed * 104729L + 31L);
            }
        }

        /**
         * 前向。
         *
         * @param x        输入 (T, hiddenSize)
         * @param startPos 起始位置
         * @param cache    KV 缓存（可为 null）
         * @return 输出 (T, hiddenSize)
         */
        public Tensor forward(Tensor x, int startPos, MlaCache cache) {
            Tensor h = inputNorm.apply(x);
            h = attention.forward(h, startPos, cache);
            x = Ops.add(x, h);

            Tensor f = postAttentionNorm.apply(x);
            f = moe != null ? moe.forward(f) : denseFfn.forward(f);
            return Ops.add(x, f);
        }
    }
}
