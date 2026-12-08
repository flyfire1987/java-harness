package io.github.flyfire1987.deepseek.model;

import io.github.flyfire1987.deepseek.attention.LatentAttention;
import io.github.flyfire1987.deepseek.attention.MlaCache;
import io.github.flyfire1987.deepseek.core.Ops;
import io.github.flyfire1987.deepseek.core.RMSNorm;
import io.github.flyfire1987.deepseek.core.Tensor;
import io.github.flyfire1987.deepseek.moe.MoE;
import io.github.flyfire1987.deepseek.moe.SwiGLU;

/**
 * 解码器层（DecoderLayer）：DeepSeek-V3 的一个 Transformer block。
 *
 * <p>结构与官方 {@code DeepseekV2DecoderLayer} 完全一致：</p>
 * <pre>
 *   x
 *   ├──→ input_layernorm (RMSNorm)
 *   │      └──→ self_attn (MLA)
 *   │             └──→ + x                ← 残差
 *   ├──→ post_attention_layernorm (RMSNorm)
 *   │      └──→ mlp (MoE 或 稠密 SwiGLU)
 *   │             └──→ + 残差
 *   └──→ out
 * </pre>
 *
 * <p><b>Pre-norm 结构</b>：DeepSeek 与 LLaMA 一样采用 Pre-norm——
 * 先归一化再进子层，残差流本身始终是「干净」的原始激活。
 * 这也是为什么归一化层没有可学习参数之外的东西。</p>
 *
 * <p><b>MoE 层 vs 稠密层</b>：V3 的前 {@code first_k_dense_replace} 层用稠密 FFN，
 * 其余层用 MoE。每一层自己带一套 {@link MlaCache}。</p>
 */
public final class DecoderLayer {

    private final Config config;
    private final int layerIndex;
    private final boolean moeLayer;

    private final RMSNorm inputNorm;
    private final LatentAttention attention;
    private final RMSNorm postAttentionNorm;
    private final MoE moe;
    private final SwiGLU denseFfn;

    public DecoderLayer(Config config, int layerIndex, long seed) {
        this(config, layerIndex, seed, config.usesMoeAt(layerIndex));
    }

    public DecoderLayer(Config config, int layerIndex, long seed, boolean moeLayer) {
        this.config = config;
        this.layerIndex = layerIndex;
        this.moeLayer = moeLayer;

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
     * 前向传播。
     *
     * @param x        输入，形状 (T, hiddenSize)
     * @param startPos 序列起始位置（RoPE 用）
     * @param cache    本层的 KV 缓存；传 null 表示全量计算（训练模式）
     * @return 输出，形状 (T, hiddenSize)
     */
    public Tensor forward(Tensor x, int startPos, MlaCache cache) {
        // ---- 注意力子层 ----
        Tensor h = inputNorm.apply(x);
        h = attention.forward(h, startPos, cache);
        x = Ops.add(x, h);

        // ---- FFN 子层 ----
        Tensor f = postAttentionNorm.apply(x);
        // 推理不做负载均衡更新：均衡偏置只在训练里调整，
        // 前向保持纯函数性质（同样输入必得同样输出，增量解码才等于全量解码）
        f = moeLayer ? moe.forward(f, false) : denseFfn.forward(f);
        x = Ops.add(x, f);

        return x;
    }

    public Config config() {
        return config;
    }

    public int layerIndex() {
        return layerIndex;
    }

    /** 本层是否使用 MoE（false = 稠密 FFN）。 */
    public boolean isMoeLayer() {
        return moeLayer;
    }

    public LatentAttention attention() {
        return attention;
    }

    /** MoE 层才非空。 */
    public MoE moe() {
        return moe;
    }

    /** 稠密层才非空。 */
    public SwiGLU denseFfn() {
        return denseFfn;
    }
}
