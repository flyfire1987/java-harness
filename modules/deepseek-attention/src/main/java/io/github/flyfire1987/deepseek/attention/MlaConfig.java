package io.github.flyfire1987.deepseek.attention;

/**
 * MLA（Multi-head Latent Attention）配置。
 *
 * <p>DeepSeek-V3 的 MLA 参数（来自官方 config.json）：</p>
 * <pre>
 *   hidden_size            = 7168
 *   num_attention_heads    = 128
 *   q_lora_rank            = 1536
 *   kv_lora_rank           = 512
 *   qk_nope_head_dim       = 128
 *   qk_rope_head_dim       = 64
 *   v_head_dim             = 128
 * </pre>
 *
 * <p>关键在于 {@code kv_lora_rank = 512} 远小于
 * {@code num_heads * (qk_nope_head_dim + v_head_dim) = 128 * 256 = 32768}。
 * KV 缓存只存 512 维潜在向量，因此显存占用降到 MHA 的约十分之一。</p>
 */
public final class MlaConfig {

    private final int dim;
    private final int nHeads;
    private final int qLoraRank;
    private final int kvLoraRank;
    private final int qkNopeHeadDim;
    private final int qkRopeHeadDim;
    private final int vHeadDim;
    private final float ropeTheta;
    private final int maxPositions;

    public MlaConfig(int dim, int nHeads, int qLoraRank, int kvLoraRank,
                     int qkNopeHeadDim, int qkRopeHeadDim, int vHeadDim,
                     float ropeTheta, int maxPositions) {
        if (qLoraRank <= 0) {
            throw new IllegalArgumentException("qLoraRank 必须为正");
        }
        if (kvLoraRank <= 0) {
            throw new IllegalArgumentException("kvLoraRank 必须为正");
        }
        this.dim = dim;
        this.nHeads = nHeads;
        this.qLoraRank = qLoraRank;
        this.kvLoraRank = kvLoraRank;
        this.qkNopeHeadDim = qkNopeHeadDim;
        this.qkRopeHeadDim = qkRopeHeadDim;
        this.vHeadDim = vHeadDim;
        this.ropeTheta = ropeTheta;
        this.maxPositions = maxPositions;
    }

    /** DeepSeek-V3 官方配置。 */
    public static MlaConfig deepseekV3() {
        return new MlaConfig(7168, 128, 1536, 512, 128, 64, 128, 10000f, 163840);
    }

    /** 小配置，用于单元测试。 */
    public static MlaConfig tiny() {
        return new MlaConfig(64, 4, 32, 16, 16, 8, 16, 10000f, 512);
    }

    public int dim() {
        return dim;
    }

    public int nHeads() {
        return nHeads;
    }

    public int qLoraRank() {
        return qLoraRank;
    }

    public int kvLoraRank() {
        return kvLoraRank;
    }

    public int qkNopeHeadDim() {
        return qkNopeHeadDim;
    }

    public int qkRopeHeadDim() {
        return qkRopeHeadDim;
    }

    public int vHeadDim() {
        return vHeadDim;
    }

    /** qk_head_dim = qk_nope_head_dim + qk_rope_head_dim。 */
    public int qkHeadDim() {
        return qkNopeHeadDim + qkRopeHeadDim;
    }

    public float ropeTheta() {
        return ropeTheta;
    }

    public int maxPositions() {
        return maxPositions;
    }

    /** 注意力缩放系数 1/sqrt(qk_head_dim)。 */
    public float scaling() {
        return (float) (1.0 / Math.sqrt(qkHeadDim()));
    }

    /** 单头 KV 缓存元素数（MHA 口径）。 */
    public int mhaCacheSizePerToken() {
        return nHeads * (qkNopeHeadDim + vHeadDim);
    }

    /** MLA 口径：只存潜在向量 + 一份 RoPE K。 */
    public int mlaCacheSizePerToken() {
        return kvLoraRank + qkRopeHeadDim;
    }

    /** KV 缓存压缩比。 */
    public float cacheCompression() {
        return (float) mhaCacheSizePerToken() / mlaCacheSizePerToken();
    }
}
