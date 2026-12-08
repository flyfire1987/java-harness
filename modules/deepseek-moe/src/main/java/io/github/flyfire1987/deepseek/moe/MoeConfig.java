package io.github.flyfire1987.deepseek.moe;

/**
 * MoE 配置：只存超参数，<b>不分配任何权重</b>。
 *
 * <p>DeepSeek-V3 的 MoE 官方参数（来自 config.json）：</p>
 * <pre>
 *   hidden_size                    = 7168
 *   moe_intermediate_size          = 2048
 *   n_routed_experts               = 256
 *   n_shared_experts               = 1
 *   num_experts_per_tok            = 8
 *   first_k_dense_replace          = 1
 *   moe_layer_freq                 = 1
 * </pre>
 *
 * <p>注意 {@code moe_intermediate_size = 2048} 远小于稠密 FFN 的
 * {@code 7168 * 2.875 ≈ 20572}——这就是「细粒度专家」：专家多、每个小。</p>
 *
 * <p><b>为什么要单独一个配置类</b>：{@link MoE} 一旦构造就会分配全部专家权重。
 * V3 规模是 256 专家 × 3 投影 × 7168 × 2048 ≈ 4400 万参数/专家组，
 * 光 routed 专家就是 45 GB 级别。测试想「验证 V3 配置对不对」时
 * 绝不能真去实例化，所以这里把配置和权重彻底分开。</p>
 */
public final class MoeConfig {

    private final int dim;
    private final int nExperts;
    private final int interDim;
    private final int topK;
    private final int nShared;
    private final int firstKDenseReplace;
    private final int layerFreq;
    private final float updateRate;

    public MoeConfig(int dim, int nExperts, int interDim, int topK, int nShared,
                     int firstKDenseReplace, int layerFreq, float updateRate) {
        if (dim <= 0) {
            throw new IllegalArgumentException("dim 必须为正");
        }
        if (nExperts <= 0) {
            throw new IllegalArgumentException("专家数必须为正");
        }
        if (topK <= 0 || topK > nExperts) {
            throw new IllegalArgumentException(
                    "topK 应在 1.." + nExperts + " 之间，实际 " + topK);
        }
        if (nShared < 0) {
            throw new IllegalArgumentException("共享专家数不能为负");
        }
        if (interDim <= 0) {
            throw new IllegalArgumentException("专家中间维度必须为正");
        }
        this.dim = dim;
        this.nExperts = nExperts;
        this.interDim = interDim;
        this.topK = topK;
        this.nShared = nShared;
        this.firstKDenseReplace = firstKDenseReplace;
        this.layerFreq = layerFreq;
        this.updateRate = updateRate;
    }

    /** DeepSeek-V3 官方配置（只存参数，不分配权重）。 */
    public static MoeConfig deepseekV3() {
        return new MoeConfig(7168, 256, 2048, 8, 1, 1, 1, 0.001f);
    }

    /** 小配置，用于单元测试。 */
    public static MoeConfig tiny() {
        return new MoeConfig(32, 8, 16, 2, 1, 0, 1, 0.001f);
    }

    public int dim() {
        return dim;
    }

    public int nExperts() {
        return nExperts;
    }

    /** 单个路由专家的中间维度。 */
    public int interDim() {
        return interDim;
    }

    public int topK() {
        return topK;
    }

    public int nShared() {
        return nShared;
    }

    /** 前 N 层用稠密 FFN 而不是 MoE。 */
    public int firstKDenseReplace() {
        return firstKDenseReplace;
    }

    /** 每隔几层用一个 MoE 层。 */
    public int layerFreq() {
        return layerFreq;
    }

    public float updateRate() {
        return updateRate;
    }

    /**
     * 共享专家的中间维度。
     *
     * <p>DeepSeek-V3 的共享专家总参数量与一个路由专家相当，
     * 所以共享专家的中间维度 = {@code moe_intermediate_size × n_shared_experts}。</p>
     */
    public int sharedInterDim() {
        return interDim * Math.max(1, nShared);
    }

    /** 估算总参数量（用于文档与内存预检）。 */
    public long routedParams() {
        // 每个专家 3 个投影：gate + up + down
        long perExpert = 3L * dim * interDim;
        return perExpert * nExperts;
    }

    public long sharedParams() {
        if (nShared == 0) {
            return 0L;
        }
        return 3L * dim * sharedInterDim();
    }

    /** 门控参数（路由矩阵）大小。 */
    public long gateParams() {
        return (long) nExperts * dim;
    }

    /** 每 token 实际激活的专家数（含共享专家）。 */
    public int activeExpertsPerToken() {
        return topK + nShared;
    }
}
