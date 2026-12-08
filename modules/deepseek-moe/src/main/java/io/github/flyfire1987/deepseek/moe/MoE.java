package io.github.flyfire1987.deepseek.moe;

import io.github.flyfire1987.deepseek.core.Shape;
import io.github.flyfire1987.deepseek.core.Tensor;

/**
 * 细粒度混合专家层（Mixture-of-Experts）。
 *
 * <p>DeepSeek-V3 的 MoE 层结构：</p>
 * <pre>
 *   输入 x
 *     │
 *     ├─→ Router ──→ top-k 专家（每 token 选 8 个）
 *     │                 │
 *     │                 ├─→ Expert[0] → 加权求和
 *     │                 ├─→ Expert[1] → 加权求和
 *     │                 └─→ ...
 *     │
 *     └─→ SharedExpert（共享专家，**每个 token 都过**）
 *                        │
 *                        ↓
 *              out = Σᵢ wᵢ·Expertᵢ(x) + SharedExpert(x)
 * </pre>
 *
 * <p><b>为什么要有 shared expert</b>：路由专家各管一摊，总有一些「通用知识」
 * 谁都不擅长。共享专家始终参与，兜住这部分，避免它被稀释到某个专家上。
 * DeepSeek-V3 配置：{@code n_routed_experts = 256}，
 * {@code n_shared_experts = 1}，{@code num_experts_per_tok = 8}。</p>
 *
 * <p><b>计算量</b>：每 token 只激活 k+1 = 9 个专家（共 257 个），
 * 所以参数量可以做到 671B，而每 token 的计算量只相当于约 37B 的稠密模型。</p>
 *
 * <p><b>负载均衡</b>：见 {@link LoadBalancer}。均衡偏置只影响「选谁」，
 * 不影响「权重是多少」，因此不改变模型的数值行为。</p>
 *
 * <p><b>内存提醒</b>：构造 V3 规模的 MoE 会分配约 45 GB 权重。
 * 只想校验配置请用 {@link MoeConfig#deepseekV3()}。</p>
 */
public final class MoE {

    private final MoeConfig config;
    private final int dim;
    private final int nExperts;
    private final int topK;
    private final Router router;
    private final Expert[] experts;
    private final Expert sharedExpert;
    private final LoadBalancer balancer;
    private int[] lastLoad;

    public MoE(MoeConfig config, long seed) {
        this.config = config;
        this.dim = config.dim();
        this.nExperts = config.nExperts();
        this.topK = config.topK();
        this.router = Router.randn(nExperts, dim, seed * 17L + 3L);

        this.experts = new Expert[nExperts];
        for (int e = 0; e < nExperts; e++) {
            this.experts[e] = new Expert(dim, config.interDim(), seed * 1009L + e * 7919L);
        }

        if (config.nShared() > 0) {
            this.sharedExpert = new Expert(dim, config.sharedInterDim(),
                    seed * 65537L + 104729L);
        } else {
            this.sharedExpert = null;
        }

        this.balancer = new LoadBalancer(nExperts, config.updateRate());
    }

    public MoE(int dim, int nExperts, int interDim, int topK, int nShared, long seed) {
        this(new MoeConfig(dim, nExperts, interDim, topK, nShared, 0, 1, 0.001f), seed);
    }

    /** 小配置，用于单元测试。 */
    public static MoE tiny(long seed) {
        return new MoE(MoeConfig.tiny(), seed);
    }

    /**
     * DeepSeek-V3 规模的 MoE。
     *
     * <p><b>警告</b>：会分配约 45 GB 权重，普通机器必然 OOM。
     * 仅在真实训练/推理环境使用；单测请用 {@link MoeConfig#deepseekV3()}。</p>
     */
    public static MoE deepseekV3(long seed) {
        return new MoE(MoeConfig.deepseekV3(), seed);
    }

    public MoeConfig config() {
        return config;
    }

    public int dim() {
        return dim;
    }

    public int nExperts() {
        return nExperts;
    }

    public int topK() {
        return topK;
    }

    public Router router() {
        return router;
    }

    public LoadBalancer balancer() {
        return balancer;
    }

    public Expert expert(int i) {
        return experts[i];
    }

    public Expert sharedExpert() {
        return sharedExpert;
    }

    /** 上一次前向各专家的负载。 */
    public int[] lastLoad() {
        return lastLoad == null ? new int[nExperts] : lastLoad.clone();
    }

    /** 当前均衡偏置。 */
    public float[] bias() {
        return balancer.bias();
    }

    /**
     * 前向。
     *
     * @param x 输入，最后一维必须是 {@link #dim()}
     * @return 输出形状与输入相同
     */
    public Tensor forward(Tensor x) {
        return forward(x, true);
    }

    /**
     * 前向。
     *
     * @param x          输入，最后一维必须是 {@link #dim()}
     * @param updateBias 是否在本次前向后更新负载均衡偏置。
     *                   <b>推理时应传 false</b>——官方实现在训练循环里更新偏置，
     *                   前向本身不改状态，这样模型才是纯函数（同样输入必得同样输出）。
     * @return 输出形状与输入相同
     */
    public Tensor forward(Tensor x, boolean updateBias) {
        int d = x.dim(x.rank() - 1);
        if (d != dim) {
            throw new IllegalArgumentException("输入维度应为 " + dim + " 实际 " + d);
        }
        int rows = x.size() / dim;

        // 1. 路由：打分 → softmax → top-k（用 bias 修正选择）
        Tensor scores = router.scores(x);
        Router.Selection sel = router.select(scores, topK, balancer.bias());

        // 2. 各专家只处理「路由到自己的 token」，结果按权重累加
        float[] acc = new float[rows * dim];
        float[] xd = x.data();

        for (int e = 0; e < nExperts; e++) {
            // 找出路由到专家 e 的 token
            int count = 0;
            for (int r = 0; r < rows; r++) {
                for (int j = 0; j < topK; j++) {
                    if (sel.expert(r, j) == e) {
                        count++;
                        break;
                    }
                }
            }
            if (count == 0) {
                continue;
            }
            float[] gathered = new float[count * dim];
            int[] rowOf = new int[count];
            int p = 0;
            for (int r = 0; r < rows; r++) {
                for (int j = 0; j < topK; j++) {
                    if (sel.expert(r, j) == e) {
                        System.arraycopy(xd, r * dim, gathered, p * dim, dim);
                        rowOf[p] = r;
                        p++;
                        break;
                    }
                }
            }
            Tensor expertOut = experts[e].forward(new Tensor(gathered, Shape.of(count, dim)));
            float[] eo = expertOut.data();
            for (int i = 0; i < count; i++) {
                int r = rowOf[i];
                float w = weightFor(sel, r, e);
                for (int c = 0; c < dim; c++) {
                    acc[r * dim + c] += w * eo[i * dim + c];
                }
            }
        }

        // 3. 共享专家：每个 token 都过，权重固定为 1
        if (sharedExpert != null) {
            Tensor sharedOut = sharedExpert.forward(x);
            float[] so = sharedOut.data();
            for (int i = 0; i < acc.length; i++) {
                acc[i] += so[i];
            }
        }

        // 4. 统计负载并更新均衡偏置
        lastLoad = LoadBalancer.countLoad(nExperts, sel);
        if (updateBias) {
            balancer.update(lastLoad);
        }

        return new Tensor(acc, x.shape());
    }

    /** 找 token r 路由到专家 e 的权重（若没路由到则返回 0）。 */
    private static float weightFor(Router.Selection sel, int row, int expert) {
        for (int j = 0; j < sel.k(); j++) {
            if (sel.expert(row, j) == expert) {
                return sel.weight(row, j);
            }
        }
        return 0f;
    }
}
