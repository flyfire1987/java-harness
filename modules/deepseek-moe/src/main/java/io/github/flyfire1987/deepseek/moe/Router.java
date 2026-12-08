package io.github.flyfire1987.deepseek.moe;

import io.github.flyfire1987.deepseek.core.Shape;
import io.github.flyfire1987.deepseek.core.Tensor;

/**
 * 路由器（Router / Gate）：决定每个 token 去哪些专家。
 *
 * <p>DeepSeek-V3 的路由流程：</p>
 * <ol>
 *   <li>门控权重 {@code W_g ∈ R^{nExperts × dim}}，对 token 向量 x 算亲和度
 *       {@code s_i = W_g[i] · x}（点积，无 bias）</li>
 *   <li>对 s 做 softmax（DeepSeek-V3 的 {@code scoring_func = "softmax"}），
 *       得到归一化的路由概率</li>
 *   <li>取 top-k 个专家，k = {@code num_experts_per_tok}（V3 是 8）</li>
 *   <li>被选中的专家概率重新归一化，作为加权系数</li>
 * </ol>
 *
 * <p><b>关键点：亲和度用点积而不是矩阵乘法。</b>门控层没有 bias，
 * 而且 softmax 之前不加任何温度缩放——这和常规 MoE（GShard/Switch）不同。</p>
 *
 * <p><b>选专家时要用 bias 修正分数</b>（见 {@link LoadBalancer}）：
 * 平衡向量只参与「选谁」，不参与「算权重」，否则会改变模型的数值行为。</p>
 */
public final class Router {

    private final int nExperts;
    private final int dim;
    private final float[] gateWeight;   // (nExperts, dim) 行主序

    public Router(int nExperts, int dim, float[] gateWeight) {
        if (gateWeight.length != nExperts * dim) {
            throw new IllegalArgumentException(
                    "门控权重长度应为 " + (nExperts * dim) + " 实际 " + gateWeight.length);
        }
        this.nExperts = nExperts;
        this.dim = dim;
        this.gateWeight = gateWeight;
    }

    /** 随机初始化门控权重（测试用）。 */
    public static Router randn(int nExperts, int dim, long seed) {
        Tensor w = Tensor.randn(Shape.of(nExperts, dim), seed, (float) (1.0 / Math.sqrt(dim)));
        return new Router(nExperts, dim, w.data());
    }

    public int nExperts() {
        return nExperts;
    }

    public int dim() {
        return dim;
    }

    public float[] gateWeight() {
        return gateWeight;
    }

    /**
     * 计算路由概率。
     *
     * @param x 输入，最后一维必须是 {@link #dim()}
     * @return 形状 (rows, nExperts)，每行是 softmax 后的专家概率
     */
    public Tensor scores(Tensor x) {
        int d = x.dim(x.rank() - 1);
        if (d != dim) {
            throw new IllegalArgumentException("输入维度应为 " + dim + " 实际 " + d);
        }
        int rows = x.size() / d;
        float[] xd = x.data();
        float[] out = new float[rows * nExperts];

        for (int r = 0; r < rows; r++) {
            int xo = r * d;
            for (int e = 0; e < nExperts; e++) {
                int wo = e * d;
                float sum = 0f;
                for (int i = 0; i < d; i++) {
                    sum += xd[xo + i] * gateWeight[wo + i];
                }
                out[r * nExperts + e] = sum;
            }
        }
        // 对每行做 softmax（数值稳定：先减最大值）
        Tensor raw = new Tensor(out, Shape.of(rows, nExperts));
        return softmaxRows(raw);
    }

    private static Tensor softmaxRows(Tensor t) {
        int rows = t.dim(0);
        int cols = t.dim(1);
        float[] in = t.data();
        float[] r = new float[in.length];
        for (int i = 0; i < rows; i++) {
            int off = i * cols;
            float max = -Float.MAX_VALUE;
            for (int j = 0; j < cols; j++) {
                max = Math.max(max, in[off + j]);
            }
            double sum = 0;
            for (int j = 0; j < cols; j++) {
                r[off + j] = (float) Math.exp(in[off + j] - max);
                sum += r[off + j];
            }
            for (int j = 0; j < cols; j++) {
                r[off + j] = (float) (r[off + j] / sum);
            }
        }
        return new Tensor(r, t.shape());
    }

    /**
     * 按分数选 top-k 专家。
     *
     * <p><b>注意</b>：{@code bias} 只用来比较大小（决定「选谁」），
     * 权重仍然取<b>无 bias 的原始概率</b>并重新归一化。
     * 这正是 DeepSeek-V3 无辅助损失均衡法能做到「不改变模型输出」的原因。</p>
     *
     * @param scores 路由概率 (rows, nExperts)
     * @param k      每 token 选几个专家
     * @param bias   平衡偏置，长度 nExperts；可为 null
     * @return 选中结果：每行 k 个专家 id + k 个归一化权重
     */
    public Selection select(Tensor scores, int k, float[] bias) {
        if (k <= 0 || k > nExperts) {
            throw new IllegalArgumentException("k 应在 1.." + nExperts + " 之间，实际 " + k);
        }
        int rows = scores.dim(0);
        int[] experts = new int[rows * k];
        float[] weights = new float[rows * k];
        float[] sd = scores.data();

        for (int r = 0; r < rows; r++) {
            int off = r * nExperts;
            // 用 (原始分数 + bias) 排序取 top-k
            Integer[] idx = new Integer[nExperts];
            for (int e = 0; e < nExperts; e++) {
                idx[e] = e;
            }
            final int rowOff = off;
            final float[] b = bias;
            java.util.Arrays.sort(idx, (a, c) -> {
                float fa = sd[rowOff + a] + (b == null ? 0f : b[a]);
                float fc = sd[rowOff + c] + (b == null ? 0f : b[c]);
                // 降序；分数相同时按专家 id 升序，保证确定性
                int cmp = Float.compare(fc, fa);
                return cmp != 0 ? cmp : Integer.compare(a, c);
            });

            // 权重取原始概率并重新归一化
            float sum = 0f;
            for (int j = 0; j < k; j++) {
                sum += sd[off + idx[j]];
            }
            if (sum <= 0f) {
                // 兜底：概率全为 0 时均分
                for (int j = 0; j < k; j++) {
                    experts[r * k + j] = idx[j];
                    weights[r * k + j] = 1f / k;
                }
            } else {
                for (int j = 0; j < k; j++) {
                    experts[r * k + j] = idx[j];
                    weights[r * k + j] = sd[off + idx[j]] / sum;
                }
            }
        }
        return new Selection(experts, weights, rows, k);
    }

    /** top-k 选择结果。 */
    public static final class Selection {
        private final int[] experts;   // (rows, k) 行主序
        private final float[] weights; // (rows, k) 行主序
        private final int rows;
        private final int k;

        Selection(int[] experts, float[] weights, int rows, int k) {
            this.experts = experts;
            this.weights = weights;
            this.rows = rows;
            this.k = k;
        }

        public int rows() {
            return rows;
        }

        public int k() {
            return k;
        }

        public int expert(int row, int slot) {
            return experts[row * k + slot];
        }

        public float weight(int row, int slot) {
            return weights[row * k + slot];
        }

        /** 某行选中的专家 id 数组。 */
        public int[] expertsOf(int row) {
            int[] r = new int[k];
            System.arraycopy(experts, row * k, r, 0, k);
            return r;
        }

        /** 某行选中的权重数组。 */
        public float[] weightsOf(int row) {
            float[] w = new float[k];
            System.arraycopy(weights, row * k, w, 0, k);
            return w;
        }
    }
}
