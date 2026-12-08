package io.github.flyfire1987.deepseek.moe;

import io.github.flyfire1987.deepseek.core.Tensor;

/**
 * 单个路由专家（routed expert）：一个独立的 SwiGLU 前馈网络。
 *
 * <p>DeepSeek-V3 用的是「细粒度专家」（fine-grained experts）：专家数量多
 * （256 个）但每个专家的中间维度小（{@code intermediate_size = 18432}，
 * 而 dense 模型的 FFN 中间维度是 {@code 7168 * 2.875 ≈ 20572}）。
 * 细粒度的好处是：同样参数总量下，激活的专家更「专精」，组合空间更大。</p>
 *
 * <p>专家之间不共享任何参数——这正是 MoE 能扩容而激活量不同步的原因。</p>
 */
public final class Expert {

    private final SwiGLU ffn;

    public Expert(int dim, int interDim, long seed) {
        this.ffn = new SwiGLU(dim, interDim, seed);
    }

    public Expert(SwiGLU ffn) {
        this.ffn = ffn;
    }

    /** 前向。输入形状不变。 */
    public Tensor forward(Tensor x) {
        return ffn.forward(x);
    }

    public SwiGLU ffn() {
        return ffn;
    }

    public int dim() {
        return ffn.dim();
    }

    public int interDim() {
        return ffn.interDim();
    }
}
