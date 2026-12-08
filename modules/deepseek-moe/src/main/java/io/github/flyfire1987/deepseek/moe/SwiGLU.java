package io.github.flyfire1987.deepseek.moe;

import io.github.flyfire1987.deepseek.core.Linear;
import io.github.flyfire1987.deepseek.core.Ops;
import io.github.flyfire1987.deepseek.core.Tensor;

/**
 * SwiGLU 前馈网络：{@code down(silu(gate(x)) * up(x))}。
 *
 * <p>DeepSeek 的 FFN 用的就是 SwiGLU。相比 ReLU 版 GPT，SwiGLU 把「门控」和
 * 「内容」拆成两路（gate / up）逐元素相乘，再投影回去。三个投影层分别是：</p>
 * <pre>
 *   gate_proj: dim       -> interDim
 *   up_proj:   dim       -> interDim
 *   down_proj: interDim  -> dim
 * </pre>
 *
 * <p>注意 {@code down_proj} 的输入维度等于 {@code interDim}（不是 {@code 2*interDim}），
 * 因为 SwiGLU 是逐元素相乘而不是拼接。DeepSeek-V3 的
 * {@code intermediate_size = 18432}。</p>
 *
 * <p>这个类是「单专家」的最小单元，MoE 里每个 routed expert 就是一份 SwiGLU。</p>
 */
public final class SwiGLU {

    private final Linear gate;
    private final Linear up;
    private final Linear down;

    public SwiGLU(int dim, int interDim, long seed) {
        this(Linear.randn(dim, interDim, seed),
                Linear.randn(dim, interDim, seed * 31L + 7L),
                Linear.randn(interDim, dim, seed * 131L + 13L));
    }

    public SwiGLU(Linear gate, Linear up, Linear down) {
        if (gate.in() != up.in()) {
            throw new IllegalArgumentException(
                    "gate 与 up 的输入维度必须一致: " + gate.in() + " vs " + up.in());
        }
        if (gate.out() != up.out()) {
            throw new IllegalArgumentException(
                    "gate 与 up 的输出维度必须一致: " + gate.out() + " vs " + up.out());
        }
        if (down.in() != gate.out()) {
            throw new IllegalArgumentException(
                    "down 的输入维度必须等于 gate 的输出维度: "
                            + down.in() + " vs " + gate.out());
        }
        this.gate = gate;
        this.up = up;
        this.down = down;
    }

    /** 前向。输入最后一维必须是 {@code dim}，输出形状不变。 */
    public Tensor forward(Tensor x) {
        Tensor g = gate.forward(x);
        Tensor u = up.forward(x);
        return down.forward(Ops.mul(Ops.silu(g), u));
    }

    public int dim() {
        return down.out();
    }

    public int interDim() {
        return gate.out();
    }

    public Linear gateProj() {
        return gate;
    }

    public Linear upProj() {
        return up;
    }

    public Linear downProj() {
        return down;
    }
}
