package io.github.flyfire1987.deepseek.core;

/**
 * 线性层：{@code y = x @ W + b}。
 *
 * <p>权重按 {@code (out, in)} 存储，与 PyTorch 的 {@code nn.Linear} 一致。</p>
 */
public final class Linear {

    private final int in;
    private final int out;
    private final float[] weight;
    private final float[] bias;

    public Linear(int in, int out, float[] weight, float[] bias) {
        if (weight.length != in * out) {
            throw new IllegalArgumentException("权重长度应为 " + (in * out) + " 实际 " + weight.length);
        }
        if (bias != null && bias.length != out) {
            throw new IllegalArgumentException("偏置长度应为 " + out);
        }
        this.in = in;
        this.out = out;
        this.weight = weight;
        this.bias = bias;
    }

    public static Linear randn(int in, int out, long seed) {
        Tensor w = Tensor.randn(Shape.of(out, in), seed, (float) (1.0 / Math.sqrt(in)));
        return new Linear(in, out, w.data(), null);
    }

    public int in() {
        return in;
    }

    public int out() {
        return out;
    }

    public float[] weight() {
        return weight;
    }

    public float[] bias() {
        return bias;
    }

    /** 前向：输入最后一维必须等于 in。 */
    public Tensor forward(Tensor x) {
        int d = x.dim(x.rank() - 1);
        if (d != in) {
            throw new IllegalArgumentException("输入维度应为 " + in + " 实际 " + d);
        }
        int rows = x.size() / d;
        float[] xd = x.data();
        float[] rd = new float[rows * out];
        for (int r = 0; r < rows; r++) {
            int xo = r * in;
            int ro = r * out;
            for (int o = 0; o < out; o++) {
                float sum = 0f;
                int wo = o * in;
                for (int i = 0; i < in; i++) {
                    sum += xd[xo + i] * weight[wo + i];
                }
                rd[ro + o] = sum + (bias == null ? 0f : bias[o]);
            }
        }
        return new Tensor(rd, Shape.of(rows, out));
    }
}
