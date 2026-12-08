package io.github.flyfire1987.deepseek.core;

/**
 * RMSNorm：{@code y_i = x_i / rms(x) * g_i}。
 *
 * <p>DeepSeek-V3 全程用 RMSNorm 而不是 LayerNorm：
 * 没有均值中心化，少一次归约，精度损失更小。</p>
 */
public final class RMSNorm {

    private final float[] gain;
    private final float eps;

    public RMSNorm(int dim, float eps) {
        this.gain = new float[dim];
        java.util.Arrays.fill(this.gain, 1f);
        this.eps = eps;
    }

    public float[] gain() {
        return gain;
    }

    public void setGain(float[] g) {
        if (g.length != gain.length) {
            throw new IllegalArgumentException("gain 长度不匹配");
        }
        System.arraycopy(g, 0, gain, 0, g.length);
    }

    /** 对最后一维做归一化。 */
    public Tensor apply(Tensor x) {
        int d = x.dim(x.rank() - 1);
        if (d != gain.length) {
            throw new IllegalArgumentException("最后一维应为 " + gain.length + " 实际 " + d);
        }
        int rows = x.size() / d;
        float[] in = x.data();
        float[] r = new float[in.length];
        for (int i = 0; i < rows; i++) {
            int off = i * d;
            double ss = 0;
            for (int j = 0; j < d; j++) {
                ss += (double) in[off + j] * in[off + j];
            }
            float inv = (float) (1.0 / Math.sqrt(ss / d + eps));
            for (int j = 0; j < d; j++) {
                r[off + j] = in[off + j] * inv * gain[j];
            }
        }
        return new Tensor(r, x.shape());
    }
}
