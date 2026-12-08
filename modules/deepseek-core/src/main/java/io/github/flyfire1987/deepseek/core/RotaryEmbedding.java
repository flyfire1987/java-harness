package io.github.flyfire1987.deepseek.core;

/**
 * 旋转位置编码（RoPE）。
 *
 * <p>把位置信息以二维旋转的形式注入 Q/K，相对位置关系在注意力分数里天然保持。</p>
 *
 * <p>DeepSeek-V3 的 MLA 用的是 decoupled RoPE：Q/K 各自拆成
 * 「带 RoPE 的部分」和「不带 RoPE 的潜在部分」，两者分开处理。
 * 本类负责带 RoPE 的那一半。</p>
 *
 * <p>预计算 cos/sin 表，按位置查表，避免每次重算三角函数。</p>
 */
public final class RotaryEmbedding {

    private final int dim;
    private final float theta;
    private final int maxPos;
    private final float[] cos;
    private final float[] sin;

    public RotaryEmbedding(int dim, float theta, int maxPos) {
        if (dim % 2 != 0) {
            throw new IllegalArgumentException("RoPE 维度必须为偶数: " + dim);
        }
        this.dim = dim;
        this.theta = theta;
        this.maxPos = maxPos;
        this.cos = new float[maxPos * (dim / 2)];
        this.sin = new float[maxPos * (dim / 2)];
        for (int p = 0; p < maxPos; p++) {
            for (int i = 0; i < dim / 2; i++) {
                double freq = 1.0 / Math.pow(theta, (2.0 * i) / dim);
                double angle = p * freq;
                cos[p * (dim / 2) + i] = (float) Math.cos(angle);
                sin[p * (dim / 2) + i] = (float) Math.sin(angle);
            }
        }
    }

    public int dim() {
        return dim;
    }

    public float theta() {
        return theta;
    }

    public int maxPos() {
        return maxPos;
    }

    /**
     * 对一维向量就地施加 RoPE。
     *
     * <p>相邻偶奇配对（GPT-NeoX 风格）：
     * {@code (x0, x1) -> (x0*cos - x1*sin, x1*cos + x0*sin)}。</p>
     *
     * @param vec    长度必须覆盖 dim
     * @param pos    位置下标
     * @param offset 向量在 vec 中的起始偏移
     */
    public void apply(float[] vec, int pos, int offset) {
        if (pos < 0 || pos >= maxPos) {
            throw new IllegalArgumentException("位置越界: " + pos + " (max=" + maxPos + ")");
        }
        int half = dim / 2;
        int base = pos * half;
        for (int i = 0; i < half; i++) {
            float c = cos[base + i];
            float s = sin[base + i];
            int i0 = offset + 2 * i;
            int i1 = i0 + 1;
            float x0 = vec[i0];
            float x1 = vec[i1];
            vec[i0] = x0 * c - x1 * s;
            vec[i1] = x1 * c + x0 * s;
        }
    }

    /** 就地施加到张量的最后一维。 */
    public void applyInPlace(Tensor x, int pos) {
        int d = x.dim(x.rank() - 1);
        if (d != dim) {
            throw new IllegalArgumentException("最后一维应为 " + dim + " 实际 " + d);
        }
        int rows = x.size() / d;
        float[] data = x.data();
        for (int i = 0; i < rows; i++) {
            apply(data, pos, i * d);
        }
    }

    public float[] cosAt(int pos) {
        int half = dim / 2;
        float[] r = new float[half];
        System.arraycopy(cos, pos * half, r, 0, half);
        return r;
    }

    public float[] sinAt(int pos) {
        int half = dim / 2;
        float[] r = new float[half];
        System.arraycopy(sin, pos * half, r, 0, half);
        return r;
    }
}
