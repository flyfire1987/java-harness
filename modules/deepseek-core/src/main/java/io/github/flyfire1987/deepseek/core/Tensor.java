package io.github.flyfire1987.deepseek.core;

import java.util.Random;

/**
 * 行主序 float 张量：扁平数据 + 形状。
 *
 * <p>刻意保持简单：不支持自动微分、不支持 stride 视图、
 * 不支持设备抽象。目的是让每一行 Java 代码都能对上 PyTorch 的一行。</p>
 */
public final class Tensor {

    private final float[] data;
    private final Shape shape;

    public Tensor(float[] data, Shape shape) {
        if (data.length != shape.size()) {
            throw new IllegalArgumentException(
                    "数据长度 " + data.length + " 与形状 " + shape + " 不匹配");
        }
        this.data = data;
        this.shape = shape;
    }

    public static Tensor zeros(Shape s) {
        return new Tensor(new float[s.size()], s);
    }

    public static Tensor zeros(int... dims) {
        return zeros(Shape.of(dims));
    }

    public static Tensor ones(Shape s) {
        float[] d = new float[s.size()];
        java.util.Arrays.fill(d, 1f);
        return new Tensor(d, s);
    }

    public static Tensor ones(int... dims) {
        return ones(Shape.of(dims));
    }

    public static Tensor of(float[] data, int... dims) {
        return new Tensor(data, Shape.of(dims));
    }

    public static Tensor of(float[] data, Shape shape) {
        return new Tensor(data, shape);
    }

    /** 标准正态初始化。默认 std=0.02，与 LLM 常用初始化一致。 */
    public static Tensor randn(Shape s, long seed) {
        return randn(s, seed, 0.02f);
    }

    public static Tensor randn(Shape s, long seed, float std) {
        Random rnd = new Random(seed);
        float[] d = new float[s.size()];
        for (int i = 0; i < d.length; i++) {
            d[i] = (float) (rnd.nextGaussian() * std);
        }
        return new Tensor(d, s);
    }

    public float[] data() {
        return data;
    }

    public Shape shape() {
        return shape;
    }

    public int size() {
        return data.length;
    }

    public int rank() {
        return shape.rank();
    }

    public int dim(int i) {
        return shape.dim(i);
    }

    public float get(int... idx) {
        return data[flatIndex(idx)];
    }

    public void set(float v, int... idx) {
        data[flatIndex(idx)] = v;
    }

    private int flatIndex(int[] idx) {
        if (idx.length != shape.rank()) {
            throw new IllegalArgumentException("索引维度不匹配: 期望 " + shape.rank()
                    + " 实际 " + idx.length);
        }
        int[] stride = shape.rowMajorStride();
        int off = 0;
        for (int i = 0; i < idx.length; i++) {
            off += idx[i] * stride[i];
        }
        return off;
    }

    public Tensor copy() {
        return new Tensor(data.clone(), shape);
    }

    /** 形状变换。元素总数必须一致（相当于 PyTorch 的 view）。 */
    public Tensor reshape(Shape s) {
        if (s.size() != data.length) {
            throw new IllegalArgumentException("reshape 元素数不匹配: " + s.size()
                    + " vs " + data.length);
        }
        return new Tensor(data, s);
    }

    public Tensor reshape(int... dims) {
        return reshape(Shape.of(dims));
    }

    /** 二维转置。 */
    public Tensor transpose2D() {
        if (shape.rank() != 2) {
            throw new IllegalArgumentException("transpose2D 只支持二维张量");
        }
        int m = shape.dim(0);
        int n = shape.dim(1);
        float[] r = new float[data.length];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                r[j * m + i] = data[i * n + j];
            }
        }
        return new Tensor(r, Shape.of(n, m));
    }

    @Override
    public String toString() {
        return "Tensor(shape=" + shape + ", size=" + data.length + ")";
    }
}
