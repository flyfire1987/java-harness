package io.github.flyfire1987.deepseek.core;

import java.util.Arrays;

/**
 * 逐元素算子集合（带广播）。
 *
 * <p>命名与 PyTorch 一一对应，方便对照阅读。</p>
 */
public final class Ops {

    private Ops() {
    }

    /** 二元逐元素运算。 */
    public interface BinOp {
        float apply(float x, float y);
    }

    /** 一元逐元素运算。 */
    public interface UnOp {
        float apply(float x);
    }

    public static Tensor add(Tensor a, Tensor b) {
        return binary(a, b, (x, y) -> x + y);
    }

    public static Tensor sub(Tensor a, Tensor b) {
        return binary(a, b, (x, y) -> x - y);
    }

    public static Tensor mul(Tensor a, Tensor b) {
        return binary(a, b, (x, y) -> x * y);
    }

    public static Tensor div(Tensor a, Tensor b) {
        return binary(a, b, (x, y) -> x / y);
    }

    public static Tensor neg(Tensor a) {
        return unary(a, x -> -x);
    }

    public static Tensor abs(Tensor a) {
        return unary(a, Math::abs);
    }

    public static Tensor sqrt(Tensor a) {
        return unary(a, x -> (float) Math.sqrt(x));
    }

    public static Tensor rsqrt(Tensor a) {
        return unary(a, x -> (float) (1.0 / Math.sqrt(x)));
    }

    public static Tensor exp(Tensor a) {
        return unary(a, x -> (float) Math.exp(x));
    }

    public static Tensor log(Tensor a) {
        return unary(a, x -> (float) Math.log(x));
    }

    public static Tensor sigmoid(Tensor a) {
        return unary(a, x -> (float) (1.0 / (1.0 + Math.exp(-x))));
    }

    public static Tensor tanh(Tensor a) {
        return unary(a, x -> (float) Math.tanh(x));
    }

    public static Tensor relu(Tensor a) {
        return unary(a, x -> Math.max(0f, x));
    }

    /** SiLU / swish：x * sigmoid(x)。DeepSeek 的 FFN 用的就是它。 */
    public static Tensor silu(Tensor a) {
        return unary(a, x -> x / (1f + (float) Math.exp(-x)));
    }

    /** GELU 的 tanh 近似。 */
    public static Tensor gelu(Tensor a) {
        return unary(a, x -> {
            float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
            return 0.5f * x * (1f + (float) Math.tanh(inner));
        });
    }

    /** 对最后一维做 softmax。 */
    public static Tensor softmax(Tensor a) {
        int d = a.dim(a.rank() - 1);
        int rows = a.size() / d;
        float[] r = a.data().clone();
        for (int i = 0; i < rows; i++) {
            int off = i * d;
            float max = -Float.MAX_VALUE;
            for (int j = 0; j < d; j++) {
                max = Math.max(max, r[off + j]);
            }
            double sum = 0;
            for (int j = 0; j < d; j++) {
                r[off + j] = (float) Math.exp(r[off + j] - max);
                sum += r[off + j];
            }
            for (int j = 0; j < d; j++) {
                r[off + j] = (float) (r[off + j] / sum);
            }
        }
        return new Tensor(r, a.shape());
    }

    /** 对最后一维做层归一化（带可学习增益）。 */
    public static Tensor layerNorm(Tensor x, float[] gain, float eps) {
        int d = x.dim(x.rank() - 1);
        int rows = x.size() / d;
        float[] in = x.data();
        float[] r = new float[in.length];
        for (int i = 0; i < rows; i++) {
            int off = i * d;
            double mean = 0;
            for (int j = 0; j < d; j++) {
                mean += in[off + j];
            }
            mean /= d;
            double var = 0;
            for (int j = 0; j < d; j++) {
                double diff = in[off + j] - mean;
                var += diff * diff;
            }
            var /= d;
            float inv = (float) (1.0 / Math.sqrt(var + eps));
            for (int j = 0; j < d; j++) {
                r[off + j] = (float) ((in[off + j] - mean) * inv) * gain[j];
            }
        }
        return new Tensor(r, x.shape());
    }

    public static Tensor binary(Tensor a, Tensor b, BinOp op) {
        int[] oa = a.shape().dims();
        int[] ob = b.shape().dims();
        int[] out = broadcastShape(oa, ob);
        int n = out.length;
        int[] sa = alignedStride(oa, n);
        int[] sb = alignedStride(ob, n);
        int total = Shape.of(out).size();
        float[] res = new float[total];
        float[] da = a.data();
        float[] db = b.data();
        int[] coord = new int[n];
        for (int lin = 0; lin < total; lin++) {
            int rem = lin;
            int offA = 0;
            int offB = 0;
            for (int d = n - 1; d >= 0; d--) {
                coord[d] = rem % out[d];
                rem /= out[d];
                offA += coord[d] * sa[d];
                offB += coord[d] * sb[d];
            }
            res[lin] = op.apply(da[offA], db[offB]);
        }
        return new Tensor(res, Shape.of(out));
    }

    public static Tensor unary(Tensor a, UnOp op) {
        float[] res = new float[a.size()];
        float[] in = a.data();
        for (int i = 0; i < res.length; i++) {
            res[i] = op.apply(in[i]);
        }
        return new Tensor(res, a.shape());
    }

    /** NumPy 风格广播：右对齐，维度为 1 时可拉伸。 */
    static int[] broadcastShape(int[] a, int[] b) {
        int n = Math.max(a.length, b.length);
        int[] r = new int[n];
        for (int i = 0; i < n; i++) {
            int ai = a.length - n + i >= 0 ? a[a.length - n + i] : 1;
            int bi = b.length - n + i >= 0 ? b[b.length - n + i] : 1;
            if (ai != bi && ai != 1 && bi != 1) {
                throw new IllegalArgumentException("形状不可广播: "
                        + Arrays.toString(a) + " vs " + Arrays.toString(b));
            }
            r[i] = Math.max(ai, bi);
        }
        return r;
    }

    /** 把张量自身的步长对齐到目标维度数；被广播的维度步长置 0。 */
    static int[] alignedStride(int[] dims, int target) {
        int[] own = Shape.of(dims).rowMajorStride();
        int[] res = new int[target];
        int off = target - dims.length;
        for (int i = 0; i < target; i++) {
            int j = i - off;
            res[i] = (j >= 0 && dims[j] != 1) ? own[j] : 0;
        }
        return res;
    }
}
