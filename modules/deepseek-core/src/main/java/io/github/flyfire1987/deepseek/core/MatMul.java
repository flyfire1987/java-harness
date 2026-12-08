package io.github.flyfire1987.deepseek.core;

/**
 * 矩阵乘法。
 *
 * <p>两种实现：</p>
 * <ul>
 *   <li>{@link #naive} — 三重循环 i-j-k，用于测试对照</li>
 *   <li>{@link #blocked} — i-k-j 顺序，内层连续写内存，对 CPU 缓存友好，是实际使用的版本</li>
 * </ul>
 *
 * <p>从 PyTorch 迁到纯 Java 时最值得手工优化的一处就是矩阵乘法：
 * i-j-k 顺序内层循环是跨步写，会大量 cache miss；
 * 换成 i-k-j 后内层变成顺序累加，通常能快数倍。</p>
 */
public final class MatMul {

    private MatMul() {
    }

    /** 朴素实现：三重循环 i-j-k。 */
    public static Tensor naive(Tensor a, Tensor b) {
        if (a.rank() != 2 || b.rank() != 2) {
            throw new IllegalArgumentException("MatMul 只支持二维张量");
        }
        int m = a.dim(0);
        int k = a.dim(1);
        int n = b.dim(1);
        if (k != b.dim(0)) {
            throw new IllegalArgumentException("内维不匹配: " + a.shape() + " @ " + b.shape());
        }
        float[] x = a.data();
        float[] y = b.data();
        float[] r = new float[m * n];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                float sum = 0f;
                for (int p = 0; p < k; p++) {
                    sum += x[i * k + p] * y[p * n + j];
                }
                r[i * n + j] = sum;
            }
        }
        return new Tensor(r, Shape.of(m, n));
    }

    /** 分块实现：i-k-j 顺序，缓存友好。 */
    public static Tensor blocked(Tensor a, Tensor b) {
        if (a.rank() != 2 || b.rank() != 2) {
            throw new IllegalArgumentException("MatMul 只支持二维张量");
        }
        int m = a.dim(0);
        int k = a.dim(1);
        int n = b.dim(1);
        if (k != b.dim(0)) {
            throw new IllegalArgumentException("内维不匹配: " + a.shape() + " @ " + b.shape());
        }
        float[] x = a.data();
        float[] y = b.data();
        float[] r = new float[m * n];
        for (int i = 0; i < m; i++) {
            int rowOff = i * k;
            int outOff = i * n;
            for (int p = 0; p < k; p++) {
                float v = x[rowOff + p];
                if (v == 0f) {
                    continue;
                }
                int yOff = p * n;
                for (int j = 0; j < n; j++) {
                    r[outOff + j] += v * y[yOff + j];
                }
            }
        }
        return new Tensor(r, Shape.of(m, n));
    }

    /** 批量矩阵乘：a 形状 (B, M, K)，b 形状 (B, K, N)。 */
    public static Tensor batched(Tensor a, Tensor b) {
        if (a.rank() != 3 || b.rank() != 3) {
            throw new IllegalArgumentException("batched 只支持三维张量");
        }
        int batch = a.dim(0);
        int m = a.dim(1);
        int k = a.dim(2);
        int n = b.dim(2);
        if (batch != b.dim(0) || k != b.dim(1)) {
            throw new IllegalArgumentException("形状不匹配: " + a.shape() + " @ " + b.shape());
        }
        float[] ad = a.data();
        float[] bd = b.data();
        float[] rd = new float[batch * m * n];
        for (int bi = 0; bi < batch; bi++) {
            int ao = bi * m * k;
            int bo = bi * k * n;
            int ro = bi * m * n;
            for (int i = 0; i < m; i++) {
                for (int p = 0; p < k; p++) {
                    float v = ad[ao + i * k + p];
                    if (v == 0f) {
                        continue;
                    }
                    for (int j = 0; j < n; j++) {
                        rd[ro + i * n + j] += v * bd[bo + p * n + j];
                    }
                }
            }
        }
        return new Tensor(rd, Shape.of(batch, m, n));
    }
}
