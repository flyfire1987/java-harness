package io.github.flyfire1987.deepseek.core;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * deepseek-core 的单元测试。
 *
 * <p>覆盖：形状与广播、RoPE 旋转不变量、softmax 归一性、
 * GEMM 与朴素实现一致、RMSNorm 数值、KV 缓存。</p>
 */
class CoreTest {

    private static final float EPS = 1e-5f;

    // ---------- Shape / Tensor ----------

    @Test
    void shapeSizeAndStride() {
        Shape s = Shape.of(2, 3, 4);
        assertEquals(3, s.rank());
        assertEquals(24, s.size());
        int[] stride = s.rowMajorStride();
        assertArrayEquals(new int[] { 12, 4, 1 }, stride);
    }

    @Test
    void tensorIndexingRoundTrip() {
        Tensor t = Tensor.zeros(2, 3);
        t.set(7f, 1, 2);
        assertEquals(7f, t.get(1, 2), EPS);
        assertEquals(7f, t.data()[5], EPS);
    }

    @Test
    void tensorReshapeRejectsMismatchedSize() {
        Tensor t = Tensor.zeros(2, 3);
        assertThrows(IllegalArgumentException.class, () -> t.reshape(4, 2));
    }

    @Test
    void transpose2DSwapsAxes() {
        Tensor t = Tensor.of(new float[] { 1, 2, 3, 4, 5, 6 }, 2, 3);
        Tensor tt = t.transpose2D();
        assertEquals(Shape.of(3, 2), tt.shape());
        assertEquals(1f, tt.get(0, 0), EPS);
        assertEquals(2f, tt.get(1, 0), EPS);
        assertEquals(4f, tt.get(0, 1), EPS);
        assertEquals(6f, tt.get(2, 1), EPS);
    }

    // ---------- 广播 ----------

    @Test
    void broadcastAddsScalarToMatrix() {
        Tensor m = Tensor.ones(2, 3);
        Tensor s = Tensor.of(new float[] { 10f }, 1);
        Tensor r = Ops.add(m, s);
        assertEquals(Shape.of(2, 3), r.shape());
        for (float v : r.data()) {
            assertEquals(11f, v, EPS);
        }
    }

    @Test
    void broadcastRowVectorAgainstMatrix() {
        Tensor m = Tensor.of(new float[] { 1, 2, 3, 4, 5, 6 }, 2, 3);
        Tensor v = Tensor.of(new float[] { 10, 20, 30 }, 3);
        Tensor r = Ops.mul(m, v);
        assertEquals(Shape.of(2, 3), r.shape());
        assertEquals(10f, r.get(0, 0), EPS);
        assertEquals(40f, r.get(0, 1), EPS);
        assertEquals(90f, r.get(0, 2), EPS);
        assertEquals(40f, r.get(1, 0), EPS);
        assertEquals(180f, r.get(1, 2), EPS);
    }

    @Test
    void broadcastRejectsIncompatibleShapes() {
        Tensor a = Tensor.zeros(2, 3);
        Tensor b = Tensor.zeros(4, 5);
        assertThrows(IllegalArgumentException.class, () -> Ops.add(a, b));
    }

    // ---------- 逐元素算子 ----------

    @Test
    void siluMatchesFormula() {
        Tensor t = Tensor.of(new float[] { 0f, 1f, -1f }, 3);
        Tensor r = Ops.silu(t);
        assertEquals(0f, r.get(0), 1e-6f);
        assertEquals(1f / (1f + (float) Math.exp(-1f)), r.get(1), 1e-5f);
        assertEquals(-1f / (1f + (float) Math.exp(1f)), r.get(2), 1e-5f);
    }

    @Test
    void softmaxSumsToOnePerRow() {
        Tensor t = Tensor.of(new float[] { 1, 2, 3, 4 }, 2, 2);
        Tensor r = Ops.softmax(t);
        assertEquals(1f, r.get(0, 0) + r.get(0, 1), 1e-5f);
        assertEquals(1f, r.get(1, 0) + r.get(1, 1), 1e-5f);
        // 更大的 logit 得到更大概率
        assertTrue(r.get(1, 1) > r.get(1, 0));
    }

    @Test
    void softmaxIsNumericallyStable() {
        Tensor t = Tensor.of(new float[] { 1000f, 1000f, 1000f }, 3);
        Tensor r = Ops.softmax(t);
        for (float v : r.data()) {
            assertFalse(Float.isNaN(v));
            assertEquals(1f / 3f, v, 1e-5f);
        }
    }

    @Test
    void rmsNormProducesUnitRms() {
        RMSNorm norm = new RMSNorm(4, 1e-6f);
        Tensor x = Tensor.of(new float[] { 1, 2, 3, 4 }, 1, 4);
        Tensor y = norm.apply(x);
        double ss = 0;
        for (float v : y.data()) {
            ss += (double) v * v;
        }
        assertEquals(1.0, Math.sqrt(ss / 4), 1e-4);
    }

    @Test
    void rmsNormRejectsWrongDim() {
        RMSNorm norm = new RMSNorm(4, 1e-6f);
        assertThrows(IllegalArgumentException.class, () -> norm.apply(Tensor.zeros(1, 5)));
    }

    // ---------- MatMul ----------

    @Test
    void matMulMatchesNaive() {
        Tensor a = Tensor.randn(Shape.of(17, 23), 42L);
        Tensor b = Tensor.randn(Shape.of(23, 11), 43L);
        Tensor fast = MatMul.blocked(a, b);
        Tensor slow = MatMul.naive(a, b);
        assertEquals(slow.shape(), fast.shape());
        for (int i = 0; i < fast.size(); i++) {
            assertEquals(slow.data()[i], fast.data()[i], 1e-3f);
        }
    }

    @Test
    void matMulIdentity() {
        Tensor i3 = Tensor.of(new float[] { 1, 0, 0, 0, 1, 0, 0, 0, 1 }, 3, 3);
        Tensor a = Tensor.randn(Shape.of(3, 3), 7L);
        Tensor r = MatMul.blocked(a, i3);
        for (int i = 0; i < r.size(); i++) {
            assertEquals(a.data()[i], r.data()[i], 1e-5f);
        }
    }

    @Test
    void batchedMatMulMatchesPerBatch() {
        Tensor a = Tensor.randn(Shape.of(3, 4, 5), 11L);
        Tensor b = Tensor.randn(Shape.of(3, 5, 6), 12L);
        Tensor r = MatMul.batched(a, b);
        assertEquals(Shape.of(3, 4, 6), r.shape());
        for (int bi = 0; bi < 3; bi++) {
            Tensor ai = sliceBatch(a, bi);
            Tensor bi2 = sliceBatch(b, bi);
            Tensor expect = MatMul.blocked(ai, bi2);
            for (int i = 0; i < expect.size(); i++) {
                int off = bi * 24 + i;
                assertEquals(expect.data()[i], r.data()[off], 1e-3f);
            }
        }
    }

    private static Tensor sliceBatch(Tensor t, int b) {
        int m = t.dim(1);
        int n = t.dim(2);
        float[] d = new float[m * n];
        System.arraycopy(t.data(), b * m * n, d, 0, m * n);
        return Tensor.of(d, m, n);
    }

    @Test
    void matMulRejectsInnerDimMismatch() {
        assertThrows(IllegalArgumentException.class,
                () -> MatMul.blocked(Tensor.zeros(3, 4), Tensor.zeros(5, 6)));
    }

    // ---------- RoPE ----------

    @Test
    void ropeAtPositionZeroIsIdentity() {
        RotaryEmbedding rope = new RotaryEmbedding(8, 10000f, 128);
        float[] v = { 1, 2, 3, 4, 5, 6, 7, 8 };
        float[] orig = v.clone();
        rope.apply(v, 0, 0);
        for (int i = 0; i < v.length; i++) {
            assertEquals(orig[i], v[i], 1e-6f);
        }
    }

    @Test
    void ropePreservesNorm() {
        RotaryEmbedding rope = new RotaryEmbedding(16, 10000f, 128);
        float[] v = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
        double before = 0;
        for (float x : v) {
            before += (double) x * x;
        }
        rope.apply(v, 37, 0);
        double after = 0;
        for (float x : v) {
            after += (double) x * x;
        }
        // 旋转是正交变换，模长必须守恒
        assertEquals(before, after, 1e-3);
    }

    @Test
    void ropeRelativeProperty() {
        // 位置差相同的两个向量，旋转后的内积只依赖相对位置
        RotaryEmbedding rope = new RotaryEmbedding(8, 10000f, 128);
        float[] a = { 1, 0, 1, 0, 0, 1, 0, 1 };
        float[] b = { 0, 1, 0, 1, 1, 0, 1, 0 };
        rope.apply(a, 5, 0);
        rope.apply(b, 9, 0);
        float[] a2 = { 1, 0, 1, 0, 0, 1, 0, 1 };
        float[] b2 = { 0, 1, 0, 1, 1, 0, 1, 0 };
        rope.apply(a2, 105, 0);
        rope.apply(b2, 109, 0);
        double d1 = dot(a, b);
        double d2 = dot(a2, b2);
        assertEquals(d1, d2, 1e-3);
    }

    private static double dot(float[] x, float[] y) {
        double s = 0;
        for (int i = 0; i < x.length; i++) {
            s += (double) x[i] * y[i];
        }
        return s;
    }

    @Test
    void ropeRejectsOddDim() {
        assertThrows(IllegalArgumentException.class, () -> new RotaryEmbedding(7, 10000f, 16));
    }

    @Test
    void ropeRejectsOutOfRangePosition() {
        RotaryEmbedding rope = new RotaryEmbedding(8, 10000f, 16);
        assertThrows(IllegalArgumentException.class, () -> rope.apply(new float[8], 16, 0));
    }

    // ---------- Linear / Embedding ----------

    @Test
    void linearAppliesBias() {
        float[] w = { 1, 0, 0, 1 };
        float[] b = { 10, 20 };
        Linear lin = new Linear(2, 2, w, b);
        Tensor x = Tensor.of(new float[] { 1, 2 }, 1, 2);
        Tensor y = lin.forward(x);
        assertEquals(11f, y.get(0, 0), EPS);
        assertEquals(22f, y.get(0, 1), EPS);
    }

    @Test
    void linearRejectsWrongInputDim() {
        Linear lin = new Linear(2, 2, new float[4], null);
        assertThrows(IllegalArgumentException.class, () -> lin.forward(Tensor.zeros(1, 3)));
    }

    @Test
    void embeddingLookupMatchesForward() {
        Embedding emb = Embedding.randn(10, 4, 99L);
        int[] ids = { 3, 7, 1 };
        Tensor batch = emb.forward(ids);
        for (int i = 0; i < ids.length; i++) {
            float[] single = emb.lookup(ids[i]);
            for (int j = 0; j < 4; j++) {
                assertEquals(single[j], batch.get(i, j), EPS);
            }
        }
    }

    @Test
    void embeddingRejectsOutOfRangeToken() {
        Embedding emb = Embedding.randn(5, 4, 1L);
        assertThrows(IllegalArgumentException.class, () -> emb.lookup(5));
    }

    // ---------- KvCache ----------

    @Test
    void kvCacheAccumulates() {
        KvCache cache = new KvCache(2);
        cache.append(new float[] { 1, 2 }, new float[] { 3, 4 });
        cache.append(new float[] { 5, 6 }, new float[] { 7, 8 });
        assertEquals(2, cache.length());
        assertEquals(Shape.of(2, 2), cache.keysTensor().shape());
        assertEquals(1f, cache.keysTensor().get(0, 0), EPS);
        assertEquals(6f, cache.keysTensor().get(1, 1), EPS);
        cache.clear();
        assertEquals(0, cache.length());
    }
}
