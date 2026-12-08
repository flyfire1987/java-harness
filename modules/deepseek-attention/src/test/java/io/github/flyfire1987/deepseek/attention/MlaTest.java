package io.github.flyfire1987.deepseek.attention;

import io.github.flyfire1987.deepseek.core.Shape;
import io.github.flyfire1987.deepseek.core.Tensor;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * MLA（多头潜在注意力）的单元测试。
 *
 * <p>重点验证三件事：</p>
 * <ol>
 *   <li><b>因果性</b>：改动未来的 token 不影响过去的输出</li>
 *   <li><b>缓存一致性</b>：增量推理的结果与全量计算一致</li>
 *   <li><b>缓存压缩</b>：MLA 缓存确实远小于 MHA 口径</li>
 * </ol>
 */
class MlaTest {

    private static final float EPS = 1e-4f;

    private static Tensor randomInput(int T, int dim, long seed) {
        return Tensor.randn(Shape.of(T, dim), seed, 0.5f);
    }

    // ---------- 配置 ----------

    @Test
    void deepseekV3ConfigMatchesOfficialValues() {
        MlaConfig c = MlaConfig.deepseekV3();
        assertEquals(7168, c.dim());
        assertEquals(128, c.nHeads());
        assertEquals(1536, c.qLoraRank());
        assertEquals(512, c.kvLoraRank());
        assertEquals(128, c.qkNopeHeadDim());
        assertEquals(64, c.qkRopeHeadDim());
        assertEquals(128, c.vHeadDim());
        assertEquals(192, c.qkHeadDim());
    }

    @Test
    void mlaCacheIsFarSmallerThanMha() {
        MlaConfig c = MlaConfig.deepseekV3();
        int mha = c.mhaCacheSizePerToken();
        int mla = c.mlaCacheSizePerToken();
        assertTrue(mla < mha, "MLA 缓存应小于 MHA");
        // 官方口径：32768 -> 576，约 57 倍
        assertEquals(32768, mha);
        assertEquals(576, mla);
        assertTrue(c.cacheCompression() > 50f);
    }

    @Test
    void scalingIsInverseSqrtOfHeadDim() {
        MlaConfig c = MlaConfig.deepseekV3();
        assertEquals(1f / (float) Math.sqrt(192f), c.scaling(), 1e-6f);
    }

    @Test
    void configRejectsNonPositiveRanks() {
        assertThrows(IllegalArgumentException.class,
                () -> new MlaConfig(64, 4, 0, 16, 16, 8, 16, 10000f, 128));
        assertThrows(IllegalArgumentException.class,
                () -> new MlaConfig(64, 4, 32, -1, 16, 8, 16, 10000f, 128));
    }

    // ---------- 前向 ----------

    @Test
    void forwardProducesCorrectShape() {
        MlaConfig c = MlaConfig.tiny();
        LatentAttention attn = new LatentAttention(c, 1L);
        Tensor x = randomInput(5, c.dim(), 2L);
        Tensor y = attn.forward(x, 0, null);
        assertEquals(Shape.of(5, c.dim()), y.shape());
        for (float v : y.data()) {
            assertFalse(Float.isNaN(v));
        }
    }

    @Test
    void forwardIsDeterministic() {
        MlaConfig c = MlaConfig.tiny();
        LatentAttention attn = new LatentAttention(c, 3L);
        Tensor x = randomInput(4, c.dim(), 4L);
        Tensor y1 = attn.forward(x, 0, null);
        Tensor y2 = attn.forward(x, 0, null);
        for (int i = 0; i < y1.size(); i++) {
            assertEquals(y1.data()[i], y2.data()[i], EPS);
        }
    }

    // ---------- 因果性 ----------

    @Test
    void futureTokensDoNotAffectPastOutputs() {
        MlaConfig c = MlaConfig.tiny();
        LatentAttention attn = new LatentAttention(c, 5L);
        int T = 6;
        Tensor x1 = randomInput(T, c.dim(), 6L);
        Tensor x2 = x1.copy();
        // 把最后一个 token 改掉
        x2.data()[(T - 1) * c.dim()] += 100f;

        Tensor y1 = attn.forward(x1, 0, null);
        Tensor y2 = attn.forward(x2, 0, null);

        // 前 T-1 个位置的输出必须完全一致
        for (int t = 0; t < T - 1; t++) {
            for (int d = 0; d < c.dim(); d++) {
                assertEquals(y1.get(t, d), y2.get(t, d), EPS,
                        "因果性被破坏：t=" + t + " d=" + d);
            }
        }
    }

    @Test
    void lastTokenOutputDoesChange() {
        MlaConfig c = MlaConfig.tiny();
        LatentAttention attn = new LatentAttention(c, 5L);
        int T = 4;
        Tensor x1 = randomInput(T, c.dim(), 7L);
        Tensor x2 = x1.copy();
        x2.data()[(T - 1) * c.dim()] += 100f;
        Tensor y1 = attn.forward(x1, 0, null);
        Tensor y2 = attn.forward(x2, 0, null);
        float diff = 0;
        for (int d = 0; d < c.dim(); d++) {
            diff += Math.abs(y1.get(T - 1, d) - y2.get(T - 1, d));
        }
        assertTrue(diff > 1e-3f, "最后一个 token 的输出应当改变");
    }

    // ---------- 缓存 ----------

    @Test
    void incrementalCacheMatchesFullComputation() {
        MlaConfig c = MlaConfig.tiny();
        LatentAttention attn = new LatentAttention(c, 9L);
        int T = 5;
        Tensor x = randomInput(T, c.dim(), 10L);

        // 全量
        Tensor full = attn.forward(x, 0, null);

        // 逐 token 增量
        MlaCache cache = new MlaCache(c.kvLoraRank(), c.qkRopeHeadDim());
        Tensor last = null;
        for (int t = 0; t < T; t++) {
            float[] row = new float[c.dim()];
            System.arraycopy(x.data(), t * c.dim(), row, 0, c.dim());
            Tensor step = Tensor.of(row, 1, c.dim());
            last = attn.forward(step, t, cache);
        }
        assertNotNull(last);
        assertEquals(Shape.of(1, c.dim()), last.shape());
        assertEquals(cache.length(), T);

        // 增量最后一步的输出，应与全量最后一个位置一致
        for (int d = 0; d < c.dim(); d++) {
            assertEquals(full.get(T - 1, d), last.get(0, d), 2e-3f,
                    "增量结果与全量不一致");
        }
    }

    @Test
    void cacheStoresOnlyLatentAndRope() {
        MlaConfig c = MlaConfig.tiny();
        LatentAttention attn = new LatentAttention(c, 11L);
        MlaCache cache = new MlaCache(c.kvLoraRank(), c.qkRopeHeadDim());
        Tensor x = randomInput(3, c.dim(), 12L);
        attn.forward(x, 0, cache);
        assertEquals(3, cache.length());
        assertEquals(c.kvLoraRank(), cache.compressedKvAt(0).length);
        assertEquals(c.qkRopeHeadDim(), cache.ropeKAt(0).length);
        assertEquals(3 * (c.kvLoraRank() + c.qkRopeHeadDim()), cache.elements());
    }

    @Test
    void cacheClearResetsLength() {
        MlaConfig c = MlaConfig.tiny();
        LatentAttention attn = new LatentAttention(c, 13L);
        MlaCache cache = new MlaCache(c.kvLoraRank(), c.qkRopeHeadDim());
        attn.forward(randomInput(2, c.dim(), 14L), 0, cache);
        assertEquals(2, cache.length());
        cache.clear();
        assertEquals(0, cache.length());
    }

    @Test
    void cacheRejectsWrongDimensions() {
        MlaCache cache = new MlaCache(16, 8);
        assertThrows(IllegalArgumentException.class,
                () -> cache.append(new float[10], new float[8]));
        assertThrows(IllegalArgumentException.class,
                () -> cache.append(new float[16], new float[4]));
    }

    // ---------- RoPE 解耦 ----------

    @Test
    void ropeIsAppliedOnlyToRopePart() {
        MlaConfig c = MlaConfig.tiny();
        LatentAttention attn = new LatentAttention(c, 15L);
        // 位置 0 时 RoPE 不改变向量
        float[] cos0 = attn.rope().cosAt(0);
        float[] sin0 = attn.rope().sinAt(0);
        for (int i = 0; i < cos0.length; i++) {
            assertEquals(1f, cos0[i], 1e-6f);
            assertEquals(0f, sin0[i], 1e-6f);
        }
        // 位置 1 时 cos 改变
        float[] cos1 = attn.rope().cosAt(1);
        assertFalse(Math.abs(cos1[0] - 1f) < 1e-6f);
    }

    @Test
    void ropeDimMatchesConfig() {
        MlaConfig c = MlaConfig.tiny();
        LatentAttention attn = new LatentAttention(c, 16L);
        assertEquals(c.qkRopeHeadDim(), attn.rope().dim());
    }
}
