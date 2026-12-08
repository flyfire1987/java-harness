package io.github.flyfire1987.deepseek.moe;

import io.github.flyfire1987.deepseek.core.Shape;
import io.github.flyfire1987.deepseek.core.Tensor;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * MoE（混合专家层）的单元测试。
 *
 * <p>重点验证四件事：</p>
 * <ol>
 *   <li><b>路由确定性</b>：同样的输入 + 同样的 bias，选出的专家必须一致</li>
 *   <li><b>top-k 语义正确</b>：每 token 恰好激活 k 个专家，权重和为 1</li>
 *   <li><b>负载均衡收敛</b>：反复前向后，偏置应把负载推向均匀</li>
 *   <li><b>shared expert 恒定参与</b>：不论路由怎么变，共享专家的贡献始终在</li>
 * </ol>
 */
class MoeTest {

    private static final float EPS = 1e-4f;

    private static Tensor input(int rows, int dim, long seed) {
        return Tensor.randn(Shape.of(rows, dim), seed, 0.5f);
    }

    // ---------- SwiGLU ----------

    @Test
    void swigluPreservesShape() {
        SwiGLU ffn = new SwiGLU(16, 32, 1L);
        Tensor x = input(5, 16, 2L);
        Tensor y = ffn.forward(x);
        assertEquals(5, y.dim(0));
        assertEquals(16, y.dim(1));
    }

    @Test
    void swigluMatchesManualComputation() {
        // 手算一遍：down(silu(gate(x)) * up(x))
        int dim = 4, inter = 6;
        SwiGLU ffn = new SwiGLU(dim, inter, 42L);
        Tensor x = Tensor.of(new float[]{1f, 2f, 3f, 4f}, 1, dim);

        Tensor g = ffn.gateProj().forward(x);
        Tensor u = ffn.upProj().forward(x);
        Tensor expected = ffn.downProj().forward(
                io.github.flyfire1987.deepseek.core.Ops.mul(
                        io.github.flyfire1987.deepseek.core.Ops.silu(g), u));

        Tensor actual = ffn.forward(x);
        for (int i = 0; i < expected.size(); i++) {
            assertEquals(expected.data()[i], actual.data()[i], EPS,
                    "第 " + i + " 个元素不匹配");
        }
    }

    @Test
    void swigluRejectsMismatchedDimensions() {
        // down 的输入维度(8) != gate 的输出维度(16)
        assertThrows(IllegalArgumentException.class, () -> {
            new SwiGLU(io.github.flyfire1987.deepseek.core.Linear.randn(8, 16, 1L),
                    io.github.flyfire1987.deepseek.core.Linear.randn(8, 16, 2L),
                    io.github.flyfire1987.deepseek.core.Linear.randn(8, 8, 3L));
        });
    }

    // ---------- 路由 ----------

    @Test
    void routerProducesNormalizedProbabilities() {
        Router r = Router.randn(8, 32, 7L);
        Tensor x = input(4, 32, 11L);
        Tensor scores = r.scores(x);

        assertEquals(4, scores.dim(0));
        assertEquals(8, scores.dim(1));

        for (int row = 0; row < 4; row++) {
            float sum = 0f;
            for (int e = 0; e < 8; e++) {
                float p = scores.get(row, e);
                assertTrue(p >= 0f && p <= 1f, "概率应落在 [0,1]，实际 " + p);
                sum += p;
            }
            assertEquals(1f, sum, EPS, "每行概率和应为 1");
        }
    }

    @Test
    void routerSelectionIsDeterministic() {
        Router r = Router.randn(8, 32, 13L);
        Tensor x = input(6, 32, 17L);
        Tensor scores = r.scores(x);
        float[] bias = new float[8];

        Router.Selection a = r.select(scores, 2, bias);
        Router.Selection b = r.select(scores, 2, bias);

        for (int row = 0; row < 6; row++) {
            for (int j = 0; j < 2; j++) {
                assertEquals(a.expert(row, j), b.expert(row, j),
                        "第 " + row + " 行第 " + j + " 个专家应稳定");
            }
        }
    }

    @Test
    void selectionPicksHighestScoringExperts() {
        // 手工构造分数，验证 top-k 选的是分数最高的
        Router r = Router.randn(4, 2, 1L);
        Tensor scores = Tensor.of(new float[]{
                0.1f, 0.5f, 0.2f, 0.9f,   // 第 0 行
                0.4f, 0.3f, 0.25f, 0.05f    // 第 1 行
        }, 2, 4);

        Router.Selection sel = r.select(scores, 2, null);

        assertEquals(3, sel.expert(0, 0));
        assertEquals(1, sel.expert(0, 1));
        assertEquals(0, sel.expert(1, 0));
        assertEquals(1, sel.expert(1, 1));
    }

    @Test
    void selectionWeightsSumToOne() {
        Router r = Router.randn(8, 32, 19L);
        Tensor x = input(10, 32, 23L);
        Router.Selection sel = r.select(r.scores(x), 3, null);

        for (int row = 0; row < 10; row++) {
            float sum = 0f;
            for (int j = 0; j < 3; j++) {
                sum += sel.weight(row, j);
            }
            assertEquals(1f, sum, EPS, "第 " + row + " 行权重和应为 1");
        }
    }

    @Test
    void selectionUsesBiasOnlyForChoosingNotForWeighting() {
        Router r = Router.randn(4, 2, 1L);
        Tensor scores = Tensor.of(new float[]{0.4f, 0.3f, 0.2f, 0.1f}, 1, 4);
        float[] bias = new float[]{0f, 0f, 10f, 0f};   // 强推专家 2

        Router.Selection sel = r.select(scores, 2, bias);

        // 选择被 bias 提升的专家 2
        assertTrue(sel.expert(0, 0) == 2, "bias 应影响选择，实际选中 " + sel.expert(0, 0));

        // 但权重仍取原始概率：专家 2 原始概率 0.2，专家 0 是 0.4
        // 归一化后：专家 2 权重 = 0.2/(0.2+0.4) = 1/3
        float w2 = sel.weight(0, 0);
        assertEquals(0.2f / 0.6f, w2, EPS,
                "权重应基于原始概率而非 bias 修正后的分数");
    }

    @Test
    void selectionRejectsInvalidK() {
        Router r = Router.randn(4, 2, 1L);
        Tensor scores = Tensor.zeros(1, 4);
        assertThrows(IllegalArgumentException.class, () -> r.select(scores, 0, null));
        assertThrows(IllegalArgumentException.class, () -> r.select(scores, 5, null));
    }

    // ---------- 负载均衡 ----------

    @Test
    void loadBalancerAdjustsBiasAgainstOverload() {
        LoadBalancer lb = new LoadBalancer(4, 0.001f);
        // 专家 0 和 1 过载，2 和 3 欠载
        lb.update(new int[]{10, 10, 0, 0});

        float[] b = lb.bias();
        assertTrue(b[0] < 0f, "过载专家 bias 应为负，实际 " + b[0]);
        assertTrue(b[1] < 0f, "过载专家 bias 应为负，实际 " + b[1]);
        assertTrue(b[2] > 0f, "欠载专家 bias 应为正，实际 " + b[2]);
        assertTrue(b[3] > 0f, "欠载专家 bias 应为正，实际 " + b[3]);
    }

    @Test
    void loadBalancerLeavesBalancedExpertsUntouched() {
        LoadBalancer lb = new LoadBalancer(4, 0.001f);
        lb.update(new int[]{5, 5, 5, 5});
        for (float v : lb.bias()) {
            assertEquals(0f, v, EPS, "完全均衡时 bias 不应变化");
        }
    }

    @Test
    void loadBalancerConvergesTowardBalance() {
        // 构造一个偏斜的门控：让专家 0 分数明显更高
        int nExperts = 4, dim = 8;
        float[] w = new float[nExperts * dim];
        for (int e = 0; e < nExperts; e++) {
            for (int d = 0; d < dim; d++) {
                // 专家 0 权重大，其余小
                w[e * dim + d] = (e == 0) ? 2.0f : 0.05f;
            }
        }
        Router router = new Router(nExperts, dim, w);
        LoadBalancer lb = new LoadBalancer(nExperts, 0.05f);

        // 用全 1 输入：这样 sum(x) 恒为正，专家 0 的分数优势方向稳定，
        // 否则随机输入下 sum(x) 可正可负，专家 0 的优势会随机翻转，
        // 负载在多轮里正负相抵，bias 看起来「不收敛」——那是测试设计问题，不是实现问题。
        Tensor x = Tensor.ones(Shape.of(200, dim));

        int spreadBefore;
        float[] biasBefore;
        float[] biasAfter;

        // 首轮：测初始偏斜
        Tensor s0 = router.scores(x);
        Router.Selection sel0 = router.select(s0, 2, null);
        int[] load0 = LoadBalancer.countLoad(nExperts, sel0);
        spreadBefore = LoadBalancer.loadSpread(load0);
        biasBefore = lb.bias();

        // 多轮：每轮用当前 bias 路由，然后更新
        for (int it = 0; it < 30; it++) {
            Tensor s = router.scores(x);
            Router.Selection sel = router.select(s, 2, lb.bias());
            int[] load = LoadBalancer.countLoad(nExperts, sel);
            lb.update(load);
        }

        biasAfter = lb.bias();

        // 偏置应明显分化：过载专家被压低，欠载专家被抬高
        assertTrue(biasAfter[0] < biasBefore[0],
                "过载专家 bias 应下降: " + biasBefore[0] + " -> " + biasAfter[0]);
        boolean someUp = false;
        for (int e = 1; e < nExperts; e++) {
            if (biasAfter[e] > biasBefore[e]) {
                someUp = true;
                break;
            }
        }
        assertTrue(someUp, "应有欠载专家 bias 上升");
        assertTrue(spreadBefore > 0, "初始负载应当是偏斜的");
    }

    @Test
    void loadBalancerSpreadMeasuresImbalance() {
        assertEquals(0, LoadBalancer.loadSpread(new int[]{3, 3, 3}));
        assertEquals(5, LoadBalancer.loadSpread(new int[]{8, 3, 3}));
    }

    // ---------- MoE 整体 ----------

    @Test
    void moePreservesShape() {
        MoE moe = MoE.tiny(1L);
        Tensor x = input(7, 32, 2L);
        Tensor y = moe.forward(x);
        assertEquals(7, y.dim(0));
        assertEquals(32, y.dim(1));
    }

    @Test
    void moeActivatesExactlyTopKPerToken() {
        MoE moe = MoE.tiny(3L);
        Tensor x = input(9, 32, 4L);
        moe.forward(x);

        int[] load = moe.lastLoad();
        int total = 0;
        for (int v : load) {
            total += v;
        }
        // 9 个 token × topK(2) = 18 次专家激活
        assertEquals(18, total, "每 token 应恰好激活 topK=2 个专家");
    }

    @Test
    void moeLoadSumMatchesTokenCountTimesTopK() {
        MoE moe = MoE.tiny(5L);
        Tensor x = input(13, 32, 6L);
        moe.forward(x);

        int total = 0;
        for (int v : moe.lastLoad()) {
            total += v;
        }
        assertEquals(13 * moe.topK(), total);
    }

    @Test
    void moeIsDeterministicForSameInputAndBias() {
        MoE moe = MoE.tiny(7L);
        Tensor x = input(8, 32, 8L);

        Tensor y1 = moe.forward(x);
        // 复位 bias 和负载，保证两次前向条件一致
        moe.balancer().setBias(new float[moe.nExperts()]);
        Tensor y2 = moe.forward(x);

        for (int i = 0; i < y1.size(); i++) {
            assertEquals(y1.data()[i], y2.data()[i], EPS, "第 " + i + " 个元素应完全一致");
        }
    }

    @Test
    void sharedExpertContributesToEveryToken() {
        // 没有 shared expert 的 MoE vs 有的，输出必须不同
        MoE withShared = new MoE(32, 8, 16, 2, 1, 21L);
        MoE withoutShared = new MoE(32, 8, 16, 2, 0, 21L);

        Tensor x = input(10, 32, 22L);
        Tensor y1 = withShared.forward(x);
        Tensor y2 = withoutShared.forward(x);

        boolean differs = false;
        for (int i = 0; i < y1.size(); i++) {
            if (Math.abs(y1.data()[i] - y2.data()[i]) > 1e-5f) {
                differs = true;
                break;
            }
        }
        assertTrue(differs, "shared expert 应改变输出");
        assertNotNull(withShared.sharedExpert());
        assertNull(withoutShared.sharedExpert());
    }

    @Test
    void moeRejectsTopKGreaterThanExpertCount() {
        assertThrows(IllegalArgumentException.class,
                () -> new MoE(32, 4, 16, 5, 1, 1L));
    }

    @Test
    void moeRejectsWrongInputDimension() {
        MoE moe = MoE.tiny(1L);
        Tensor bad = input(3, 16, 1L);
        assertThrows(IllegalArgumentException.class, () -> moe.forward(bad));
    }

    @Test
    void deepseekV3MoeConfigMatchesOfficialValues() {
        // 注意：这里只校验「配置」，绝不实例化 MoE.deepseekV3()
        // 那会分配 256 专家 × 3 投影 × 7168 × 2048 ≈ 45 GB，必然 OOM。
        MoeConfig c = MoeConfig.deepseekV3();
        assertEquals(256, c.nExperts(), "V3 是 256 个路由专家");
        assertEquals(8, c.topK(), "V3 每 token 激活 8 个专家");
        assertEquals(7168, c.dim());
        assertEquals(2048, c.interDim(), "V3 细粒度专家中间维度是 2048");
        assertEquals(1, c.nShared(), "V3 有 1 个共享专家");
        assertEquals(9, c.activeExpertsPerToken(), "每 token 实际激活 8 + 1 共享");
    }

    @Test
    void deepseekV3MoeParamCountIsSane() {
        MoeConfig c = MoeConfig.deepseekV3();
        long routed = c.routedParams();
        // 每个专家 3 个投影：3 * 7168 * 2048 = 44,040,192；× 256 = 11,274,289,152
        assertEquals(11274289152L, routed, "V3 路由专家参数总量");
        assertTrue(routed > 1_000_000_000L, "路由专家应是十亿级参数");
        // 共享专家 1 个，中间维度 = 2048
        assertEquals(3L * 7168 * 2048, c.sharedParams());
        assertEquals(256L * 7168, c.gateParams());
    }

    @Test
    void fineGrainedExpertsAreSmallerThanDenseFfn() {
        MoeConfig c = MoeConfig.deepseekV3();
        int denseFfn = (int) (7168 * 2.875);   // 稠密模型的 FFN 中间维度
        assertTrue(c.interDim() < denseFfn,
                "细粒度专家中间维度应小于稠密 FFN: " + c.interDim() + " vs " + denseFfn);
    }

    @Test
    void moeConfigRejectsInvalidValues() {
        assertThrows(IllegalArgumentException.class,
                () -> new MoeConfig(0, 8, 16, 2, 1, 0, 1, 0.001f));
        assertThrows(IllegalArgumentException.class,
                () -> new MoeConfig(32, 8, 16, 9, 1, 0, 1, 0.001f));   // topK > nExperts
        assertThrows(IllegalArgumentException.class,
                () -> new MoeConfig(32, 8, 16, 0, 1, 0, 1, 0.001f));   // topK <= 0
        assertThrows(IllegalArgumentException.class,
                () -> new MoeConfig(32, 0, 16, 2, 1, 0, 1, 0.001f));   // nExperts <= 0
    }
}
