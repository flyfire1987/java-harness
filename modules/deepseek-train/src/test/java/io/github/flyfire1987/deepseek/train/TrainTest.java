package io.github.flyfire1987.deepseek.train;

import io.github.flyfire1987.deepseek.core.Shape;
import io.github.flyfire1987.deepseek.core.Tensor;
import io.github.flyfire1987.deepseek.moe.Router;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * deepseek-train（训练脚手架）的单元测试。
 *
 * <p>重点验证五件事：</p>
 * <ol>
 *   <li><b>AdamW 收敛</b>：对二次目标做梯度下降，参数应收敛到极小点</li>
 *   <li><b>解耦衰减</b>：衰减力度与梯度大小无关（固定比例收缩）</li>
 *   <li><b>LR schedule 形状</b>：warmup 线性升、之后 cosine 单调降到终点</li>
 *   <li><b>GRPO 优势归一化</b>：组内均值为 0、方差为 1、全同奖励时为 0</li>
 *   <li><b>SFT 数据掩码</b>：只在 assistant 段计损失，EOS 计入</li>
 *   <li><b>无辅助损失均衡</b>：训练侧偏置更新把负载推向均匀</li>
 * </ol>
 */
class TrainTest {

    private static final float EPS = 1e-4f;

    // ==============================================================
    // AdamW
    // ==============================================================

    @Test
    void adamwConvergesOnQuadratic() {
        // 目标：minimize 0.5 * sum((x - 1)^2)，梯度就是 (x - 1)
        AdamW opt = new AdamW(0.1f, 0.9f, 0.999f, 1e-8f, 0f);
        float[] p = {5f, -3f, 0.5f};
        float[] g = new float[3];

        float start = sumAbs(p);
        for (int step = 0; step < 500; step++) {
            for (int i = 0; i < p.length; i++) {
                g[i] = p[i] - 1f;
            }
            opt.step("w", p, g);
        }
        float end = sumAbs(p);

        assertTrue(end < start, "参数应收敛，实际 " + start + " -> " + end);
        for (int i = 0; i < p.length; i++) {
            assertEquals(1f, p[i], 0.05f, "第 " + i + " 个参数应收敛到 1");
        }
    }

    @Test
    void adamwBiasCorrectionHandlesFirstStep() {
        // 第一步：m1 = (1-b1)g, v1 = (1-b2)g^2, 偏差修正后 m̂ = g, v̂ = g^2
        // 于是更新量 = lr * g / (|g| + eps) ≈ lr * sign(g)
        AdamW opt = new AdamW(0.1f, 0.9f, 0.999f, 1e-8f, 0f);
        float[] p = {0f};
        opt.step("w", p, new float[]{2f});
        assertEquals(-0.1f, p[0], 1e-3f, "第一步应近似走满 lr 的步长");
    }

    @Test
    void adamwDecoupledDecayIsIndependentOfGradientScale() {
        // 零梯度时，参数只被衰减项拉动：p ← p(1 - lr*wd)
        AdamW opt = new AdamW(0.1f, 0.9f, 0.999f, 1e-8f, 0.5f);
        float[] p = {2f};
        opt.step("w", p, new float[]{0f});
        assertEquals(2f * (1f - 0.1f * 0.5f), p[0], 1e-5f,
                "零梯度下参数应按固定比例收缩");

        // 换成很大的梯度，衰减比例不变（衰减不经过自适应归一化）
        AdamW opt2 = new AdamW(0.1f, 0.9f, 0.999f, 1e-8f, 0.5f);
        float[] p2 = {2f};
        opt2.step("w", p2, new float[]{1000f});
        float decayOnly = 2f * 0.1f * 0.5f;
        // 更新 = lr*(m̂/(√v̂+eps) + wd*p)，第一步 m̂/(√v̂+eps) ≈ 1
        float expected = 2f - 0.1f * (1f + 0.5f * 2f);
        assertEquals(expected, p2[0], 1e-3f);
        assertTrue(decayOnly > 0);
    }

    @Test
    void adamwKeepsSeparateStatePerParameter() {
        AdamW opt = new AdamW(0.1f, 0.9f, 0.999f, 1e-8f, 0f);
        float[] a = {1f};
        float[] b = {1f};
        opt.step("a", a, new float[]{1f});
        opt.step("b", b, new float[]{1f});
        assertEquals(2, opt.numStates());
        assertEquals(1, opt.stepCount("a"));
        assertEquals(1, opt.stepCount("b"));

        // 只更新 a，b 的步数不应推进
        opt.step("a", a, new float[]{1f});
        assertEquals(2, opt.stepCount("a"));
        assertEquals(1, opt.stepCount("b"));
    }

    @Test
    void adamwRejectsBadArguments() {
        assertThrows(IllegalArgumentException.class, () -> new AdamW(0f, 0.9f, 0.999f, 1e-8f, 0f));
        assertThrows(IllegalArgumentException.class, () -> new AdamW(0.1f, 1.5f, 0.999f, 1e-8f, 0f));
        assertThrows(IllegalArgumentException.class, () -> new AdamW(0.1f, 0.9f, 0.999f, 0f, 0f));
        assertThrows(IllegalArgumentException.class, () -> new AdamW(0.1f, 0.9f, 0.999f, 1e-8f, -1f));

        AdamW opt = new AdamW(0.1f, 0.9f, 0.999f, 1e-8f, 0f);
        assertThrows(IllegalArgumentException.class,
                () -> opt.step("w", new float[]{1f, 2f}, new float[]{1f}));
    }

    @Test
    void adamwTensorOverloadMatchesArrayOverload() {
        AdamW o1 = new AdamW(0.1f, 0.9f, 0.999f, 1e-8f, 0.01f);
        AdamW o2 = new AdamW(0.1f, 0.9f, 0.999f, 1e-8f, 0.01f);
        float[] a = {0.5f, -1.2f, 3f};
        float[] b = {0.5f, -1.2f, 3f};
        Tensor g = Tensor.of(new float[]{0.1f, 0.2f, -0.3f}, 3);
        o1.step("w", a, g.data());
        // Tensor.of 不复制底层数组，所以 o2 会就地改 b——两条路径应给出同样的结果
        o2.step("w", Tensor.of(b, 3), g);
        for (int i = 0; i < a.length; i++) {
            assertEquals(a[i], b[i], EPS);
        }
    }

    // ==============================================================
    // Schedule
    // ==============================================================

    @Test
    void scheduleWarmsUpLinearly() {
        Schedule s = new Schedule(1.0f, 0f, 10, 100);
        assertEquals(0f, s.lrAt(0), EPS);
        assertEquals(0.1f, s.lrAt(1), EPS);
        assertEquals(0.5f, s.lrAt(5), EPS);
        assertEquals(1.0f, s.lrAt(10), EPS, "预热结束时应达到峰值");
    }

    @Test
    void scheduleDecaysMonotonicallyAfterWarmup() {
        Schedule s = new Schedule(1.0f, 0f, 10, 110);
        float prev = s.lrAt(10);
        for (int step = 11; step <= 110; step++) {
            float cur = s.lrAt(step);
            assertTrue(cur <= prev + EPS, "第 " + step + " 步学习率不应上升: " + cur + " > " + prev);
            prev = cur;
        }
        assertEquals(0f, s.lrAt(110), EPS, "衰减终点应等于 lrMin");
    }

    @Test
    void scheduleIsBoundedByMaxAndMin() {
        Schedule s = new Schedule(2e-4f, 1e-5f, 20, 200);
        for (int step = 0; step <= 200; step++) {
            float lr = s.lrAt(step);
            assertTrue(lr <= 2e-4f + EPS, "超出峰值: " + lr);
            assertTrue(lr >= 1e-5f - EPS, "低于谷值: " + lr);
        }
    }

    @Test
    void scheduleCurveHasExpectedLengthAndShape() {
        Schedule s = new Schedule(1.0f, 0f, 5, 50);
        float[] curve = s.curve();
        assertEquals(50, curve.length);
        assertEquals(0f, curve[0], EPS);
        assertEquals(1.0f, curve[5], EPS);
        // 与 HF 的 get_cosine_schedule_with_warmup 一致：曲线覆盖 step 0..N-1，
        // 精确的 lrMin 在 step == N 处取到
        assertEquals(0f, s.lrAt(50), EPS);
        assertTrue(curve[49] < 1e-2f, "最后一步应已接近谷值，实际 " + curve[49]);
    }

    @Test
    void scheduleRejectsBadArguments() {
        assertThrows(IllegalArgumentException.class, () -> new Schedule(0f, 10, 100));
        assertThrows(IllegalArgumentException.class, () -> new Schedule(1f, 0f, -1, 100));
        assertThrows(IllegalArgumentException.class, () -> new Schedule(1f, 0f, 10, 0));
        assertThrows(IllegalArgumentException.class, () -> new Schedule(1f, 2f, 10, 100));
        assertThrows(IllegalArgumentException.class, () -> new Schedule(1f, 0f, 10, 100).lrAt(-1));
    }

    // ==============================================================
    // GRPO
    // ==============================================================

    @Test
    void grpoAdvantagesAreZeroMeanUnitVariance() {
        GRPO g = GRPO.tiny();
        float[] rewards = {0f, 1f, 2f, 3f};
        float[] adv = g.advantages(rewards);

        double mean = 0;
        for (float a : adv) {
            mean += a;
        }
        mean /= adv.length;
        assertEquals(0.0, mean, 1e-4, "组内优势均值应为 0");

        double var = 0;
        for (float a : adv) {
            var += (a - mean) * (a - mean);
        }
        var /= adv.length;
        assertEquals(1.0, var, 1e-3, "组内优势方差应为 1");
    }

    @Test
    void grpoAdvantagesAreAllZeroWhenRewardsAreEqual() {
        GRPO g = GRPO.tiny();
        float[] adv = g.advantages(new float[]{0.5f, 0.5f, 0.5f, 0.5f});
        for (float a : adv) {
            assertEquals(0f, a, 1e-6f, "奖励全相同时不应产生梯度信号");
        }
    }

    @Test
    void grpoAdvantagesPreserveRanking() {
        GRPO g = GRPO.tiny();
        float[] adv = g.advantages(new float[]{0.1f, 0.9f, 0.3f, 0.7f});
        assertTrue(adv[1] > adv[3], "最高奖励应有最高优势");
        assertTrue(adv[3] > adv[2], "次高奖励优势应更高");
        assertTrue(adv[2] > adv[0], "最低奖励应有最低优势");
    }

    @Test
    void grpoRejectsWrongGroupSize() {
        GRPO g = GRPO.tiny();
        assertThrows(IllegalArgumentException.class, () -> g.advantages(new float[]{1f, 2f}));
        assertThrows(IllegalArgumentException.class, () -> GRPO.tiny().loss(
                new float[2], new float[2], new float[2]));
    }

    @Test
    void grpoLossIsNegativeWhenAdvantagePositiveAndRatioOne() {
        GRPO g = GRPO.tiny();
        // ratio = 1（新旧策略相同），优势全为正 → 损失为负（鼓励加大概率）
        float[] adv = {1f, 1f, 1f, 1f};
        GRPO.Loss loss = g.loss(new float[4], new float[4], adv);
        assertEquals(-1f, loss.policyLoss(), 1e-5f);
        assertEquals(0f, loss.kl(), 1e-6f, "无参考策略时 KL 应为 0");
    }

    @Test
    void grpoLossClipsLargeRatio() {
        GRPO g = new GRPO(4, 0f, 0.2f);
        // ratio 很大：被裁剪到 1+eps
        float[] oldLp = {0f, 0f, 0f, 0f};
        float[] newLp = {(float) Math.log(10f), 0f, 0f, 0f};
        float[] adv = {1f, 1f, 1f, 1f};
        GRPO.Loss loss = g.loss(oldLp, newLp, adv);
        // 第 0 条被裁剪：(1+eps)*1 = 1.2，其余 ratio=1 → 1
        // policy = -(1.2 + 1 + 1 + 1)/4 = -1.05
        assertEquals(-1.05f, loss.policyLoss(), 1e-4f);
        assertEquals(0.25f, loss.clipFraction(), 1e-6f, "应有 1/4 的样本被裁剪");
    }

    @Test
    void grpoKlPenaltyUsesK3Estimator() {
        GRPO g = new GRPO(4, 0.04f, 0.2f);
        float[] oldLp = {0f, 0f, 0f, 0f};
        float[] newLp = {(float) Math.log(2f), 0f, 0f, 0f};
        float[] refLp = {0f, 0f, 0f, 0f};
        float[] adv = {0f, 0f, 0f, 0f};
        GRPO.Loss loss = g.loss(oldLp, newLp, refLp, adv);
        // k3: ratio - 1 - log(ratio) = 2 - 1 - log(2)
        // KL 是组内平均：只有第 0 条有非零 KL，其余三条 ratio=1 → KL=0
        float expectedKl = (2f - 1f - (float) Math.log(2f)) / 4f;
        assertEquals(expectedKl, loss.kl(), 1e-5f);
        assertEquals(loss.policyLoss() + 0.04f * loss.kl(), loss.loss(), 1e-5f);
    }

    @Test
    void grpoSequenceLogProbMatchesManualSum() {
        // logits = [[0, 0], [0, 0]] → 均匀分布，每个 token 的 log prob = -log(2)
        Tensor logits = Tensor.zeros(2, 2);
        float lp = GRPO.sequenceLogProb(logits, new int[]{0, 1});
        assertEquals(-Math.log(2f) * 2f, lp, 1e-5f);
    }

    @Test
    void grpoLogSoftmaxRowsSumToOneInProbSpace() {
        Tensor logits = Tensor.of(new float[]{0f, 1f, 2f, 10f}, 1, 4);
        Tensor logProbs = GRPO.logSoftmax(logits);
        double sumExp = 0;
        for (float v : logProbs.data()) {
            sumExp += Math.exp(v);
        }
        assertEquals(1.0, sumExp, 1e-5);
    }

    @Test
    void grpoRejectsOutOfRangeToken() {
        Tensor logits = Tensor.zeros(2, 3);
        assertThrows(IllegalArgumentException.class,
                () -> GRPO.sequenceLogProb(logits, new int[]{0, 7}));
    }

    // ==============================================================
    // SFTData
    // ==============================================================

    @Test
    void sftMaskOnlyCoversAssistantTurns() {
        SFTData.Tokenizer tok = s -> {
            // 每个字符一个 token，便于精确预期
            int[] r = new int[s.length()];
            for (int i = 0; i < s.length(); i++) {
                r[i] = s.charAt(i);
            }
            return r;
        };
        SFTData.Example ex = SFTData.singleTurn("ab", "cd", 99);
        SFTData.Flat flat = ex.flatten(tok);

        assertEquals(5, flat.length(), "2 个 prompt + 2 个 answer + 1 个 EOS");
        assertArrayEquals(new int[]{'a', 'b', 'c', 'd', 99}, flat.tokens());
        assertArrayEquals(new int[]{0, 0, 1, 1, 1}, flat.lossMask(),
                "prompt 不计损失，answer 与 EOS 计损失");
        assertEquals(3, flat.supervisedCount());
    }

    @Test
    void sftHandlesMultiTurnConversation() {
        SFTData.Tokenizer tok = s -> new int[]{s.length()};
        SFTData.Example ex = new SFTData.Example(7)
                .add("user", "hi")
                .add("assistant", "yo")
                .add("user", "ok")
                .add("assistant", "bye");
        SFTData.Flat flat = ex.flatten(tok);
        assertEquals(5, flat.length());
        assertArrayEquals(new int[]{0, 1, 0, 1, 1}, flat.lossMask());
        assertEquals(7, flat.tokens()[4]);
    }

    // ==============================================================
    // AuxLossFreeBalancer（训练侧）
    // ==============================================================

    @Test
    void auxBalancerUpdatesBiasAwayFromOverloadedExperts() {
        AuxLossFreeBalancer b = AuxLossFreeBalancer.tiny();
        assertEquals(8, b.nExperts());

        // 专家 0 严重过载，1~7 欠载
        int[] load = new int[8];
        load[0] = 100;
        b.update(load);

        float[] bias = b.bias();
        assertTrue(bias[0] < 0f, "过载专家的偏置应被压低，实际 " + bias[0]);
        for (int i = 1; i < 8; i++) {
            assertTrue(bias[i] > 0f, "欠载专家的偏置应被抬高，实际 " + bias[i]);
        }
    }

    @Test
    void auxBalancerConvergesToEvenLoad() {
        AuxLossFreeBalancer b = new AuxLossFreeBalancer(4, 0.1f);
        Router router = Router.randn(4, 16, 5L);
        Tensor x = Tensor.ones(8, 16);   // 用全 1 输入保证符号确定

        int spreadBefore = Integer.MAX_VALUE;
        int spreadAfter = Integer.MAX_VALUE;
        for (int iter = 0; iter < 50; iter++) {
            Tensor scores = router.scores(x);
            Router.Selection sel = router.select(scores, 1, b.bias());
            int[] load = io.github.flyfire1987.deepseek.moe.LoadBalancer
                    .countLoad(4, sel);
            if (iter == 0) {
                spreadBefore = AuxLossFreeBalancer.loadSpread(load);
            }
            b.update(sel);
            if (iter == 49) {
                spreadAfter = AuxLossFreeBalancer.loadSpread(load);
            }
        }
        assertTrue(spreadAfter <= spreadBefore,
                "均衡后负载差不应变大: " + spreadBefore + " -> " + spreadAfter);
    }

    @Test
    void auxBalancerCountsTokensAndAssignments() {
        AuxLossFreeBalancer b = AuxLossFreeBalancer.tiny();
        Router router = Router.randn(8, 16, 3L);
        Tensor x = Tensor.randn(Shape.of(5, 16), 9L);
        Tensor scores = router.scores(x);
        Router.Selection sel = router.select(scores, 2, b.bias());
        b.update(sel);

        assertEquals(5, b.totalTokens());
        assertEquals(10, b.totalAssignments(), "5 个 token × 每 token 2 个专家");
    }

    @Test
    void auxBalancerBiasOnlyChangesSelectionNotWeights() {
        // 训练侧的均衡偏置不应改变专家的「权重多少」
        AuxLossFreeBalancer b = AuxLossFreeBalancer.tiny();
        Router router = Router.randn(8, 16, 11L);
        Tensor x = Tensor.randn(Shape.of(4, 16), 13L);
        Tensor scores = router.scores(x);

        Router.Selection plain = router.select(scores, 2, null);
        Router.Selection biased = router.select(scores, 2, b.bias());
        for (int r = 0; r < 4; r++) {
            float sumPlain = 0;
            float sumBiased = 0;
            for (int j = 0; j < 2; j++) {
                sumPlain += plain.weight(r, j);
                sumBiased += biased.weight(r, j);
            }
            assertEquals(1f, sumPlain, 1e-5f);
            assertEquals(1f, sumBiased, 1e-5f);
        }
    }

    // ==============================================================
    // 辅助
    // ==============================================================

    private static float sumAbs(float[] a) {
        float s = 0;
        for (float x : a) {
            s += Math.abs(x);
        }
        return s;
    }
}
