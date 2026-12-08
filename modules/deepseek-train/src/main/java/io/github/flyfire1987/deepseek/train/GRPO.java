package io.github.flyfire1987.deepseek.train;

import io.github.flyfire1987.deepseek.core.Ops;
import io.github.flyfire1987.deepseek.core.Shape;
import io.github.flyfire1987.deepseek.core.Tensor;

/**
 * GRPO（Group Relative Policy Optimization）——DeepSeek-R1 的强化学习算法。
 *
 * <p><b>它替代了什么</b>：PPO 需要训练一个额外的「价值网络」估计每个状态的
 * 期望回报（value），而价值网络本身难训、要吃大量显存、还容易不稳定。
 * GRPO 的做法是：<b>同一个问题采样一组回答（group），
 * 用组内回答的相对好坏当优势（advantage）</b>，完全不需要价值网络。</p>
 *
 * <p><b>核心流程</b>：</p>
 * <pre>
 *   1. 对每条 prompt 采样 G 个回答（temperature &gt; 0）
 *   2. 用 reward model / 规则给每个回答打分 r₁..r_G
 *   3. 组内归一化算优势：
 *        A_i = (r_i − mean(r)) / std(r)
 *   4. 用 PPO 式 clipped surrogate 更新策略（可选 KL 惩罚）
 * </pre>
 *
 * <p><b>损失函数</b>（单个 group 内 G 条回答）：</p>
 * <pre>
 *   ratio_i = π_θ(y_i|·) / π_old(y_i|·)  （用 log 概率差算）
 *   L_i = −min( ratio_i·A_i , clip(ratio_i, 1−ε, 1+ε)·A_i )
 *   L   = (1/G)·Σ L_i  +  β·KL(π_θ ‖ π_ref)
 * </pre>
 *
 * <p><b>为什么优势归一化很重要</b>：同一个 group 里如果所有回答奖励都差不多
 * （比如都是 0.5），那标准化后的优势全是 0，这个 group 对梯度没有贡献。
 * 归一化把「相对好坏」放大到单位尺度，奖励绝对值的大小被消掉，
 * 只有<b>组内的相对差异</b>起作用——这正是 R1 那种「推理对了奖励高、
 * 错了奖励低」的直接偏好优化（DPO-like）的味道。</p>
 *
 * <p><b>KL 惩罚</b>用 k3 估计量：
 * {@code KL ≈ ratio − 1 − log(ratio)}，
 * 这样只需要「当前策略」和「参考策略」的 log 概率，不需要额外的 KL 网络。</p>
 *
 * <p>DeepSeek-R1 论文里的超参：{@code G = 64} 个回答一组、
 * KL 系数 {@code β = 0.04}、{@code ε = 0.2}。</p>
 */
public final class GRPO {

    private final int groupSize;
    private final float klCoefficient;
    private final float clipEpsilon;

    /**
     * @param groupSize    每个问题采样多少个回答（G）
     * @param klCoefficient KL 惩罚系数 β
     * @param clipEpsilon  PPO 裁剪范围 ε
     */
    public GRPO(int groupSize, float klCoefficient, float clipEpsilon) {
        if (groupSize < 2) {
            throw new IllegalArgumentException("group size 至少为 2（否则无法做组内比较）: "
                    + groupSize);
        }
        if (klCoefficient < 0f) {
            throw new IllegalArgumentException("KL 系数不能为负: " + klCoefficient);
        }
        if (!(clipEpsilon > 0f)) {
            throw new IllegalArgumentException("裁剪范围必须为正: " + clipEpsilon);
        }
        this.groupSize = groupSize;
        this.klCoefficient = klCoefficient;
        this.clipEpsilon = clipEpsilon;
    }

    /** DeepSeek-R1 风格默认：G=64, β=0.04, ε=0.2。 */
    public static GRPO deepseekR1() {
        return new GRPO(64, 0.04f, 0.2f);
    }

    /** 单测用的小 group。 */
    public static GRPO tiny() {
        return new GRPO(4, 0.04f, 0.2f);
    }

    public int groupSize() {
        return groupSize;
    }

    public float klCoefficient() {
        return klCoefficient;
    }

    public float clipEpsilon() {
        return clipEpsilon;
    }

    // ------------------------------------------------------------------
    // 优势归一化
    // ------------------------------------------------------------------

    /**
     * 组内相对优势：{@code A_i = (r_i − mean(r)) / (std(r) + ε)}。
     *
     * <p><b>标准差用总体标准差（除以 G 而不是 G−1）</b>，
     * 因为整组就是一个「样本」，不是在估计某个更大总体的方差。</p>
     *
     * <p><b>全部奖励相同时 std = 0</b>：此时整组无相对差异，
     * 优势全部为 0（不产生梯度）。这里除以 {@code (std + eps)} 而不是
     * 直接除 std，避免 0/0。</p>
     *
     * @param rewards 一组奖励，长度必须等于 groupSize
     * @return 优势数组，长度与 rewards 相同
     */
    public float[] advantages(float[] rewards) {
        if (rewards.length != groupSize) {
            throw new IllegalArgumentException("奖励个数应为 " + groupSize
                    + " 实际 " + rewards.length);
        }
        double sum = 0;
        for (float r : rewards) {
            sum += r;
        }
        double mean = sum / rewards.length;
        double var = 0;
        for (float r : rewards) {
            double d = r - mean;
            var += d * d;
        }
        double std = Math.sqrt(var / rewards.length);
        float[] a = new float[rewards.length];
        for (int i = 0; i < rewards.length; i++) {
            a[i] = (float) ((rewards[i] - mean) / (std + 1e-8f));
        }
        return a;
    }

    // ------------------------------------------------------------------
    // 损失
    // ------------------------------------------------------------------

    /** 一次 GRPO 更新的度量。 */
    public static final class Loss {
        private final float loss;          // 总损失（含 KL）
        private final float policyLoss;    // 只有 clipped surrogate
        private final float kl;            // 组内平均 KL 估计
        private final float clipFraction;  // 被裁剪的样本占比
        private final float meanAdvantage; // 平均优势（应约等于 0）

        Loss(float loss, float policyLoss, float kl, float clipFraction, float meanAdvantage) {
            this.loss = loss;
            this.policyLoss = policyLoss;
            this.kl = kl;
            this.clipFraction = clipFraction;
            this.meanAdvantage = meanAdvantage;
        }

        public float loss() {
            return loss;
        }

        public float policyLoss() {
            return policyLoss;
        }

        public float kl() {
            return kl;
        }

        public float clipFraction() {
            return clipFraction;
        }

        public float meanAdvantage() {
            return meanAdvantage;
        }

        @Override
        public String toString() {
            return "GRPO.Loss(loss=" + loss + ", policy=" + policyLoss
                    + ", kl=" + kl + ", clipFrac=" + clipFraction
                    + ", meanAdv=" + meanAdvantage + ")";
        }
    }

    /**
     * 计算一个 group 的 GRPO 损失。
     *
     * @param oldLogProbs 采样时（旧策略）的序列 log 概率，长度 G
     * @param newLogProbs  当前策略的序列 log 概率，长度 G
     * @param refLogProbs  参考策略（SFT 模型）的序列 log 概率，长度 G，可为 null
     * @param advantages   组内归一化后的优势，长度 G
     */
    public Loss loss(float[] oldLogProbs, float[] newLogProbs,
                     float[] refLogProbs, float[] advantages) {
        int n = groupSize;
        if (oldLogProbs.length != n || newLogProbs.length != n || advantages.length != n) {
            throw new IllegalArgumentException("各数组长度都应为 " + n);
        }
        if (refLogProbs != null && refLogProbs.length != n) {
            throw new IllegalArgumentException("参考 log 概率长度应为 " + n);
        }

        double policy = 0;
        double klSum = 0;
        int clipped = 0;
        double advSum = 0;

        for (int i = 0; i < n; i++) {
            float logRatio = newLogProbs[i] - oldLogProbs[i];
            float ratio = (float) Math.exp(logRatio);
            float a = advantages[i];
            advSum += a;

            // PPO clipped surrogate：取两者的较小值（对 A>0 是保守的一侧）
            float unclipped = ratio * a;
            float clippedRatio = Math.min(1f + clipEpsilon, Math.max(1f - clipEpsilon, ratio));
            float clippedTerm = clippedRatio * a;
            if (clippedRatio != ratio) {
                clipped++;
            }
            policy -= Math.min(unclipped, clippedTerm);

            // KL(k3 估计量)：ratio − 1 − log(ratio)
            if (refLogProbs != null && klCoefficient > 0f) {
                float kl = ratio - 1f - logRatio;
                klSum += kl;
            }
        }

        float policyLoss = (float) (policy / n);
        float kl = (float) (klSum / n);
        float total = policyLoss + klCoefficient * kl;

        return new Loss(total, policyLoss, kl, (float) clipped / n, (float) (advSum / n));
    }

    /**
     * 计算一个 group 的 GRPO 损失（参考策略 log 概率默认全 0，即不做 KL）。
     */
    public Loss loss(float[] oldLogProbs, float[] newLogProbs, float[] advantages) {
        return loss(oldLogProbs, newLogProbs, null, advantages);
    }

    // ------------------------------------------------------------------
    // log 概率工具
    // ------------------------------------------------------------------

    /**
     * 序列 log 概率：{@code Σ_t log π(y_t | y_{&lt;t}, x)}。
     *
     * @param logits 形状 (T, vocabSize)，每行是该位置的 logits
     * @param tokens 形状 (T)，每个位置实际采样出的 token id
     */
    public static float sequenceLogProb(Tensor logits, int[] tokens) {
        int t = logits.dim(0);
        int vocab = logits.dim(1);
        if (tokens.length != t) {
            throw new IllegalArgumentException("token 数量应为 " + t + " 实际 " + tokens.length);
        }
        Tensor logProbs = logSoftmax(logits);
        float sum = 0f;
        for (int i = 0; i < t; i++) {
            int id = tokens[i];
            if (id < 0 || id >= vocab) {
                throw new IllegalArgumentException("token id 越界: " + id);
            }
            sum += logProbs.get(i, id);
        }
        return sum;
    }

    /** 逐行 log-softmax（数值稳定：先减最大值）。 */
    public static Tensor logSoftmax(Tensor logits) {
        int t = logits.dim(0);
        int vocab = logits.dim(1);
        float[] in = logits.data();
        float[] out = new float[in.length];
        for (int i = 0; i < t; i++) {
            int off = i * vocab;
            float max = -Float.MAX_VALUE;
            for (int j = 0; j < vocab; j++) {
                max = Math.max(max, in[off + j]);
            }
            double sum = 0;
            for (int j = 0; j < vocab; j++) {
                out[off + j] = (float) Math.exp(in[off + j] - max);
                sum += out[off + j];
            }
            double logZ = Math.log(sum);
            for (int j = 0; j < vocab; j++) {
                out[off + j] = (float) (Math.log(out[off + j]) - logZ);
            }
        }
        return new Tensor(out, Shape.of(t, vocab));
    }

    /** 逐行概率（softmax），给采样用。 */
    public static Tensor probs(Tensor logits) {
        return Ops.softmax(logits);
    }

    @Override
    public String toString() {
        return "GRPO(G=" + groupSize + ", beta=" + klCoefficient
                + ", eps=" + clipEpsilon + ")";
    }
}
