package io.github.flyfire1987.deepseek.train;

/**
 * 学习率调度：<b>warmup + cosine 衰减</b>。
 *
 * <p>这是 LLaMA / DeepSeek 系模型的标准 LR 曲线：</p>
 *
 * <pre>
 *   step ≤ warmup:        lr = lr_max · step / warmup        （线性升温）
 *   step >  warmup:        lr = lr_max · 0.5·(1 + cos(π·p))     （余弦衰减到 lr_min）
 * </pre>
 *
 * <p>其中 {@code p = (step − warmup) / (total − warmup)} ∈ [0, 1]。</p>
 *
 * <p><b>为什么要 warmup</b>：训练最初几步的梯度极不稳定（尤其是 MoE + 大 batch），
 * 直接用满学习率容易把模型带偏。warmup 让优化器的一阶/二阶矩先积累起来。</p>
 *
 * <p><b>为什么用 cosine 而不是线性衰减</b>：cosine 在中段衰减慢、末段衰减快，
 * 末段的「慢速收敛」有利于模型稳定在极小值附近。DeepSeek-V3 的官方训练里
 * 用的是 2000 步 warmup + cosine。</p>
 *
 * <p>PyTorch 对照：{@code torch.optim.lr_scheduler.LambdaLR} 配合
 * {@code get_cosine_schedule_with_warmup}。</p>
 */
public final class Schedule {

    private final float lrMax;
    private final float lrMin;
    private final int warmupSteps;
    private final int totalSteps;

    /**
     * @param lrMax       最大学习率
     * @param warmupSteps 预热步数
     * @param totalSteps  总步数
     */
    public Schedule(float lrMax, int warmupSteps, int totalSteps) {
        this(lrMax, 0f, warmupSteps, totalSteps);
    }

    /**
     * @param lrMax       最大学习率
     * @param lrMin       最小（衰减终点）学习率
     * @param warmupSteps 预热步数
     * @param totalSteps  总步数
     */
    public Schedule(float lrMax, float lrMin, int warmupSteps, int totalSteps) {
        if (!(lrMax > 0f)) {
            throw new IllegalArgumentException("最大学习率必须为正: " + lrMax);
        }
        if (lrMin < 0f || lrMin > lrMax) {
            throw new IllegalArgumentException("最小学习率应在 [0, lrMax]: " + lrMin);
        }
        if (warmupSteps < 0) {
            throw new IllegalArgumentException("预热步数不能为负: " + warmupSteps);
        }
        if (totalSteps <= 0) {
            throw new IllegalArgumentException("总步数必须为正: " + totalSteps);
        }
        this.lrMax = lrMax;
        this.lrMin = lrMin;
        this.warmupSteps = warmupSteps;
        this.totalSteps = totalSteps;
    }

    public float lrMax() {
        return lrMax;
    }

    public float lrMin() {
        return lrMin;
    }

    public int warmupSteps() {
        return warmupSteps;
    }

    public int totalSteps() {
        return totalSteps;
    }

    /**
     * 取第 step 步的学习率。
     *
     * @param step 当前步数（从 0 开始；0 表示还没开始训练）
     */
    public float lrAt(int step) {
        if (step < 0) {
            throw new IllegalArgumentException("步数不能为负: " + step);
        }
        if (warmupSteps > 0 && step < warmupSteps) {
            return lrMax * (float) step / warmupSteps;
        }
        int decaySteps = totalSteps - warmupSteps;
        if (decaySteps <= 0) {
            return lrMin;
        }
        int used = step - warmupSteps;
        if (used >= decaySteps) {
            return lrMin;
        }
        double p = (double) used / decaySteps;
        double cosine = 0.5 * (1.0 + Math.cos(Math.PI * p));
        return (float) (lrMin + (lrMax - lrMin) * cosine);
    }

    /** 生成整个训练过程的 LR 曲线（长度 = totalSteps）。 */
    public float[] curve() {
        float[] r = new float[totalSteps];
        for (int s = 0; s < totalSteps; s++) {
            r[s] = lrAt(s);
        }
        return r;
    }

    @Override
    public String toString() {
        return "Schedule(lrMax=" + lrMax + ", lrMin=" + lrMin
                + ", warmup=" + warmupSteps + ", total=" + totalSteps + ")";
    }
}
