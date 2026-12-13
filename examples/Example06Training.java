package io.github.flyfire1987.deepseek.examples;

import io.github.flyfire1987.deepseek.model.Tokenizer;
import io.github.flyfire1987.deepseek.train.AdamW;
import io.github.flyfire1987.deepseek.train.GRPO;
import io.github.flyfire1987.deepseek.train.Schedule;
import io.github.flyfire1987.deepseek.train.SFTData;

/**
 * 示例 6：训练脚手架 —— AdamW、LR 调度、GRPO 与 SFT 数据。
 *
 * <p>对应模块：{@code deepseek-train}</p>
 */
public final class Example06Training {

    public static void main(String[] args) {
        // ---- AdamW：解耦权重衰减 ----
        System.out.println("=== AdamW ===");
        AdamW opt = AdamW.defaults(0.1f);
        float[] params = {1.0f, -2.0f};
        float[] grads = {0.5f, -0.25f};
        System.out.println("更新前 params = " + java.util.Arrays.toString(params));
        opt.step("w", params, grads);
        System.out.println("更新后 params = " + java.util.Arrays.toString(params));
        System.out.println("已更新步数     = " + opt.stepCount("w"));

        // ---- 学习率调度：warmup + cosine ----
        System.out.println();
        System.out.println("=== LR 调度 ===");
        Schedule sched = new Schedule(1e-3f, 10, 100);
        System.out.println("lrAt(0)  = " + sched.lrAt(0) + "（warmup 起点）");
        System.out.println("lrAt(5)  = " + sched.lrAt(5) + "（warmup 中段）");
        System.out.println("lrAt(10) = " + sched.lrAt(10) + "（warmup 结束，峰值）");
        System.out.println("lrAt(55) = " + sched.lrAt(55) + "（cosume 中段）");
        System.out.println("lrAt(99) = " + sched.lrAt(99) + "（末尾，接近 lrMin）");

        // ---- GRPO：组内优势归一化 + PPO clipped ----
        System.out.println();
        System.out.println("=== GRPO ===");
        GRPO grpo = GRPO.tiny();
        float[] rewards = {0.1f, 0.9f, 0.3f, 0.7f};
        float[] adv = grpo.advantages(rewards);
        System.out.println("奖励     = " + java.util.Arrays.toString(rewards));
        System.out.println("组内优势 = " + java.util.Arrays.toString(adv));
        double mean = 0;
        for (float a : adv) {
            mean += a;
        }
        System.out.println("优势均值 = " + (mean / adv.length)
                + "（归一化后理论为 0，这里是 float 舍入残差 ~1e-8）");
        GRPO.Loss loss = grpo.loss(new float[4], new float[4], adv);
        System.out.println("总损失   = " + loss.loss());
        System.out.println("策略损失 = " + loss.policyLoss());
        System.out.println("裁剪比例 = " + loss.clipFraction());

        // ---- SFT 数据：只在 assistant 段计损失 ----
        System.out.println();
        System.out.println("=== SFT 数据 ===");
        Tokenizer tk = Tokenizer.byteLevel(300);
        SFTData.Example ex = SFTData.singleTurn("什么是 MoE？", "混合专家层。", 256);
        SFTData.Flat flat = ex.flatten(tk::encode);
        System.out.println("展平后长度   = " + flat.length());
        System.out.println("计损失位置数 = " + flat.supervisedCount());
        System.out.println("损失掩码     = " + java.util.Arrays.toString(flat.lossMask()));
    }
}
