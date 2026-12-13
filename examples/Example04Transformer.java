package io.github.flyfire1987.deepseek.examples;

import io.github.flyfire1987.deepseek.attention.MlaCache;
import io.github.flyfire1987.deepseek.model.Config;
import io.github.flyfire1987.deepseek.model.Generator;
import io.github.flyfire1987.deepseek.model.Transformer;
import io.github.flyfire1987.deepseek.core.Tensor;

import java.util.List;

/**
 * 示例 4：完整解码器 —— 全量前向、增量解码与生成。
 *
 * <p>对应模块：{@code deepseek-model}</p>
 *
 * <p>核心看点：增量解码的结果必须与全量解码逐位置一致。</p>
 */
public final class Example04Transformer {

    public static void main(String[] args) {
        Config cfg = Config.tiny();
        Transformer model = new Transformer(cfg, 2024L);

        System.out.println("=== 模型结构 ===");
        System.out.println("层数        = " + model.numLayers());
        System.out.println("hiddenSize  = " + cfg.hiddenSize());
        System.out.println("vocabSize   = " + cfg.vocabSize());
        for (int i = 0; i < model.numLayers(); i++) {
            System.out.println("  层 " + i + "："
                    + (model.layer(i).isMoeLayer() ? "MoE 层" : "稠密 FFN 层")
                    + "（MoE 判定规则 = usesMoeAt）");
        }

        int[] tokens = {1, 5, 9, 13};

        System.out.println();
        System.out.println("=== 全量前向 ===");
        Tensor full = model.forward(tokens);
        System.out.println("logits 形状 = " + full.shape());

        System.out.println();
        System.out.println("=== 增量解码（逐 token）===");
        List<MlaCache> caches = model.newCaches();
        float maxDiff = 0f;
        for (int i = 0; i < tokens.length; i++) {
            Tensor step = model.forward(new int[]{tokens[i]}, i, caches);
            float[] last = Transformer.lastLogits(step);
            for (int j = 0; j < last.length; j++) {
                float expected = full.data()[i * cfg.vocabSize() + j];
                maxDiff = Math.max(maxDiff, Math.abs(last[j] - expected));
            }
        }
        System.out.println("增量 vs 全量 最大 logit 差异 = " + maxDiff
                + "（浮点累加顺序不同，误差量级 ~1e-6，非逻辑差异）");

        System.out.println();
        System.out.println("=== 贪心生成 ===");
        Generator gen = new Generator(model, Generator.Options.greedy());
        int[] generated = gen.generate(new int[]{1, 2});
        System.out.print("生成 token（前 16 个，共 " + generated.length + " 个）= ");
        for (int i = 0; i < Math.min(16, generated.length); i++) {
            System.out.print(generated[i] + " ");
        }
        System.out.println();
        System.out.println();

        System.out.println("=== 同 seed 生成必须完全一致 ===");
        int[] again = new Generator(model, Generator.Options.greedy()).generate(new int[]{1, 2});
        System.out.println("两次结果一致 = " + java.util.Arrays.equals(generated, again));
    }
}
