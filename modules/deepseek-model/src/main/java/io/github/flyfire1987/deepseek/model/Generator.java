package io.github.flyfire1987.deepseek.model;

import io.github.flyfire1987.deepseek.attention.MlaCache;
import io.github.flyfire1987.deepseek.core.Tensor;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * 自回归生成循环。
 *
 * <pre>
 *   prompt ──→ prefill（全量前向）──→ logits
 *                                        │
 *                       ┌────────────────┘
 *                       ↓
 *                 采样下一个 token
 *                       │
 *                       ↓  （把新 token 喂回去，缓存增长）
 *                 增量前向 → logits → 采样 → ...
 * </pre>
 *
 * <h2>采样策略</h2>
 * <ul>
 *   <li><b>temperature</b>：{@code 0} 表示贪心（argmax）；{@code >0} 走 softmax 随机采样</li>
 *   <li><b>top-k</b>：只在概率最高的 k 个 token 里采样</li>
 *   <li><b>top-p</b>（nucleus）：按概率降序累加，取累计概率刚超过 p 的最小集合</li>
 *   <li><b>repetition penalty</b>：已经出现过的 token 会被惩罚，避免复读</li>
 * </ul>
 *
 * <h2>确定性</h2>
 *
 * <p>采样用 {@link Random}，种子由 {@link Options#seed()} 决定，
 * 所以「同 seed + 同 prompt + 同模型」必然产出同一条 token 序列——
 * 这是测试「生成确定性」的依据。</p>
 */
public final class Generator {

    private final Transformer model;
    private final Options options;

    public Generator(Transformer model, Options options) {
        this.model = model;
        this.options = options;
    }

    public Transformer model() {
        return model;
    }

    public Options options() {
        return options;
    }

    /**
     * 生成。
     *
     * @param prompt 提示词 token
     * @return 生成的 token（不含 prompt）
     */
    public int[] generate(int[] prompt) {
        return generate(prompt, null);
    }

    /**
     * 生成，遇到 EOS 提前停止。
     *
     * @param prompt    提示词 token
     * @param eosTokenId EOS 的 id；传 null 表示不提前停止
     * @return 生成的 token（不含 prompt）
     */
    public int[] generate(int[] prompt, Integer eosTokenId) {
        if (prompt.length == 0) {
            throw new IllegalArgumentException("prompt 不能为空");
        }
        Random rnd = new Random(options.seed());
        List<MlaCache> caches = model.newCaches();

        // ---- prefill：一次喂完整个 prompt ----
        Tensor logits = model.forward(prompt, 0, caches);
        float[] last = Transformer.lastLogits(logits);

        List<Integer> out = new ArrayList<>();
        int[] history = Arrays.copyOf(prompt, prompt.length);

        for (int step = 0; step < options.maxNewTokens(); step++) {
            int next = sample(last, history, rnd);
            if (eosTokenId != null && next == eosTokenId) {
                break;
            }
            out.add(next);
            int[] extended = Arrays.copyOf(history, history.length + 1);
            extended[history.length] = next;
            history = extended;

            // ---- decode：只喂新 token，缓存自动增长 ----
            Tensor nextLogits = model.forward(new int[]{next}, history.length - 1, caches);
            last = Transformer.lastLogits(nextLogits);
        }

        int[] r = new int[out.size()];
        for (int i = 0; i < r.length; i++) {
            r[i] = out.get(i);
        }
        return r;
    }

    /**
     * 从 logits 里采样一个 token。
     *
     * @param logits  长度 vocabSize 的 logits
     * @param history 已经出现过的 token（用于重复惩罚）
     * @param rnd     随机源
     */
    int sample(float[] logits, int[] history, Random rnd) {
        float[] scores = logits.clone();

        // ---- 1. 重复惩罚 ----
        float penalty = options.repetitionPenalty();
        if (penalty != 1.0f) {
            boolean[] seen = new boolean[scores.length];
            for (int t : history) {
                if (t >= 0 && t < seen.length) {
                    seen[t] = true;
                }
            }
            for (int i = 0; i < scores.length; i++) {
                if (!seen[i]) {
                    continue;
                }
                // 正数除，负数乘——HF 的标准做法
                scores[i] = scores[i] > 0 ? scores[i] / penalty : scores[i] * penalty;
            }
        }

        // ---- 2. temperature = 0 → 贪心 ----
        if (options.temperature() <= 0f) {
            return argmax(scores);
        }

        // ---- 3. 温度缩放 ----
        float temp = options.temperature();
        float[] probs = new float[scores.length];
        float max = -Float.MAX_VALUE;
        for (float s : scores) {
            max = Math.max(max, s);
        }
        double sum = 0;
        for (int i = 0; i < scores.length; i++) {
            probs[i] = (float) Math.exp((scores[i] - max) / temp);
            sum += probs[i];
        }
        for (int i = 0; i < probs.length; i++) {
            probs[i] = (float) (probs[i] / sum);
        }

        // ---- 4. top-k ----
        int topK = options.topK();
        if (topK > 0 && topK < probs.length) {
            Integer[] idx = indicesDesc(probs);
            for (int i = topK; i < idx.length; i++) {
                probs[idx[i]] = 0f;
            }
        }

        // ---- 5. top-p（nucleus）----
        float topP = options.topP();
        if (topP > 0f && topP < 1f) {
            Integer[] idx = indicesDesc(probs);
            double cum = 0;
            int keep = 0;
            for (int i = 0; i < idx.length; i++) {
                cum += probs[idx[i]];
                keep = i + 1;
                if (cum >= topP) {
                    break;
                }
            }
            for (int i = keep; i < idx.length; i++) {
                probs[idx[i]] = 0f;
            }
        }

        // ---- 6. 按概率采样 ----
        double total = 0;
        for (float p : probs) {
            total += p;
        }
        double r = rnd.nextDouble() * total;
        double acc = 0;
        for (int i = 0; i < probs.length; i++) {
            acc += probs[i];
            if (r <= acc) {
                return i;
            }
        }
        return argmax(probs);
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) {
            if (v[i] > v[best]) {
                best = i;
            }
        }
        return best;
    }

    /** 按值降序排列的下标数组。 */
    private static Integer[] indicesDesc(float[] v) {
        Integer[] idx = new Integer[v.length];
        for (int i = 0; i < v.length; i++) {
            idx[i] = i;
        }
        Arrays.sort(idx, (a, b) -> Float.compare(v[b], v[a]));
        return idx;
    }

    /**
     * 生成参数。
     */
    public static final class Options {
        private final float temperature;
        private final float topP;
        private final int topK;
        private final float repetitionPenalty;
        private final int maxNewTokens;
        private final long seed;

        public Options(float temperature, float topP, int topK,
                       float repetitionPenalty, int maxNewTokens, long seed) {
            if (temperature < 0) {
                throw new IllegalArgumentException("temperature 不能为负");
            }
            if (topP < 0 || topP > 1) {
                throw new IllegalArgumentException("topP 应在 0..1 之间: " + topP);
            }
            if (topK < 0) {
                throw new IllegalArgumentException("topK 不能为负");
            }
            if (repetitionPenalty <= 0) {
                throw new IllegalArgumentException("repetitionPenalty 必须为正");
            }
            if (maxNewTokens <= 0) {
                throw new IllegalArgumentException("maxNewTokens 必须为正");
            }
            this.temperature = temperature;
            this.topP = topP;
            this.topK = topK;
            this.repetitionPenalty = repetitionPenalty;
            this.maxNewTokens = maxNewTokens;
            this.seed = seed;
        }

        /** 默认参数：temperature 0.7 / top-p 0.9 / top-k 40 / 重复惩罚 1.1 / 最多 128 token。 */
        public static Options defaults() {
            return new Options(0.7f, 0.9f, 40, 1.1f, 128, 42L);
        }

        /** 贪心解码（temperature = 0）。 */
        public static Options greedy() {
            return new Options(0f, 1f, 0, 1f, 128, 42L);
        }

        public float temperature() {
            return temperature;
        }

        public float topP() {
            return topP;
        }

        public int topK() {
            return topK;
        }

        public float repetitionPenalty() {
            return repetitionPenalty;
        }

        public int maxNewTokens() {
            return maxNewTokens;
        }

        public long seed() {
            return seed;
        }
    }
}
