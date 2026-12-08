package io.github.flyfire1987.deepseek.train;

import java.util.ArrayList;
import java.util.List;

/**
 * 监督微调（SFT）数据接口。
 *
 * <p>SFT 数据的最小形态是「一串 prompt + 一串 response」，
 * 训练时拼成 {@code prompt + response} 送进模型，只在 <b>response 部分</b>计算损失。</p>
 *
 * <p><b>为什么要屏蔽 prompt 的损失</b>：prompt 是给定条件，不是要学的东西。
 * 如果对 prompt 也算损失，模型会被训练去「预测用户已经说过的话」，
 * 既浪费信号又稀释了真正要学的回复质量。</p>
 *
 * <p><b>EOS</b>：每条样本末尾要补一个结束符，否则模型学不会停下来，
 * 生成时会一路说下去。</p>
 *
 * <p>DeepSeek 的 SFT 数据通常是<b>多轮对话</b>格式（每轮 role + content），
 * 这里用一个简化但可扩展的 {@link Example} 表达：
 * 训练时把多轮展平成一串 token，只对 assistant 部分计损失。</p>
 */
public final class SFTData {

    /** 一条训练样本：多轮对话。 */
    public static final class Example {

        private final List<Turn> turns = new ArrayList<>();
        private int eosId;

        public Example() {
            this.eosId = 0;
        }

        public Example(int eosId) {
            this.eosId = eosId;
        }

        /** 追加一轮对话。 */
        public Example add(String role, String content) {
            turns.add(new Turn(role, content));
            return this;
        }

        public List<Turn> turns() {
            return turns;
        }

        public int eosId() {
            return eosId;
        }

        public Example eosId(int id) {
            this.eosId = id;
            return this;
        }

        /**
         * 展平成 token 序列 + 损失掩码。
         *
         * @param tokenizer  分词器（deepseek-model 提供）
         * @return 展平结果：token ids 与 mask（1 = 该位置计损失）
         */
        public Flat flatten(Tokenizer tokenizer) {
            List<Integer> ids = new ArrayList<>();
            List<Integer> mask = new ArrayList<>();
            for (Turn turn : turns) {
                int[] t = tokenizer.encode(turn.content);
                for (int i = 0; i < t.length; i++) {
                    ids.add(t[i]);
                    // 只有 assistant 的回答计损失
                    mask.add("assistant".equals(turn.role) ? 1 : 0);
                }
            }
            ids.add(eosId);
            mask.add(1);
            int[] flatIds = new int[ids.size()];
            int[] flatMask = new int[mask.size()];
            for (int i = 0; i < flatIds.length; i++) {
                flatIds[i] = ids.get(i);
                flatMask[i] = mask.get(i);
            }
            return new Flat(flatIds, flatMask);
        }
    }

    /** 一轮对话。 */
    public static final class Turn {
        private final String role;
        private final String content;

        public Turn(String role, String content) {
            this.role = role;
            this.content = content;
        }

        public String role() {
            return role;
        }

        public String content() {
            return content;
        }
    }

    /** 展平后的训练序列。 */
    public static final class Flat {
        private final int[] tokens;
        private final int[] lossMask;

        public Flat(int[] tokens, int[] lossMask) {
            this.tokens = tokens;
            this.lossMask = lossMask;
        }

        public int[] tokens() {
            return tokens;
        }

        public int[] lossMask() {
            return lossMask;
        }

        public int length() {
            return tokens.length;
        }

        /** 计损失的位置数。 */
        public int supervisedCount() {
            int n = 0;
            for (int m : lossMask) {
                n += m;
            }
            return n;
        }
    }

    /** 极简分词器接口，避免 train 模块反向依赖 model 的具体实现。 */
    public interface Tokenizer {
        int[] encode(String text);
    }

    private SFTData() {
    }

    /**
     * 构造一条最简单的「问题 → 回答」样本。
     */
    public static Example singleTurn(String question, String answer, int eosId) {
        return new Example(eosId)
                .add("user", question)
                .add("assistant", answer);
    }
}
