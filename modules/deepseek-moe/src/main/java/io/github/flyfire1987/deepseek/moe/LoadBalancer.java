package io.github.flyfire1987.deepseek.moe;

import java.util.Arrays;

/**
 * 无辅助损失负载均衡器（auxiliary-loss-free load balancing）。
 *
 * <p><b>这是 DeepSeek-V3 最关键的工程技巧之一。</b></p>
 *
 * <p>传统 MoE（GShard / Switch Transformer）用<b>辅助损失</b>做均衡：
 * 在主损失上加一项 {@code α · N · Σ f_i · P_i}，其中 {@code f_i} 是专家 i 被
 * 路由到的 token 数，{@code P_i} 是专家 i 拿到的平均概率。</p>
 *
 * <p><b>问题</b>：辅助损失的梯度会污染主任务的梯度。DeepSeek 论文里的实验显示，
 * 辅助损失过大时模型效果明显变差（他们说 aux loss 系数设不好会让模型「变笨」）。</p>
 *
 * <p><b>DeepSeek-V3 的做法</b>：不用辅助损失，改用一组<b>可动态调整的偏置向量</b>
 * {@code b ∈ R^{nExperts}}。每步推理/训练后：</p>
 * <ul>
 *   <li>统计每个专家本批次的实际负载 {@code f_i}</li>
 *   <li>和理想负载比较（理想负载 = 总 token 数 × k / 专家数）</li>
 *   <li>对<b>过载</b>的专家把 bias 调小（降权），对<b>欠载</b>的调大（升权）</li>
 *   <li>下次路由时用 {@code s_i + b_i} 选专家，从而把负载推向均衡</li>
 * </ul>
 *
 * <p><b>为什么这不改变模型输出</b>：bias 只参与 top-k 的<b>比较</b>，
 * 最终的加权系数仍然取<b>无 bias 的原始 softmax 概率</b>。
 * 换句话说，模型「认为每个专家有多好」的判断没有被篡改，
 * 只是「选哪些专家」的顺序被微调了。</p>
 */
public final class LoadBalancer {

    private final int nExperts;
    private final float[] bias;
    private final float updateRate;

    /**
     * @param nExperts   专家数
     * @param updateRate 每次更新的步长（论文里的 u，V3 用 0.001）
     */
    public LoadBalancer(int nExperts, float updateRate) {
        if (nExperts <= 0) {
            throw new IllegalArgumentException("专家数必须为正");
        }
        this.nExperts = nExperts;
        this.bias = new float[nExperts];
        this.updateRate = updateRate;
    }

    public int nExperts() {
        return nExperts;
    }

    public float updateRate() {
        return updateRate;
    }

    /** 当前偏置向量（副本）。 */
    public float[] bias() {
        return bias.clone();
    }

    /** 直接设置偏置（测试用）。 */
    public void setBias(float[] b) {
        if (b.length != nExperts) {
            throw new IllegalArgumentException("偏置长度应为 " + nExperts);
        }
        System.arraycopy(b, 0, bias, 0, nExperts);
    }

    /**
     * 根据本批次的专家负载更新偏置。
     *
     * <p>论文里的更新规则：</p>
     * <pre>
     *   b_i += u · sign(mean_load − f_i)
     * </pre>
     *
     * <p>即：负载低于平均的专家 bias 加上 u（更容易被选中），
     * 负载高于平均的专家 bias 减去 u（更难被选中），恰好等于平均的不动。</p>
     *
     * @param load 每个专家本批次被选中的次数，长度 nExperts
     */
    public void update(int[] load) {
        if (load.length != nExperts) {
            throw new IllegalArgumentException("负载数组长度应为 " + nExperts);
        }
        double sum = 0;
        for (int f : load) {
            sum += f;
        }
        double mean = sum / nExperts;
        for (int i = 0; i < nExperts; i++) {
            if (load[i] > mean) {
                bias[i] -= updateRate;   // 过载 → 降权
            } else if (load[i] < mean) {
                bias[i] += updateRate;   // 欠载 → 升权
            }
        }
    }

    /**
     * 根据路由选择结果统计负载。
     *
     * @param nExperts  专家总数（决定负载数组长度）
     * @param selection 路由结果
     * @return 每个专家被选中的次数，长度 nExperts
     */
    public static int[] countLoad(int nExperts, Router.Selection selection) {
        int[] load = new int[nExperts];
        for (int r = 0; r < selection.rows(); r++) {
            for (int j = 0; j < selection.k(); j++) {
                int e = selection.expert(r, j);
                if (e >= 0 && e < nExperts) {
                    load[e]++;
                }
            }
        }
        return load;
    }

    /** 负载的最大值与最小值之差，衡量均衡程度（越小越均衡）。 */
    public static int loadSpread(int[] load) {
        if (load.length == 0) {
            return 0;
        }
        int max = Arrays.stream(load).max().orElse(0);
        int min = Arrays.stream(load).min().orElse(0);
        return max - min;
    }
}
