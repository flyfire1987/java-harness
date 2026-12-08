package io.github.flyfire1987.deepseek.train;

import io.github.flyfire1987.deepseek.moe.LoadBalancer;
import io.github.flyfire1987.deepseek.moe.Router;

/**
 * 训练侧的<b>无辅助损失负载均衡器</b>——Phase 3 的 {@link LoadBalancer} 的训练封装。
 *
 * <p><b>职责边界</b>：Phase 3 的 {@code LoadBalancer} 只提供「按负载更新 bias」这一条
 * 纯函数式的机制；<b>什么时候更新</b>、<b>用什么负载</b> 由训练循环决定。
 * 这个类把两件事合起来：</p>
 *
 * <ol>
 *   <li>把一个 batch 里的路由选择统计成专家负载</li>
 *   <li>调用 {@link LoadBalancer#update(int[])} 更新均衡偏置</li>
 * </ol>
 *
 * <p><b>关键纪律</b>：均衡偏置<b>只能在训练循环里更新</b>，
 * 推理前向必须传 {@code updateBias=false}。原因在 Phase 3 已经踩过：
 * 前向偷偷改状态 → 模型不再是纯函数 → 贪心解码不确定、
 * 增量解码不再等于全量解码。</p>
 *
 * <p>DeepSeek-V3 官方配置：{@code n_routed_experts = 256}，
 * {@code update_rate = 0.001}（论文里的 u）。</p>
 */
public final class AuxLossFreeBalancer {

    private final LoadBalancer balancer;
    private final int nExperts;
    private int totalTokens;
    private int totalAssignments;

    /**
     * @param nExperts   路由专家数
     * @param updateRate 每次更新的步长 u（V3 用 0.001）
     */
    public AuxLossFreeBalancer(int nExperts, float updateRate) {
        this.balancer = new LoadBalancer(nExperts, updateRate);
        this.nExperts = nExperts;
    }

    /** DeepSeek-V3 默认：256 个路由专家，update_rate = 0.001。 */
    public static AuxLossFreeBalancer deepseekV3() {
        return new AuxLossFreeBalancer(256, 0.001f);
    }

    /** 单测用的小配置。 */
    public static AuxLossFreeBalancer tiny() {
        return new AuxLossFreeBalancer(8, 0.1f);
    }

    public int nExperts() {
        return nExperts;
    }

    public float updateRate() {
        return balancer.updateRate();
    }

    /** 当前均衡偏置（副本）。 */
    public float[] bias() {
        return balancer.bias();
    }

    /** 直接设置偏置（测试用）。 */
    public void setBias(float[] b) {
        balancer.setBias(b);
    }

    /**
     * 用一个 batch 的路由结果更新均衡偏置。
     *
     * @param selection 本 batch 的路由选择结果
     */
    public void update(Router.Selection selection) {
        int[] load = LoadBalancer.countLoad(nExperts, selection);
        balancer.update(load);
        totalTokens += selection.rows();
        totalAssignments += selection.rows() * selection.k();
    }

    /**
     * 直接用负载数组更新（跳过路由统计）。
     *
     * @param load 每个专家被选中的次数，长度 nExperts
     */
    public void update(int[] load) {
        balancer.update(load);
        totalAssignments += sum(load);
    }

    /** 本次训练累计处理的 token 数。 */
    public int totalTokens() {
        return totalTokens;
    }

    /** 本次训练累计的专家分配次数（= token 数 × k）。 */
    public int totalAssignments() {
        return totalAssignments;
    }

    /** 负载均衡程度：最大负载与最小负载之差，越小越均衡。 */
    public static int loadSpread(int[] load) {
        return LoadBalancer.loadSpread(load);
    }

    private static int sum(int[] a) {
        int s = 0;
        for (int x : a) {
            s += x;
        }
        return s;
    }

    @Override
    public String toString() {
        return "AuxLossFreeBalancer(experts=" + nExperts
                + ", updateRate=" + updateRate() + ")";
    }
}
