package io.github.flyfire1987.deepseek.train;

import io.github.flyfire1987.deepseek.core.Tensor;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * AdamW 优化器：<b>解耦权重衰减</b>（decoupled weight decay）。
 *
 * <p>AdamW 是 LLaMA / DeepSeek 系模型的标准优化器。�� L2 正则"耦合"进梯度的
 * Adam（{@code g ← g + λp}）不同，AdamW 把衰减<b>直接作用在参数上</b>：</p>
 *
 * <pre>
 *   m_t = β₁·m_{t-1} + (1-β₁)·g_t
 *   v_t = β₂·v_{t-1} + (1-β₂)·g_t²
 *   m̂ = m_t / (1-β₁^t)      （偏差修正）
 *   v̂ = v_t / (1-β₂^t)
 *   p ← p − lr · ( m̂ / (√v̂ + ε) + λ·p )      ← λ·p 这一项<b>不经过</b>自适应归一化
 * </pre>
 *
 * <p><b>为什么必须解耦</b>：耦合写法里 L2 项会被塞进 g，随后整个梯度一起被
 * {@code 1/√v̂} 缩放。于是「梯度大的时候衰减被稀释、梯度小的时候衰减被放大」，
 * 衰减力度随训练阶段漂移。解耦后衰减是<b>固定比例的收缩</b>：
 * {@code p ← p·(1 − lr·λ)}，与梯度大小无关，可预测、可复现。</p>
 *
 * <p><b>状态按参数张量分开维护</b>（与 PyTorch 的 {@code optimizer.state[p]} 一致），
 * 每个参数张量有自己的 {@code t} 计数。只要每个 step 都更新全部参数，
 * 各参数的 {@code t} 就都等于全局步数。</p>
 *
 * <p>PyTorch 对照：{@code torch.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.999),
 * eps=1e-8, weight_decay=0.01)}。</p>
 */
public final class AdamW {

    private final float lr;
    private final float beta1;
    private final float beta2;
    private final float eps;
    private final float weightDecay;

    /** 每个参数张量一份优化状态，key 是参数名。 */
    private final Map<String, State> states = new LinkedHashMap<>();

    private static final class State {
        final float[] m;   // 一阶矩
        final float[] v;   // 二阶矩
        int t;             // 该参数已更新步数

        State(int n) {
            this.m = new float[n];
            this.v = new float[n];
        }
    }

    public AdamW(float lr, float beta1, float beta2, float eps, float weightDecay) {
        if (!(lr > 0f)) {
            throw new IllegalArgumentException("学习率必须为正: " + lr);
        }
        if (!(beta1 >= 0f && beta1 < 1f)) {
            throw new IllegalArgumentException("beta1 应在 [0, 1): " + beta1);
        }
        if (!(beta2 >= 0f && beta2 < 1f)) {
            throw new IllegalArgumentException("beta2 应在 [0, 1): " + beta2);
        }
        if (!(eps > 0f)) {
            throw new IllegalArgumentException("eps 必须为正: " + eps);
        }
        if (weightDecay < 0f) {
            throw new IllegalArgumentException("权重衰减不能为负: " + weightDecay);
        }
        this.lr = lr;
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.eps = eps;
        this.weightDecay = weightDecay;
    }

    /** 常用配置：lr 由调用方给，其余取 DeepSeek/LLaMA 常见值。 */
    public static AdamW defaults(float lr) {
        return new AdamW(lr, 0.9f, 0.999f, 1e-8f, 0.01f);
    }

    public float lr() {
        return lr;
    }

    public float beta1() {
        return beta1;
    }

    public float beta2() {
        return beta2;
    }

    public float eps() {
        return eps;
    }

    public float weightDecay() {
        return weightDecay;
    }

    /** 无名参数组（单参数张量时最方便）。 */
    public void step(float[] params, float[] grads) {
        step("", params, grads);
    }

    /**
     * 对一个参数张量做一次更新，<b>原地修改 params</b>。
     *
     * @param name   参数名（用于隔离优化状态）
     * @param params 参数（会被原地修改）
     * @param grads  与 params 同形状的梯度
     */
    public void step(String name, float[] params, float[] grads) {
        if (params.length != grads.length) {
            throw new IllegalArgumentException("参数长度 " + params.length
                    + " 与梯度长度 " + grads.length + " 不一致");
        }
        State st = states.get(name);
        if (st == null) {
            st = new State(params.length);
            states.put(name, st);
        } else if (st.m.length != params.length) {
            throw new IllegalArgumentException("参数 " + name + " 的长度发生了变化");
        }
        st.t++;
        float bc1 = 1f - (float) Math.pow(beta1, st.t);
        float bc2 = 1f - (float) Math.pow(beta2, st.t);
        for (int i = 0; i < params.length; i++) {
            float g = grads[i];
            st.m[i] = beta1 * st.m[i] + (1f - beta1) * g;
            st.v[i] = beta2 * st.v[i] + (1f - beta2) * g * g;
            float mHat = st.m[i] / bc1;
            float vHat = st.v[i] / bc2;
            float denom = (float) Math.sqrt(vHat) + eps;
            // 解耦：衰减项直接乘在参数上，不进自适应归一化
            params[i] -= lr * (mHat / denom + weightDecay * params[i]);
        }
    }

    /** Tensor 版本。 */
    public void step(String name, Tensor params, Tensor grads) {
        if (!params.shape().equals(grads.shape())) {
            throw new IllegalArgumentException("参数形状 " + params.shape()
                    + " 与梯度形状 " + grads.shape() + " 不一致");
        }
        step(name, params.data(), grads.data());
    }

    /** 该参数已更新的步数（从未更新过则返回 0）。 */
    public int stepCount(String name) {
        State st = states.get(name);
        return st == null ? 0 : st.t;
    }

    /** 一阶矩（副本）。 */
    public float[] firstMoment(String name) {
        State st = states.get(name);
        return st == null ? null : st.m.clone();
    }

    /** 二阶矩（副本）。 */
    public float[] secondMoment(String name) {
        State st = states.get(name);
        return st == null ? null : st.v.clone();
    }

    /** 当前持有多少份参数状态。 */
    public int numStates() {
        return states.size();
    }

    /** 清空全部优化状态（等价于重新开始训练）。 */
    public void reset() {
        states.clear();
    }
}
