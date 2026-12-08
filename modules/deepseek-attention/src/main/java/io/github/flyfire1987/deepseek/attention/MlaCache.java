package io.github.flyfire1987.deepseek.attention;

import java.util.ArrayList;
import java.util.List;

/**
 * MLA 的增量推理 KV 缓存。
 *
 * <p>缓存<b>不是</b>多头 K/V，而是：</p>
 * <ul>
 *   <li>{@code kvC} — 压缩潜在向量，每 token {@code kv_lora_rank} 维</li>
 *   <li>{@code kRope} — RoPE 专用 K，每 token 一份（MQA 共享）</li>
 * </ul>
 *
 * <p>这是 DeepSeek-V3 能把 KV 缓存压到 MHA 约十分之一的根本原因。</p>
 */
public final class MlaCache {

    private final int kvLoraRank;
    private final int qkRopeHeadDim;
    private final List<float[]> kvC = new ArrayList<>();
    private final List<float[]> kRope = new ArrayList<>();

    public MlaCache(int kvLoraRank, int qkRopeHeadDim) {
        this.kvLoraRank = kvLoraRank;
        this.qkRopeHeadDim = qkRopeHeadDim;
    }

    public int length() {
        return kvC.size();
    }

    public int kvLoraRank() {
        return kvLoraRank;
    }

    public int qkRopeHeadDim() {
        return qkRopeHeadDim;
    }

    /** 追加一个 token 的压缩状态。 */
    public void append(float[] compressedKv, float[] ropeK) {
        if (compressedKv.length != kvLoraRank) {
            throw new IllegalArgumentException("compressedKv 长度应为 " + kvLoraRank);
        }
        if (ropeK.length != qkRopeHeadDim) {
            throw new IllegalArgumentException("ropeK 长度应为 " + qkRopeHeadDim);
        }
        kvC.add(compressedKv);
        kRope.add(ropeK);
    }

    /** 全部压缩潜在向量，形状 (T, kvLoraRank)。 */
    public float[][] compressedKv() {
        return kvC.toArray(new float[0][]);
    }

    /** 全部 RoPE K，形状 (T, qkRopeHeadDim)。 */
    public float[][] ropeK() {
        return kRope.toArray(new float[0][]);
    }

    public float[] compressedKvAt(int t) {
        return kvC.get(t);
    }

    public float[] ropeKAt(int t) {
        return kRope.get(t);
    }

    public void clear() {
        kvC.clear();
        kRope.clear();
    }

    /** 当前缓存占用的 float 数量。 */
    public int elements() {
        return kvC.size() * (kvLoraRank + qkRopeHeadDim);
    }
}
