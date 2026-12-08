package io.github.flyfire1987.deepseek.core;

import java.util.ArrayList;
import java.util.List;

/**
 * KV 缓存。
 *
 * <p>DeepSeek-V3 的 MLA 只缓存<b>压缩潜在向量</b>和 <b>RoPE 专用 K</b>，
 * 而不是完整的多头 K/V。这是它能把 KV 缓存降到 MHA 约十分之一的原因。</p>
 */
public final class KvCache {

    private final int dim;
    private final List<float[]> keys = new ArrayList<>();
    private final List<float[]> values = new ArrayList<>();

    public KvCache(int dim) {
        this.dim = dim;
    }

    public int dim() {
        return dim;
    }

    public int length() {
        return keys.size();
    }

    /** 追加一个位置的 K 和 V。 */
    public void append(float[] key, float[] value) {
        if (key.length != dim || value.length != dim) {
            throw new IllegalArgumentException("K/V 维度应为 " + dim);
        }
        keys.add(key);
        values.add(value);
    }

    /** 取全部 K，形状 (seq, dim)。 */
    public Tensor keysTensor() {
        return stack(keys);
    }

    /** 取全部 V，形状 (seq, dim)。 */
    public Tensor valuesTensor() {
        return stack(values);
    }

    private static Tensor stack(List<float[]> rows) {
        if (rows.isEmpty()) {
            return Tensor.zeros(Shape.of(0, 0));
        }
        int d = rows.get(0).length;
        float[] r = new float[rows.size() * d];
        for (int i = 0; i < rows.size(); i++) {
            System.arraycopy(rows.get(i), 0, r, i * d, d);
        }
        return new Tensor(r, Shape.of(rows.size(), d));
    }

    public void clear() {
        keys.clear();
        values.clear();
    }
}
