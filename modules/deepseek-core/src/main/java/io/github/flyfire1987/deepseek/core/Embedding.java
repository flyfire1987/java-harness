package io.github.flyfire1987.deepseek.core;

/**
 * Token Embedding。
 *
 * <p>DeepSeek-V3 用 RoPE 而非绝对位置 embedding，
 * 所以这里只提供 token embedding；位置信息由
 * {@link RotaryEmbedding} 在注意力层注入。</p>
 */
public final class Embedding {

    private final int vocabSize;
    private final int dim;
    private final float[] table;

    public Embedding(int vocabSize, int dim, float[] table) {
        if (table.length != vocabSize * dim) {
            throw new IllegalArgumentException("嵌入表长度应为 " + (vocabSize * dim));
        }
        this.vocabSize = vocabSize;
        this.dim = dim;
        this.table = table;
    }

    public static Embedding randn(int vocabSize, int dim, long seed) {
        return new Embedding(vocabSize, dim,
                Tensor.randn(Shape.of(vocabSize, dim), seed, 0.02f).data());
    }

    public int vocabSize() {
        return vocabSize;
    }

    public int dim() {
        return dim;
    }

    /** 取单个 token 的嵌入向量。 */
    public float[] lookup(int tokenId) {
        if (tokenId < 0 || tokenId >= vocabSize) {
            throw new IllegalArgumentException("token id 越界: " + tokenId);
        }
        float[] r = new float[dim];
        System.arraycopy(table, tokenId * dim, r, 0, dim);
        return r;
    }

    /** 批量 lookup，形状 (seq, dim)。 */
    public Tensor forward(int[] tokenIds) {
        float[] r = new float[tokenIds.length * dim];
        for (int i = 0; i < tokenIds.length; i++) {
            int id = tokenIds[i];
            if (id < 0 || id >= vocabSize) {
                throw new IllegalArgumentException("token id 越界: " + id);
            }
            System.arraycopy(table, id * dim, r, i * dim, dim);
        }
        return new Tensor(r, Shape.of(tokenIds.length, dim));
    }
}
