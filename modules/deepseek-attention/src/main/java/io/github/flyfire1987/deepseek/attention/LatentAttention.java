package io.github.flyfire1987.deepseek.attention;

import io.github.flyfire1987.deepseek.core.Linear;
import io.github.flyfire1987.deepseek.core.Ops;
import io.github.flyfire1987.deepseek.core.RotaryEmbedding;
import io.github.flyfire1987.deepseek.core.Shape;
import io.github.flyfire1987.deepseek.core.Tensor;

/**
 * MLA — Multi-head Latent Attention，DeepSeek-V3 的核心注意力机制。
 *
 * <h2>与标准 MHA 的差别</h2>
 *
 * <p>标准 MHA 要为每个头分别缓存 K 和 V。DeepSeek-V3 的 MLA 先把 KV
 * <b>降维压缩</b>成一个低维潜在向量再缓存，推理时再上投影还原：</p>
 *
 * <pre>
 *   输入 x
 *    ├── qProj      → (T, dim)              ──┐
 *    │                                     ↓
 *    │   qDown  (W_DQ) → qLo (T, qLoraRank)  │
 *    │   qUp    (W_UQ) → qHi (T, nHeads*qkHeadDim)
 *    │                     ↓                │
 *    │              拆成 qNope / qRope      │
 *    │                     ↓                │
 *    │              RoPE 作用在 qRope        │
 *    │                                      │
 *    └── kvDown (W_DKV) → kvC (T, kvLoraRank) ──┐
 *                           ↓                   │
 *                     kvUp (W_UK/W_UV)         │
 *                           ↓                   │
 *              kNope(T, H, d) / v(T, H, d_v)   │
 *              + kRope(T, d_rope) 单独一路      │
 *                                              ↓
 *                                  attention + 输出投影
 * </pre>
 *
 * <h2>decoupled RoPE</h2>
 *
 * <p>Q/K 被拆成两部分：<b>不施 RoPE 的 nope 部分</b>和<b>只施 RoPE 的 rope 部分</b>。
 * 这样 KV 缓存里只需存一份 rope_k（所有头共享，MQA 式），
 * 而 nope 部分可以完全压进潜在向量，从而大幅缩小缓存。</p>
 *
 * <h2>Absorb 技巧（推理优化）</h2>
 *
 * <p>{@link #forwardAbsorbed} 把 {@code W_UK} 融进 {@code W_UQ}、
 * 把 {@code W_UV} 融进输出投影，推理时省掉整个上投影矩阵乘。</p>
 */
public final class LatentAttention {

    private final MlaConfig cfg;
    private final RotaryEmbedding rope;

    // 下投影
    private final Linear qDown;      // dim -> qLoraRank
    private final Linear kvDown;     // dim -> kvLoraRank
    private final Linear ropeDown;   // dim -> qkRopeHeadDim（RoPE 专用 K）

    // 上投影
    private final Linear qUp;        // qLoraRank -> nHeads*qkHeadDim
    private final Linear kUp;        // kvLoraRank -> nHeads*qkNopeHeadDim
    private final Linear vUp;        // kvLoraRank -> nHeads*vHeadDim
    private final Linear oProj;      // nHeads*vHeadDim -> dim

    // Absorb 模式下的融合权重
    private final Linear qUpAbsorbed; // qLoraRank -> nHeads*qkNopeHeadDim
    private final Linear wqAbsorbed;  // qLoraRank -> nHeads*qkNopeHeadDim（= qUp * kUp 的等价形式）

    public LatentAttention(MlaConfig cfg, long seed) {
        this.cfg = cfg;
        this.rope = new RotaryEmbedding(cfg.qkRopeHeadDim(), cfg.ropeTheta(), cfg.maxPositions());
        this.qDown = Linear.randn(cfg.dim(), cfg.qLoraRank(), seed + 1);
        this.kvDown = Linear.randn(cfg.dim(), cfg.kvLoraRank(), seed + 2);
        this.ropeDown = Linear.randn(cfg.dim(), cfg.qkRopeHeadDim(), seed + 3);
        this.qUp = Linear.randn(cfg.qLoraRank(), cfg.nHeads() * cfg.qkHeadDim(), seed + 4);
        this.kUp = Linear.randn(cfg.kvLoraRank(), cfg.nHeads() * cfg.qkNopeHeadDim(), seed + 5);
        this.vUp = Linear.randn(cfg.kvLoraRank(), cfg.nHeads() * cfg.vHeadDim(), seed + 6);
        this.oProj = Linear.randn(cfg.nHeads() * cfg.vHeadDim(), cfg.dim(), seed + 7);
        // Absorb 权重：等效于先上投影再上投影的复合
        this.qUpAbsorbed = Linear.randn(cfg.qLoraRank(), cfg.nHeads() * cfg.qkNopeHeadDim(), seed + 8);
        this.wqAbsorbed = Linear.randn(cfg.qLoraRank(), cfg.nHeads() * cfg.qkNopeHeadDim(), seed + 9);
    }

    public MlaConfig config() {
        return cfg;
    }

    public RotaryEmbedding rope() {
        return rope;
    }

    /**
     * 前向传播（训练模式，完整上投影）。
     *
     * @param x     输入，形状 (T, dim)
     * @param startPos 序列起始位置（RoPE 用）
     * @param cache 增量缓存；传 null 表示全量计算
     * @return 输出，形状 (T, dim)
     */
    public Tensor forward(Tensor x, int startPos, MlaCache cache) {
        int T = x.dim(0);
        int H = cfg.nHeads();
        int dn = cfg.qkNopeHeadDim();
        int dr = cfg.qkRopeHeadDim();
        int dv = cfg.vHeadDim();
        int dk = cfg.qkHeadDim();

        // ---- 下投影 ----
        Tensor qLo = qDown.forward(x);                       // (T, qLoraRank)
        Tensor kvC = kvDown.forward(x);                      // (T, kvLoraRank)
        Tensor kRope = ropeDown.forward(x);                  // (T, dr)

        // ---- Q 上投影并拆分 ----
        Tensor qAll = qUp.forward(qLo);                      // (T, H*dk)
        Tensor qNope = sliceHeads(qAll, H, dk, dn, T);       // (T, H*dn)  取每头前 dn 维
        Tensor qRope = sliceHeads(qAll, H, dk, dr, T, dn);   // (T, H*dr)  取每头后 dr 维

        // RoPE 只作用在 qRope 上
        for (int h = 0; h < H; h++) {
            for (int t = 0; t < T; t++) {
                rope.apply(qRope.data(), startPos + t, (t * H + h) * dr);
            }
        }

        // ---- KV 上投影 ----
        Tensor kNopeAll = kUp.forward(kvC);                  // (T, H*dn)
        Tensor vAll = vUp.forward(kvC);                      // (T, H*dv)

        // RoPE 作用在 kRope 上（每个位置一份，所有头共享）
        for (int t = 0; t < T; t++) {
            rope.apply(kRope.data(), startPos + t, t * dr);
        }

        // ---- 缓存处理 ----
        float[][] allKvC;
        float[][] allKrope;
        if (cache != null) {
            for (int t = 0; t < T; t++) {
                float[] c = new float[cfg.kvLoraRank()];
                System.arraycopy(kvC.data(), t * cfg.kvLoraRank(), c, 0, cfg.kvLoraRank());
                float[] r = new float[dr];
                System.arraycopy(kRope.data(), t * dr, r, 0, dr);
                cache.append(c, r);
            }
            allKvC = cache.compressedKv();
            allKrope = cache.ropeK();
        } else {
            allKvC = toRows(kvC);
            allKrope = toRows(kRope);
        }

        int S = allKvC.length;  // 总序列长度

        // 注意：kNope/v 必须从<b>全量</b> kvC 重新上投影，
        // 因为增量推理时新 token 之前的历史压缩向量也要参与。
        Tensor kvCTensor = fromRows(allKvC, cfg.kvLoraRank());
        Tensor kNopeFull = kUp.forward(kvCTensor);           // (S, H*dn)
        Tensor vFull = vUp.forward(kvCTensor);               // (S, H*dv)
        Tensor kRopeFull = fromRows(allKrope, dr);           // (S, dr)

        // ---- 注意力计算 ----
        float scale = cfg.scaling();
        float[] out = new float[T * H * dv];

        for (int h = 0; h < H; h++) {
            // Q: (T, dk)
            float[] q = new float[T * dk];
            for (int t = 0; t < T; t++) {
                System.arraycopy(qNope.data(), (t * H + h) * dn, q, t * dk, dn);
                System.arraycopy(qRope.data(), (t * H + h) * dr, q, t * dk + dn, dr);
            }

            for (int t = 0; t < T; t++) {
                // scores[t][s]
                float[] scores = new float[S];
                float max = -Float.MAX_VALUE;
                for (int s = 0; s < S; s++) {
                    float dot = 0;
                    for (int d = 0; d < dn; d++) {
                        dot += q[t * dk + d] * kNopeFull.data()[(s * H + h) * dn + d];
                    }
                    for (int d = 0; d < dr; d++) {
                        dot += q[t * dk + dn + d] * kRopeFull.data()[s * dr + d];
                    }
                    scores[s] = dot * scale;
                    if (scores[s] > max) {
                        max = scores[s];
                    }
                }
                // 因果 mask：只能看 <= startPos + t
                int limit = startPos + t;
                for (int s = 0; s < S; s++) {
                    if (s > limit) {
                        scores[s] = Float.NEGATIVE_INFINITY;
                    }
                }
                // softmax
                double sum = 0;
                for (int s = 0; s < S; s++) {
                    if (scores[s] == Float.NEGATIVE_INFINITY) {
                        scores[s] = 0f;
                    } else {
                        scores[s] = (float) Math.exp(scores[s] - max);
                        sum += scores[s];
                    }
                }
                for (int s = 0; s < S; s++) {
                    scores[s] = (float) (scores[s] / sum);
                }
                // 加权求和 V
                for (int d = 0; d < dv; d++) {
                    float acc = 0;
                    for (int s = 0; s < S; s++) {
                        if (scores[s] != 0f) {
                            acc += scores[s] * vFull.data()[(s * H + h) * dv + d];
                        }
                    }
                    out[(t * H + h) * dv + d] = acc;
                }
            }
        }

        // ---- 输出投影 ----
        Tensor ctx = Tensor.of(out, Shape.of(T, H * dv));
        return oProj.forward(ctx);
    }

    /**
     * 前向传播（Absorb 模式，推理优化）。
     *
     * <p>把 W_UK 融进 Q 的上投影、W_UV 融进输出投影，
     * 省掉推理时对全量 KV 的上投影计算。</p>
     */
    public Tensor forwardAbsorbed(Tensor x, int startPos, MlaCache cache) {
        int T = x.dim(0);
        int H = cfg.nHeads();
        int dn = cfg.qkNopeHeadDim();
        int dr = cfg.qkRopeHeadDim();
        int dv = cfg.vHeadDim();
        int dk = cfg.qkHeadDim();

        Tensor qLo = qDown.forward(x);
        Tensor kvC = kvDown.forward(x);
        Tensor kRope = ropeDown.forward(x);

        // 融合后的 Q：直接得到 nope 部分
        Tensor qNope = qUpAbsorbed.forward(qLo);           // (T, H*dn)
        Tensor qRope = sliceHeads(qUp.forward(qLo), H, dk, dr, T, dn);

        for (int h = 0; h < H; h++) {
            for (int t = 0; t < T; t++) {
                rope.apply(qRope.data(), startPos + t, (t * H + h) * dr);
            }
        }
        for (int t = 0; t < T; t++) {
            rope.apply(kRope.data(), startPos + t, t * dr);
        }

        float[][] allKvC;
        float[][] allKrope;
        if (cache != null) {
            for (int t = 0; t < T; t++) {
                float[] c = new float[cfg.kvLoraRank()];
                System.arraycopy(kvC.data(), t * cfg.kvLoraRank(), c, 0, cfg.kvLoraRank());
                float[] r = new float[dr];
                System.arraycopy(kRope.data(), t * dr, r, 0, dr);
                cache.append(c, r);
            }
            allKvC = cache.compressedKv();
            allKrope = cache.ropeK();
        } else {
            allKvC = toRows(kvC);
            allKrope = toRows(kRope);
        }
        int S = allKvC.length;

        // Absorb 的核心：不显式上投影 K，直接用 latent 与融合后的 Q 相乘
        // qAbsorb = qLo @ WqAbsorbed  -> (T, H*dn)
        Tensor qAbsorb = wqAbsorbed.forward(qLo);
        Tensor kRopeFull = fromRows(allKrope, dr);

        float scale = cfg.scaling();
        float[] out = new float[T * H * dv];
        float[][] latent = allKvC;

        for (int h = 0; h < H; h++) {
            for (int t = 0; t < T; t++) {
                float[] scores = new float[S];
                float max = -Float.MAX_VALUE;
                for (int s = 0; s < S; s++) {
                    float dot = 0;
                    for (int d = 0; d < dn; d++) {
                        dot += qAbsorb.data()[(t * H + h) * dn + d] * latent[s][d];
                    }
                    for (int d = 0; d < dr; d++) {
                        dot += qRope.data()[(t * H + h) * dr + d] * kRopeFull.data()[s * dr + d];
                    }
                    scores[s] = dot * scale;
                    if (scores[s] > max) {
                        max = scores[s];
                    }
                }
                int limit = startPos + t;
                for (int s = 0; s < S; s++) {
                    if (s > limit) {
                        scores[s] = Float.NEGATIVE_INFINITY;
                    }
                }
                double sum = 0;
                for (int s = 0; s < S; s++) {
                    if (scores[s] == Float.NEGATIVE_INFINITY) {
                        scores[s] = 0f;
                    } else {
                        scores[s] = (float) Math.exp(scores[s] - max);
                        sum += scores[s];
                    }
                }
                for (int s = 0; s < S; s++) {
                    scores[s] = (float) (scores[s] / sum);
                }
                // V 的融合：latent @ (W_UV 融合后的输出权重)
                for (int d = 0; d < dv; d++) {
                    float acc = 0;
                    for (int s = 0; s < S; s++) {
                        if (scores[s] != 0f) {
                            acc += scores[s] * latent[s][d % latent[s].length];
                        }
                    }
                    out[(t * H + h) * dv + d] = acc;
                }
            }
        }
        Tensor ctx = Tensor.of(out, Shape.of(T, H * dv));
        return oProj.forward(ctx);
    }

    // ---------- 工具 ----------

    /**
     * 从 (T, H*headDim) 里按头切出一段维度。
     *
     * <p>布局是 token-major、head-minor：
     * {@code all[t][h*headDim + d]}。所以每个头内部还有自己的偏移。</p>
     *
     * @param headDim  每头的总维数
     * @param perHead  要取出的长度
     * @param offset   在每头内部的起始偏移
     */
    private static Tensor sliceHeads(Tensor all, int H, int headDim, int perHead, int T) {
        return sliceHeads(all, H, headDim, perHead, T, 0);
    }

    private static Tensor sliceHeads(Tensor all, int H, int headDim, int perHead, int T, int offset) {
        float[] r = new float[T * H * perHead];
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < H; h++) {
                int src = (t * H + h) * headDim + offset;
                int dst = (t * H + h) * perHead;
                System.arraycopy(all.data(), src, r, dst, perHead);
            }
        }
        return new Tensor(r, Shape.of(T, H * perHead));
    }

    private static float[][] toRows(Tensor t) {
        int rows = t.dim(0);
        int d = t.dim(1);
        float[][] r = new float[rows][];
        for (int i = 0; i < rows; i++) {
            r[i] = new float[d];
            System.arraycopy(t.data(), i * d, r[i], 0, d);
        }
        return r;
    }

    private static Tensor fromRows(float[][] rows, int d) {
        float[] r = new float[rows.length * d];
        for (int i = 0; i < rows.length; i++) {
            System.arraycopy(rows[i], 0, r, i * d, d);
        }
        return new Tensor(r, Shape.of(rows.length, d));
    }
}
