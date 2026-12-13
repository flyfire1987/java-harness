package io.github.flyfire1987.deepseek.examples;

import io.github.flyfire1987.deepseek.attention.LatentAttention;
import io.github.flyfire1987.deepseek.attention.MlaCache;
import io.github.flyfire1987.deepseek.attention.MlaConfig;
import io.github.flyfire1987.deepseek.core.Shape;
import io.github.flyfire1987.deepseek.core.Tensor;

/**
 * 示例 2：MLA（多头潜在注意力）与 KV 缓存压缩。
 *
 * <p>对应模块：{@code deepseek-attention}</p>
 *
 * <p>核心看点：MLA 每 token 的缓存量远小于传统 MHA。</p>
 */
public final class Example02Mla {

    public static void main(String[] args) {
        MlaConfig cfg = MlaConfig.tiny();
        System.out.println("=== MLA 配置 ===");
        System.out.println("dim            = " + cfg.dim());
        System.out.println("nHeads         = " + cfg.nHeads());
        System.out.println("kvLoraRank     = " + cfg.kvLoraRank());
        System.out.println("qkRopeHeadDim  = " + cfg.qkRopeHeadDim());

        System.out.println();
        System.out.println("=== KV 缓存对比（每 token）===");
        System.out.println("MHA 口径 = " + cfg.mhaCacheSizePerToken() + " 个元素");
        System.out.println("MLA 口径 = " + cfg.mlaCacheSizePerToken() + " 个元素");
        System.out.println("压缩比   = " + String.format("%.2fx", cfg.cacheCompression()));

        LatentAttention att = new LatentAttention(cfg, 7L);
        MlaCache cache = new MlaCache(cfg.kvLoraRank(), cfg.qkRopeHeadDim());

        System.out.println();
        System.out.println("=== 增量解码（逐 token 喂）===");
        for (int t = 0; t < 4; t++) {
            Tensor x = Tensor.randn(Shape.of(1, cfg.dim()), 100L + t);
            Tensor out = att.forward(x, t, cache);
            System.out.println("位置 " + t + " 输出 " + out + "，缓存长度 = " + cache.length());
        }

        System.out.println();
        System.out.println("缓存里实际存了什么：");
        System.out.println("  compressedKv 长度 = " + cache.compressedKvAt(0).length
                + "（= kvLoraRank，压缩后的 KV）");
        System.out.println("  ropeK 长度        = " + cache.ropeKAt(0).length
                + "（= qkRopeHeadDim，所有头共享一份）");
    }
}
