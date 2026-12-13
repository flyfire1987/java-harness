package io.github.flyfire1987.deepseek.examples;

import io.github.flyfire1987.deepseek.core.Shape;
import io.github.flyfire1987.deepseek.core.Tensor;
import io.github.flyfire1987.deepseek.moe.MoeConfig;
import io.github.flyfire1987.deepseek.moe.MoE;

/**
 * 示例 3：MoE 路由、top-k 语义与无辅助损失均衡。
 *
 * <p>对应模块：{@code deepseek-moe}</p>
 */
public final class Example03Moe {

    public static void main(String[] args) {
        MoeConfig cfg = MoeConfig.tiny();
        MoE moe = new MoE(cfg, 42L);

        System.out.println("=== MoE 配置 ===");
        System.out.println("dim            = " + cfg.dim());
        System.out.println("nExperts       = " + cfg.nExperts() + "（路由专家数）");
        System.out.println("topK           = " + cfg.topK() + "（每 token 激活几个路由专家）");
        System.out.println("nShared        = " + cfg.nShared() + "（共享专家数）");
        System.out.println("每 token 实际激活专家总数 = " + cfg.activeExpertsPerToken());

        System.out.println();
        System.out.println("=== 前向与负载 ===");
        Tensor x = Tensor.randn(Shape.of(8, cfg.dim()), 5L);
        Tensor y = moe.forward(x, false);   // false = 推理模式，不更新均衡偏置
        System.out.println("输出         = " + y);
        int[] load = moe.lastLoad();
        System.out.print("各专家负载   = ");
        for (int i = 0; i < load.length; i++) {
            System.out.print(load[i] + " ");
        }
        System.out.println();
        System.out.println("负载离散度   = " + moe.balancer().loadSpread(load)
                + "（越小越均衡）");

        System.out.println();
        System.out.println("=== 均衡偏置随训练推进而变化 ===");
        System.out.println("初始偏置 = " + fmt(moe.bias()));
        for (int round = 0; round < 20; round++) {
            Tensor batch = Tensor.randn(Shape.of(8, cfg.dim()), 200L + round);
            moe.forward(batch, true);   // true = 训练模式，更新均衡偏置
        }
        System.out.println("20 轮后偏置 = " + fmt(moe.bias()));
        System.out.println("最终负载离散度 = " + moe.balancer().loadSpread(moe.lastLoad()));
        System.out.println("（updateRate 只有 " + cfg.updateRate()
                + "，20 轮还推不动负载；真实训练要跑上万步）");
    }

    private static String fmt(float[] v) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < v.length; i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append(String.format("%.3f", v[i]));
        }
        return sb.append(']').toString();
    }
}
