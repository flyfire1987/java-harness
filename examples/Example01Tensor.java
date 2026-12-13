package io.github.flyfire1987.deepseek.examples;

import io.github.flyfire1987.deepseek.core.MatMul;
import io.github.flyfire1987.deepseek.core.Ops;
import io.github.flyfire1987.deepseek.core.Shape;
import io.github.flyfire1987.deepseek.core.Tensor;

/**
 * 示例 1：张量与基础算子。
 *
 * <p>对应模块：{@code deepseek-core}</p>
 */
public final class Example01Tensor {

    public static void main(String[] args) {
        // ---- 张量的形状与存取 ----
        Tensor a = Tensor.of(new float[]{1, 2, 3, 4, 5, 6}, 2, 3);
        System.out.println("a          = " + a);
        System.out.println("a.rank()   = " + a.rank());
        System.out.println("a.dim(1)   = " + a.dim(1));
        System.out.println("a.get(1,2) = " + a.get(1, 2));

        // ---- 逐元素算子（支持广播）----
        Tensor b = Tensor.of(new float[]{1, 0, 0, 0, 1, 0}, 2, 3);
        System.out.println("a + b      = " + Ops.add(a, b));
        System.out.println("a * 2      = " + Ops.mul(a, Tensor.of(new float[]{2, 2, 2, 2, 2, 2}, 2, 3)));

        // ---- softmax（对最后一维）----
        Tensor logits = Tensor.of(new float[]{1, 2, 3, 4}, 2, 2);
        Tensor p = Ops.softmax(logits);
        System.out.println("softmax    = " + p);
        System.out.println("第 0 行和   = " + (p.get(0, 0) + p.get(0, 1)) + "（应为 1.0）");

        // ---- 矩阵乘：朴素 vs 分块（结果必须一致）----
        Tensor m1 = Tensor.randn(Shape.of(4, 8), 1L);
        Tensor m2 = Tensor.randn(Shape.of(8, 6), 2L);
        Tensor naive = MatMul.naive(m1, m2);
        Tensor blocked = MatMul.blocked(m1, m2);
        float maxDiff = 0f;
        for (int i = 0; i < naive.size(); i++) {
            maxDiff = Math.max(maxDiff, Math.abs(naive.data()[i] - blocked.data()[i]));
        }
        System.out.println("naive      = " + naive);
        System.out.println("blocked    = " + blocked);
        System.out.println("两种实现最大差异 = " + maxDiff + "（应为 0.0）");

        // ---- 形状变换 ----
        System.out.println("transpose  = " + a.transpose2D());
        System.out.println("reshape    = " + a.reshape(3, 2));
    }
}
