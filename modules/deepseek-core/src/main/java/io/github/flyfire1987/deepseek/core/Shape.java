package io.github.flyfire1987.deepseek.core;

import java.util.Arrays;

/**
 * 张量形状：各维度长度的不可变数组。
 *
 * <p>DeepSeek 的所有算子都显式携带形状，不做隐式推断，
 * 这样从 PyTorch 代码迁移过来时不会有维度歧义。</p>
 */
public final class Shape {

    private final int[] dims;

    public Shape(int... dims) {
        this.dims = dims.clone();
        for (int d : this.dims) {
            if (d < 0) {
                throw new IllegalArgumentException("维度不能为负: " + d);
            }
        }
    }

    public static Shape of(int... dims) {
        return new Shape(dims);
    }

    public int rank() {
        return dims.length;
    }

    public int dim(int i) {
        return dims[i];
    }

    public int[] dims() {
        return dims.clone();
    }

    /** 元素总数。 */
    public int size() {
        int n = 1;
        for (int d : dims) {
            n *= d;
        }
        return n;
    }

    /** 行主序（row-major）下的步长。 */
    public int[] rowMajorStride() {
        int[] s = new int[dims.length];
        int acc = 1;
        for (int i = dims.length - 1; i >= 0; i--) {
            s[i] = acc;
            acc *= dims[i];
        }
        return s;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) {
            return true;
        }
        if (!(o instanceof Shape)) {
            return false;
        }
        return Arrays.equals(dims, ((Shape) o).dims);
    }

    @Override
    public int hashCode() {
        return Arrays.hashCode(dims);
    }

    @Override
    public String toString() {
        return Arrays.toString(dims);
    }
}
