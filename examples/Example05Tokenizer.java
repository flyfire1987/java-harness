package io.github.flyfire1987.deepseek.examples;

import io.github.flyfire1987.deepseek.model.Tokenizer;

import java.util.List;

/**
 * 示例 5：byte-level BPE 分词器。
 *
 * <p>对应模块：{@code deepseek-model}</p>
 */
public final class Example05Tokenizer {

    public static void main(String[] args) {
        // ---- 裸 BPE：每个 UTF-8 字节一个 token ----
        Tokenizer byteLevel = Tokenizer.byteLevel(300);
        String text = "深度求索 DeepSeek";
        int[] ids = byteLevel.encode(text);
        System.out.println("=== 裸 BPE ===");
        System.out.println("文本        = " + text);
        System.out.println("token 数    = " + ids.length);
        System.out.println("解码还原    = " + byteLevel.decode(ids));
        System.out.println("可逆        = " + text.equals(byteLevel.decode(ids)));

        // ---- 训练 BPE：学到合并规则后 token 会变少 ----
        List<String> corpus = List.of(
                "the quick brown fox jumps over the lazy dog",
                "the quick brown cat is sleeping on the warm mat",
                "a quick brown fox and a lazy dog run together");
        Tokenizer trained = Tokenizer.train(corpus, 300, 30);
        String s = "the quick brown fox";
        int[] tids = trained.encode(s);
        System.out.println();
        System.out.println("=== 训练后的 BPE ===");
        System.out.println("文本        = " + s);
        System.out.println("token 数    = " + tids.length + "（字符数 " + s.length() + "）");
        System.out.println("解码还原    = " + trained.decode(tids));
        System.out.println("可逆        = " + s.equals(trained.decode(tids)));
    }
}
