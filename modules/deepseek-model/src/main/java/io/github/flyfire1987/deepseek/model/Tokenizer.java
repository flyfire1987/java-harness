package io.github.flyfire1987.deepseek.model;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 最小可用 BPE 分词器。
 *
 * <p><b>说明</b>：DeepSeek-V3 用的是 byte-level BPE（vocab 129280），
 * 但仓库里没有官方 tokenizer.json，本类实现一个
 * <b>可自洽、可测试、与 HuggingFace 词表格式兼容</b>的最小版本：</p>
 *
 * <ul>
 *   <li>byte-level：文本先按 UTF-8 拆成字节，每个字节是一个基础符号</li>
 *   <li>BPE 合并：按合并规则（rank 越低越优先）反复把相邻符号合并成新符号</li>
 *   <li>特殊 token：{@code <|endoftext|>} 之类原样保留，不参与合并</li>
 * </ul>
 *
 * <p>合并规则可以来自 {@code tokenizer.json} 的 {@code merges} 数组，
 * 也可以由 {@link #train} 在小语料上学出来（教学用）。</p>
 */
public final class Tokenizer {

    /** 特殊 token（与 DeepSeek-V3 一致）。 */
    public static final String END_OF_TEXT = "<|endoftext|>";

    /** 合并规则对的分隔符（普通 token 里不会出现）。 */
    private static final String SEP = String.valueOf((char) 0);

    private final Map<String, Integer> vocab;        // token 字符串 -> id
    private final Map<Integer, String> idToToken;
    private final List<String[]> merges;              // 合并规则（按优先级）
    private final Map<String, Integer> mergeRank;    // 符号对 -> rank
    private final Map<String, String[]> mergeSource; // 合并出的 token -> 它的两个来源

    public Tokenizer(Map<String, Integer> vocab, List<String[]> merges) {
        this.vocab = new LinkedHashMap<>(vocab);
        this.idToToken = new HashMap<>();
        for (Map.Entry<String, Integer> e : vocab.entrySet()) {
            idToToken.put(e.getValue(), e.getKey());
        }
        this.merges = new ArrayList<>(merges);
        this.mergeRank = new HashMap<>();
        this.mergeSource = new HashMap<>();
        for (int i = 0; i < merges.size(); i++) {
            String[] m = merges.get(i);
            if (m.length == 2) {
                mergeRank.put(pairKey(m[0], m[1]), i);
                mergeSource.put(m[0] + m[1], new String[]{m[0], m[1]});
            }
        }
    }

    /**
     * 构造一个只含 256 个字节符号 + 特殊 token 的「裸 BPE」分词器。
     *
     * <p>没有合并规则时，每个 UTF-8 字节一个 token，编码结果等价于 byte-level。</p>
     */
    public static Tokenizer byteLevel(int vocabSize) {
        if (vocabSize < 257) {
            throw new IllegalArgumentException("词表至少要有 257 个 token");
        }
        Map<String, Integer> v = new LinkedHashMap<>();
        for (int i = 0; i < 256; i++) {
            v.put(byteToken(i), i);
        }
        v.put(END_OF_TEXT, 256);
        while (v.size() < vocabSize) {
            v.put("<|unused_" + (v.size() - 257) + "|>", v.size());
        }
        return new Tokenizer(v, List.of());
    }

    /** 字节 -> 可见字符（GPT-2 风格 byte-level 映射）。 */
    public static String byteToken(int b) {
        switch (b) {
            case ' ':
                return "\u0120";
            case '\n':
                return "\u010a";
            case '\t':
                return "\u0109";
            case '\r':
                return "\u0108";
            default:
                return String.valueOf((char) (b & 0xFF));
        }
    }

    /** 可见字符 -> 字节（{@link #byteToken} 的逆）。 */
    public static int tokenByte(String tok) {
        if (tok.length() != 1) {
            throw new IllegalArgumentException("只能反解单字符 token: " + tok);
        }
        char c = tok.charAt(0);
        switch (c) {
            case '\u0120':
                return ' ';
            case '\u010a':
                return '\n';
            case '\u0109':
                return '\t';
            case '\u0108':
                return '\r';
            default:
                return c & 0xFF;
        }
    }

    public int vocabSize() {
        return vocab.size();
    }

    public Integer idOf(String token) {
        return vocab.get(token);
    }

    public String tokenOf(int id) {
        String t = idToToken.get(id);
        if (t == null) {
            throw new IllegalArgumentException("未知 token id: " + id);
        }
        return t;
    }

    /**
     * 编码：文本 -> token id 序列。
     *
     * <p>流程：UTF-8 字节 -> 符号序列 -> 反复应用 BPE 合并规则 -> 查表得 id。
     * 特殊 token（{@link #END_OF_TEXT}）被原样切出来，不参与合并。</p>
     */
    public int[] encode(String text) {
        List<Integer> ids = new ArrayList<>();
        Integer specialId = vocab.get(END_OF_TEXT);
        int pos = 0;
        while (true) {
            int idx = (specialId == null) ? -1 : text.indexOf(END_OF_TEXT, pos);
            if (idx < 0) {
                encodeBytes(text.substring(pos), ids);
                break;
            }
            encodeBytes(text.substring(pos, idx), ids);
            ids.add(specialId);
            pos = idx + END_OF_TEXT.length();
        }
        int[] r = new int[ids.size()];
        for (int i = 0; i < r.length; i++) {
            r[i] = ids.get(i);
        }
        return r;
    }

    private void encodeBytes(String text, List<Integer> ids) {
        if (text.isEmpty()) {
            return;
        }
        List<String> symbols = new ArrayList<>();
        for (byte b : text.getBytes(StandardCharsets.UTF_8)) {
            symbols.add(byteToken(b & 0xFF));
        }
        for (String s : applyMerges(symbols)) {
            Integer id = vocab.get(s);
            if (id == null) {
                throw new IllegalArgumentException("词表里没有 token: " + s);
            }
            ids.add(id);
        }
    }

    /**
     * 解码：token id 序列 -> 文本。
     *
     * <p>合并出来的 token 是多个字节符号的拼接，所以要沿合并规则递归展开回字节。</p>
     */
    public String decode(int[] ids) {
        java.io.ByteArrayOutputStream bytes = new java.io.ByteArrayOutputStream();
        StringBuilder special = new StringBuilder();
        for (int id : ids) {
            String tok = tokenOf(id);
            if (tok.equals(END_OF_TEXT)) {
                special.append(tok);
                continue;
            }
            byte[] b = bytesOf(tok);
            bytes.write(b, 0, b.length);
        }
        String text = new String(bytes.toByteArray(), StandardCharsets.UTF_8);
        return text + special;
    }

    /** 沿合并规则把 token 展开回原始字节序列。 */
    private byte[] bytesOf(String token) {
        if (token.length() == 1) {
            return new byte[]{(byte) tokenByte(token)};
        }
        String[] parts = mergeSource.get(token);
        if (parts == null) {
            throw new IllegalArgumentException("无法解码 token: " + token);
        }
        byte[] a = bytesOf(parts[0]);
        byte[] b = bytesOf(parts[1]);
        byte[] r = new byte[a.length + b.length];
        System.arraycopy(a, 0, r, 0, a.length);
        System.arraycopy(b, 0, r, a.length, b.length);
        return r;
    }

    /**
     * 反复应用合并规则。
     *
     * <p>标准 BPE 语义：每一轮选<b>rank 最小</b>（最优先）的可合并对，
     * 而不是「最靠左」的那个对。</p>
     */
    private List<String> applyMerges(List<String> symbols) {
        if (merges.isEmpty()) {
            return symbols;
        }
        List<String> cur = new ArrayList<>(symbols);
        while (true) {
            int bestPos = -1;
            int bestRank = Integer.MAX_VALUE;
            for (int i = 0; i < cur.size() - 1; i++) {
                Integer r = mergeRank.get(pairKey(cur.get(i), cur.get(i + 1)));
                if (r != null && r < bestRank) {
                    bestRank = r;
                    bestPos = i;
                }
            }
            if (bestPos < 0) {
                break;
            }
            cur.set(bestPos, cur.get(bestPos) + cur.get(bestPos + 1));
            cur.remove(bestPos + 1);
        }
        return cur;
    }

    private static String pairKey(String a, String b) {
        return a + SEP + b;
    }

    /**
     * 在小语料上学一组 BPE 合并规则（教学用）。
     *
     * <p>标准 BPE 训练：统计当前符号序列里相邻对的出现次数，
     * 合并最高频的一对，<b>在语料上应用这次合并</b>后重新统计，直到达到
     * {@code numMerges} 次或没有高频对为止。</p>
     */
    public static Tokenizer train(List<String> corpus, int vocabSize, int numMerges) {
        Map<String, Integer> vocab = new LinkedHashMap<>();
        for (int i = 0; i < 256; i++) {
            vocab.put(byteToken(i), i);
        }
        vocab.put(END_OF_TEXT, 256);

        List<List<String>> seqs = new ArrayList<>();
        for (String line : corpus) {
            List<String> s = new ArrayList<>();
            for (byte b : line.getBytes(StandardCharsets.UTF_8)) {
                s.add(byteToken(b & 0xFF));
            }
            seqs.add(s);
        }

        List<String[]> merges = new ArrayList<>();
        for (int m = 0; m < numMerges; m++) {
            Map<String, Integer> counts = new HashMap<>();
            for (List<String> seq : seqs) {
                for (int i = 0; i < seq.size() - 1; i++) {
                    counts.merge(pairKey(seq.get(i), seq.get(i + 1)), 1, Integer::sum);
                }
            }
            String bestKey = null;
            int bestCount = 0;
            for (Map.Entry<String, Integer> e : counts.entrySet()) {
                if (e.getValue() > bestCount) {
                    bestCount = e.getValue();
                    bestKey = e.getKey();
                }
            }
            if (bestKey == null || bestCount < 2) {
                break;
            }
            String[] parts = splitKey(bestKey);
            merges.add(parts);
            vocab.put(parts[0] + parts[1], vocab.size());
            for (List<String> seq : seqs) {
                applyMergeTo(seq, parts[0], parts[1]);
            }
        }
        while (vocab.size() < vocabSize) {
            vocab.put("<|unused_" + (vocab.size() - 257) + "|>", vocab.size());
        }
        return new Tokenizer(vocab, merges);
    }

    /** 在一个符号序列上应用一次合并（把所有相邻的 a,b 合成 ab）。 */
    private static void applyMergeTo(List<String> seq, String a, String b) {
        for (int i = 0; i < seq.size() - 1; ) {
            if (seq.get(i).equals(a) && seq.get(i + 1).equals(b)) {
                seq.set(i, a + b);
                seq.remove(i + 1);
            } else {
                i++;
            }
        }
    }

    private static String[] splitKey(String k) {
        int i = k.indexOf(SEP);
        return new String[]{k.substring(0, i), k.substring(i + SEP.length())};
    }
}
