package io.github.flyfire1987.deepseek.model;

import io.github.flyfire1987.deepseek.attention.MlaConfig;
import io.github.flyfire1987.deepseek.moe.MoeConfig;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * DeepSeek-V3 超参配置，与 HuggingFace {@code config.json} 一一对应。
 *
 * <p><b>这个类只存参数，不分配任何权重。</b>原因见 Phase 3 的教训：
 * 真正实例化 V3 规模模型需要几百 GB 内存，测试只能校验配置本身。</p>
 *
 * <h2>官方 config.json 的关键字段</h2>
 * <pre>
 *   vocab_size              = 129280
 *   hidden_size             = 7168
 *   intermediate_size       = 18432      （稠密 FFN）
 *   num_hidden_layers       = 61
 *   num_attention_heads     = 128
 *   n_routed_experts        = 256
 *   n_shared_experts        = 1
 *   num_experts_per_tok     = 8
 *   moe_intermediate_size   = 2048       （每个专家）
 *   first_k_dense_replace   = 1          （第 0 层用稠密 FFN）
 *   moe_layer_freq          = 1          （其余层每层一个 MoE）
 *   norm_topk_prob          = true
 *   kv_lora_rank            = 512
 *   qk_nope_head_dim        = 128
 *   qk_rope_head_dim        = 64
 *   v_head_dim              = 128
 *   rope_theta              = 10000.0
 *   rms_norm_eps            = 1e-6
 *   max_position_embeddings = 163840
 *   num_nextn_predict       = 1          （MTP 深度）
 * </pre>
 *
 * <p>注意官方 V3 的 {@code q_lora_rank} 是 {@code null}（Q 不做 LoRA 降维），
 * 但本项目的 MLA 实现固定走 LoRA 路径，所以这里默认取 1536（与 V2 一致）。</p>
 */
public final class Config {

    private final int vocabSize;
    private final int hiddenSize;
    private final int intermediateSize;
    private final int numHiddenLayers;
    private final int numAttentionHeads;
    private final int nRoutedExperts;
    private final int nSharedExperts;
    private final int numExpertsPerTok;
    private final int moeIntermediateSize;
    private final int firstKDenseReplace;
    private final int moeLayerFreq;
    private final boolean normTopkProb;
    private final int qLoraRank;
    private final int kvLoraRank;
    private final int qkNopeHeadDim;
    private final int qkRopeHeadDim;
    private final int vHeadDim;
    private final float ropeTheta;
    private final float rmsNormEps;
    private final int maxPositionEmbeddings;
    private final String hiddenAct;
    private final int numNextnPredict;
    private final boolean attentionBias;
    private final boolean tieWordEmbeddings;
    private final String scoringFunc;
    private final float auxLossAlpha;

    private Config(Builder b) {
        this.vocabSize = b.vocabSize;
        this.hiddenSize = b.hiddenSize;
        this.intermediateSize = b.intermediateSize;
        this.numHiddenLayers = b.numHiddenLayers;
        this.numAttentionHeads = b.numAttentionHeads;
        this.nRoutedExperts = b.nRoutedExperts;
        this.nSharedExperts = b.nSharedExperts;
        this.numExpertsPerTok = b.numExpertsPerTok;
        this.moeIntermediateSize = b.moeIntermediateSize;
        this.firstKDenseReplace = b.firstKDenseReplace;
        this.moeLayerFreq = b.moeLayerFreq;
        this.normTopkProb = b.normTopkProb;
        this.qLoraRank = b.qLoraRank;
        this.kvLoraRank = b.kvLoraRank;
        this.qkNopeHeadDim = b.qkNopeHeadDim;
        this.qkRopeHeadDim = b.qkRopeHeadDim;
        this.vHeadDim = b.vHeadDim;
        this.ropeTheta = b.ropeTheta;
        this.rmsNormEps = b.rmsNormEps;
        this.maxPositionEmbeddings = b.maxPositionEmbeddings;
        this.hiddenAct = b.hiddenAct;
        this.numNextnPredict = b.numNextnPredict;
        this.attentionBias = b.attentionBias;
        this.tieWordEmbeddings = b.tieWordEmbeddings;
        this.scoringFunc = b.scoringFunc;
        this.auxLossAlpha = b.auxLossAlpha;
    }

    public static Builder builder() {
        return new Builder();
    }

    // ---------------- 构造器 ----------------

    public static Config deepseekV3() {
        return builder().build();
    }

    /** 小配置，用于单元测试。 */
    public static Config tiny() {
        return builder()
                .vocabSize(32)
                .hiddenSize(64)
                .intermediateSize(128)
                .numHiddenLayers(2)
                .numAttentionHeads(4)
                .nRoutedExperts(4)
                .nSharedExperts(1)
                .numExpertsPerTok(2)
                .moeIntermediateSize(16)
                .firstKDenseReplace(1)
                .moeLayerFreq(1)
                .qLoraRank(32)
                .kvLoraRank(16)
                .qkNopeHeadDim(16)
                .qkRopeHeadDim(8)
                .vHeadDim(16)
                .maxPositionEmbeddings(512)
                .build();
    }

    /**
     * 从 HuggingFace 风格的 {@code config.json} 文本解析。
     *
     * <p>只读取认识的字段，未知字段忽略；缺失字段保留默认值。</p>
     */
    @SuppressWarnings("unchecked")
    public static Config fromJson(String json) {
        Object root = new Json(json).parse();
        if (!(root instanceof Map)) {
            throw new IllegalArgumentException("config.json 顶层必须是 JSON 对象");
        }
        Map<String, Object> m = (Map<String, Object>) root;
        Builder b = builder();
        b.vocabSize(intOf(m, "vocab_size", b.vocabSize));
        b.hiddenSize(intOf(m, "hidden_size", b.hiddenSize));
        b.intermediateSize(intOf(m, "intermediate_size", b.intermediateSize));
        b.numHiddenLayers(intOf(m, "num_hidden_layers", b.numHiddenLayers));
        b.numAttentionHeads(intOf(m, "num_attention_heads", b.numAttentionHeads));
        b.nRoutedExperts(intOf(m, "n_routed_experts", b.nRoutedExperts));
        b.nSharedExperts(intOf(m, "n_shared_experts", b.nSharedExperts));
        b.numExpertsPerTok(intOf(m, "num_experts_per_tok", b.numExpertsPerTok));
        b.moeIntermediateSize(intOf(m, "moe_intermediate_size", b.moeIntermediateSize));
        b.firstKDenseReplace(intOf(m, "first_k_dense_replace", b.firstKDenseReplace));
        b.moeLayerFreq(intOf(m, "moe_layer_freq", b.moeLayerFreq));
        b.normTopkProb(boolOf(m, "norm_topk_prob", b.normTopkProb));
        // q_lora_rank 在官方 V3 里是 null -> 保留默认值
        if (m.get("q_lora_rank") instanceof Number) {
            b.qLoraRank(((Number) m.get("q_lora_rank")).intValue());
        }
        b.kvLoraRank(intOf(m, "kv_lora_rank", b.kvLoraRank));
        b.qkNopeHeadDim(intOf(m, "qk_nope_head_dim", b.qkNopeHeadDim));
        b.qkRopeHeadDim(intOf(m, "qk_rope_head_dim", b.qkRopeHeadDim));
        b.vHeadDim(intOf(m, "v_head_dim", b.vHeadDim));
        b.ropeTheta(floatOf(m, "rope_theta", b.ropeTheta));
        b.rmsNormEps(floatOf(m, "rms_norm_eps", b.rmsNormEps));
        b.maxPositionEmbeddings(intOf(m, "max_position_embeddings", b.maxPositionEmbeddings));
        b.hiddenAct(stringOf(m, "hidden_act", b.hiddenAct));
        b.numNextnPredict(intOf(m, "num_nextn_predict", b.numNextnPredict));
        b.attentionBias(boolOf(m, "attention_bias", b.attentionBias));
        b.tieWordEmbeddings(boolOf(m, "tie_word_embeddings", b.tieWordEmbeddings));
        b.scoringFunc(stringOf(m, "scoring_func", b.scoringFunc));
        b.auxLossAlpha(floatOf(m, "aux_loss_alpha", b.auxLossAlpha));
        return b.build();
    }

    private static int intOf(Map<String, Object> m, String k, int def) {
        Object v = m.get(k);
        return (v instanceof Number) ? ((Number) v).intValue() : def;
    }

    private static float floatOf(Map<String, Object> m, String k, float def) {
        Object v = m.get(k);
        return (v instanceof Number) ? ((Number) v).floatValue() : def;
    }

    private static boolean boolOf(Map<String, Object> m, String k, boolean def) {
        Object v = m.get(k);
        return (v instanceof Boolean) ? (Boolean) v : def;
    }

    private static String stringOf(Map<String, Object> m, String k, String def) {
        Object v = m.get(k);
        return (v instanceof String) ? (String) v : def;
    }

    // ---------------- 派生配置 ----------------

    /** 投影成 MLA 配置。 */
    public MlaConfig mlaConfig() {
        return new MlaConfig(hiddenSize, numAttentionHeads, qLoraRank, kvLoraRank,
                qkNopeHeadDim, qkRopeHeadDim, vHeadDim, ropeTheta, maxPositionEmbeddings);
    }

    /** 投影成 MoE 配置。 */
    public MoeConfig moeConfig() {
        return new MoeConfig(hiddenSize, nRoutedExperts, moeIntermediateSize, numExpertsPerTok,
                nSharedExperts, firstKDenseReplace, moeLayerFreq, auxLossAlpha);
    }

    /**
     * 某一层是否使用 MoE。
     *
     * <p>规则与官方实现一致：前 {@code first_k_dense_replace} 层用稠密 FFN，
     * 之后每隔 {@code moe_layer_freq} 层放一个 MoE 层。</p>
     */
    public boolean usesMoeAt(int layerIndex) {
        if (layerIndex < firstKDenseReplace) {
            return false;
        }
        return ((layerIndex - firstKDenseReplace) % moeLayerFreq) == 0;
    }

    /** 每 token 激活的专家总数（含共享专家）。 */
    public int activeExpertsPerToken() {
        return numExpertsPerTok + nSharedExperts;
    }

    /** 粗略参数量估计（含 embedding 与 lm_head）。 */
    public long estimatedParams() {
        long denseFfn = 3L * hiddenSize * intermediateSize;
        long routed = 3L * hiddenSize * moeIntermediateSize * nRoutedExperts;
        long shared = nSharedExperts == 0 ? 0 : 3L * hiddenSize * moeIntermediateSize * nSharedExperts;
        long gate = (long) nRoutedExperts * hiddenSize;
        long moeTotal = routed + shared + gate;
        long denseLayers = Math.min(firstKDenseReplace, numHiddenLayers);
        long moeLayers = numHiddenLayers - denseLayers;
        long ffn = denseLayers * denseFfn + moeLayers * moeTotal;
        long attn = (long) numHiddenLayers * (hiddenSize * (qLoraRank + kvLoraRank + qkRopeHeadDim)
                + qLoraRank * (long) numAttentionHeads * (qkNopeHeadDim + qkRopeHeadDim)
                + (long) kvLoraRank * numAttentionHeads * (qkNopeHeadDim + vHeadDim)
                + (long) numAttentionHeads * vHeadDim * hiddenSize);
        long embed = (long) vocabSize * hiddenSize * (tieWordEmbeddings ? 1 : 2);
        return ffn + attn + embed;
    }

    // ---------------- getter ----------------

    public int vocabSize() {
        return vocabSize;
    }

    public int hiddenSize() {
        return hiddenSize;
    }

    public int intermediateSize() {
        return intermediateSize;
    }

    public int numHiddenLayers() {
        return numHiddenLayers;
    }

    public int numAttentionHeads() {
        return numAttentionHeads;
    }

    public int nRoutedExperts() {
        return nRoutedExperts;
    }

    public int nSharedExperts() {
        return nSharedExperts;
    }

    public int numExpertsPerTok() {
        return numExpertsPerTok;
    }

    public int moeIntermediateSize() {
        return moeIntermediateSize;
    }

    public int firstKDenseReplace() {
        return firstKDenseReplace;
    }

    public int moeLayerFreq() {
        return moeLayerFreq;
    }

    public boolean normTopkProb() {
        return normTopkProb;
    }

    public int qLoraRank() {
        return qLoraRank;
    }

    public int kvLoraRank() {
        return kvLoraRank;
    }

    public int qkNopeHeadDim() {
        return qkNopeHeadDim;
    }

    public int qkRopeHeadDim() {
        return qkRopeHeadDim;
    }

    public int vHeadDim() {
        return vHeadDim;
    }

    public float ropeTheta() {
        return ropeTheta;
    }

    public float rmsNormEps() {
        return rmsNormEps;
    }

    public int maxPositionEmbeddings() {
        return maxPositionEmbeddings;
    }

    public String hiddenAct() {
        return hiddenAct;
    }

    public int numNextnPredict() {
        return numNextnPredict;
    }

    public boolean attentionBias() {
        return attentionBias;
    }

    public boolean tieWordEmbeddings() {
        return tieWordEmbeddings;
    }

    public String scoringFunc() {
        return scoringFunc;
    }

    public float auxLossAlpha() {
        return auxLossAlpha;
    }

    @Override
    public String toString() {
        return "Config(vocab=" + vocabSize + ", hidden=" + hiddenSize + ", layers=" + numHiddenLayers
                + ", heads=" + numAttentionHeads + ", experts=" + nRoutedExperts
                + ", topK=" + numExpertsPerTok + ", mtp=" + numNextnPredict + ")";
    }

    // ---------------- Builder ----------------

    public static final class Builder {
        private int vocabSize = 129280;
        private int hiddenSize = 7168;
        private int intermediateSize = 18432;
        private int numHiddenLayers = 61;
        private int numAttentionHeads = 128;
        private int nRoutedExperts = 256;
        private int nSharedExperts = 1;
        private int numExpertsPerTok = 8;
        private int moeIntermediateSize = 2048;
        private int firstKDenseReplace = 1;
        private int moeLayerFreq = 1;
        private boolean normTopkProb = true;
        private int qLoraRank = 1536;
        private int kvLoraRank = 512;
        private int qkNopeHeadDim = 128;
        private int qkRopeHeadDim = 64;
        private int vHeadDim = 128;
        private float ropeTheta = 10000f;
        private float rmsNormEps = 1e-6f;
        private int maxPositionEmbeddings = 163840;
        private String hiddenAct = "silu";
        private int numNextnPredict = 1;
        private boolean attentionBias = false;
        private boolean tieWordEmbeddings = false;
        private String scoringFunc = "softmax";
        private float auxLossAlpha = 0.001f;

        public Builder vocabSize(int v) {
            this.vocabSize = v;
            return this;
        }

        public Builder hiddenSize(int v) {
            this.hiddenSize = v;
            return this;
        }

        public Builder intermediateSize(int v) {
            this.intermediateSize = v;
            return this;
        }

        public Builder numHiddenLayers(int v) {
            this.numHiddenLayers = v;
            return this;
        }

        public Builder numAttentionHeads(int v) {
            this.numAttentionHeads = v;
            return this;
        }

        public Builder nRoutedExperts(int v) {
            this.nRoutedExperts = v;
            return this;
        }

        public Builder nSharedExperts(int v) {
            this.nSharedExperts = v;
            return this;
        }

        public Builder numExpertsPerTok(int v) {
            this.numExpertsPerTok = v;
            return this;
        }

        public Builder moeIntermediateSize(int v) {
            this.moeIntermediateSize = v;
            return this;
        }

        public Builder firstKDenseReplace(int v) {
            this.firstKDenseReplace = v;
            return this;
        }

        public Builder moeLayerFreq(int v) {
            this.moeLayerFreq = v;
            return this;
        }

        public Builder normTopkProb(boolean v) {
            this.normTopkProb = v;
            return this;
        }

        public Builder qLoraRank(int v) {
            this.qLoraRank = v;
            return this;
        }

        public Builder kvLoraRank(int v) {
            this.kvLoraRank = v;
            return this;
        }

        public Builder qkNopeHeadDim(int v) {
            this.qkNopeHeadDim = v;
            return this;
        }

        public Builder qkRopeHeadDim(int v) {
            this.qkRopeHeadDim = v;
            return this;
        }

        public Builder vHeadDim(int v) {
            this.vHeadDim = v;
            return this;
        }

        public Builder ropeTheta(float v) {
            this.ropeTheta = v;
            return this;
        }

        public Builder rmsNormEps(float v) {
            this.rmsNormEps = v;
            return this;
        }

        public Builder maxPositionEmbeddings(int v) {
            this.maxPositionEmbeddings = v;
            return this;
        }

        public Builder hiddenAct(String v) {
            this.hiddenAct = v;
            return this;
        }

        public Builder numNextnPredict(int v) {
            this.numNextnPredict = v;
            return this;
        }

        public Builder attentionBias(boolean v) {
            this.attentionBias = v;
            return this;
        }

        public Builder tieWordEmbeddings(boolean v) {
            this.tieWordEmbeddings = v;
            return this;
        }

        public Builder scoringFunc(String v) {
            this.scoringFunc = v;
            return this;
        }

        public Builder auxLossAlpha(float v) {
            this.auxLossAlpha = v;
            return this;
        }

        public Config build() {
            return new Config(this);
        }
    }

    /**
     * 极简 JSON 解析器（递归下降）。
     *
     * <p>本项目坚持「零第三方运行时依赖」，所以不能引入 Jackson/Gson；
     * 而 config.json 的解析只需要一个几百行的解析器就够。</p>
     */
    static final class Json {
        private final String s;
        private int p;

        Json(String s) {
            this.s = s;
        }

        Object parse() {
            skipWs();
            Object v = value();
            skipWs();
            if (p != s.length()) {
                throw new IllegalArgumentException("JSON 结尾有多余内容，位置 " + p);
            }
            return v;
        }

        private Object value() {
            skipWs();
            if (p >= s.length()) {
                throw new IllegalArgumentException("JSON 意外结束");
            }
            char c = s.charAt(p);
            switch (c) {
                case '{':
                    return object();
                case '[':
                    return array();
                case '"':
                    return string();
                case 't':
                    expect("true");
                    return Boolean.TRUE;
                case 'f':
                    expect("false");
                    return Boolean.FALSE;
                case 'n':
                    expect("null");
                    return null;
                default:
                    return number();
            }
        }

        private Map<String, Object> object() {
            Map<String, Object> m = new LinkedHashMap<>();
            p++; // {
            skipWs();
            if (p < s.length() && s.charAt(p) == '}') {
                p++;
                return m;
            }
            while (true) {
                skipWs();
                String key = string();
                skipWs();
                if (p >= s.length() || s.charAt(p) != ':') {
                    throw new IllegalArgumentException("期望 ':'，位置 " + p);
                }
                p++;
                m.put(key, value());
                skipWs();
                if (p >= s.length()) {
                    throw new IllegalArgumentException("JSON 意外结束");
                }
                char c = s.charAt(p);
                if (c == ',') {
                    p++;
                    continue;
                }
                if (c == '}') {
                    p++;
                    return m;
                }
                throw new IllegalArgumentException("期望 ',' 或 '}'，位置 " + p);
            }
        }

        private List<Object> array() {
            List<Object> l = new java.util.ArrayList<>();
            p++; // [
            skipWs();
            if (p < s.length() && s.charAt(p) == ']') {
                p++;
                return l;
            }
            while (true) {
                l.add(value());
                skipWs();
                if (p >= s.length()) {
                    throw new IllegalArgumentException("JSON 意外结束");
                }
                char c = s.charAt(p);
                if (c == ',') {
                    p++;
                    continue;
                }
                if (c == ']') {
                    p++;
                    return l;
                }
                throw new IllegalArgumentException("期望 ',' 或 ']'，位置 " + p);
            }
        }

        private String string() {
            if (p >= s.length() || s.charAt(p) != '"') {
                throw new IllegalArgumentException("期望字符串，位置 " + p);
            }
            p++;
            StringBuilder sb = new StringBuilder();
            while (true) {
                if (p >= s.length()) {
                    throw new IllegalArgumentException("字符串未闭合");
                }
                char c = s.charAt(p++);
                if (c == '"') {
                    return sb.toString();
                }
                if (c != '\\') {
                    sb.append(c);
                    continue;
                }
                char e = s.charAt(p++);
                switch (e) {
                    case '"':
                        sb.append('"');
                        break;
                    case '\\':
                        sb.append('\\');
                        break;
                    case '/':
                        sb.append('/');
                        break;
                    case 'b':
                        sb.append('\b');
                        break;
                    case 'f':
                        sb.append('\f');
                        break;
                    case 'n':
                        sb.append('\n');
                        break;
                    case 'r':
                        sb.append('\r');
                        break;
                    case 't':
                        sb.append('\t');
                        break;
                    case 'u':
                        sb.append((char) Integer.parseInt(s.substring(p, p + 4), 16));
                        p += 4;
                        break;
                    default:
                        throw new IllegalArgumentException("非法转义 \\" + e);
                }
            }
        }

        private Double number() {
            int start = p;
            while (p < s.length() && "+-0123456789.eE".indexOf(s.charAt(p)) >= 0) {
                p++;
            }
            if (start == p) {
                throw new IllegalArgumentException("非法数字，位置 " + p);
            }
            return Double.valueOf(s.substring(start, p));
        }

        private void expect(String lit) {
            if (!s.startsWith(lit, p)) {
                throw new IllegalArgumentException("期望 " + lit + "，位置 " + p);
            }
            p += lit.length();
        }

        private void skipWs() {
            while (p < s.length() && Character.isWhitespace(s.charAt(p))) {
                p++;
            }
        }
    }
}
