package io.github.flyfire1987.deepseek.model;

import io.github.flyfire1987.deepseek.attention.MlaCache;
import io.github.flyfire1987.deepseek.core.Linear;
import io.github.flyfire1987.deepseek.core.Shape;
import io.github.flyfire1987.deepseek.core.Tensor;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * deepseek-model（完整解码器）的单元测试。
 *
 * <p>重点验证七件事：</p>
 * <ol>
 *   <li><b>config 解析</b>：能从 HuggingFace 风格 config.json 读出超参</li>
 *   <li><b>层数可堆叠</b>：Transformer 的层数与配置一致，MoE/稠密层分布正确</li>
 *   <li><b>形状正确</b>：前向输出 (T, vocabSize)</li>
 *   <li><b>增量 == 全量</b>：带缓存的逐步解码与一次性前向逐位置一致</li>
 *   <li><b>前向是纯函数</b>：同样的输入两次前向必须给出同样的 logits</li>
 *   <li><b>生成确定性</b>：同 seed 同 prompt 必然同输出</li>
 *   <li><b>MTP 与分词器</b>：两步预测头形状正确，encode/decode 可逆</li>
 * </ol>
 */
class ModelTest {

    private static final float EPS = 1e-4f;

    private static Config tinyConfig() {
        return Config.tiny();
    }

    // ---------- Config ----------

    @Test
    void configHoldsOfficialDeepseekV3Hyperparams() {
        Config c = Config.deepseekV3();
        assertEquals(129280, c.vocabSize());
        assertEquals(7168, c.hiddenSize());
        assertEquals(61, c.numHiddenLayers());
        assertEquals(128, c.numAttentionHeads());
        assertEquals(256, c.nRoutedExperts());
        assertEquals(1, c.nSharedExperts());
        assertEquals(8, c.numExpertsPerTok());
        assertEquals(2048, c.moeIntermediateSize());
        assertEquals(512, c.kvLoraRank());
        assertEquals(128, c.qkNopeHeadDim());
        assertEquals(64, c.qkRopeHeadDim());
        assertEquals(128, c.vHeadDim());
        assertEquals(10000f, c.ropeTheta(), EPS);
        assertEquals(163840, c.maxPositionEmbeddings());
        assertEquals(1, c.numNextnPredict());
        assertEquals(18432, c.intermediateSize());
    }

    @Test
    void configParsesHuggingFaceStyleJson() {
        String json = "{"
                + "\"vocab_size\": 129280,"
                + "\"hidden_size\": 7168,"
                + "\"intermediate_size\": 18432,"
                + "\"num_hidden_layers\": 61,"
                + "\"num_attention_heads\": 128,"
                + "\"n_routed_experts\": 256,"
                + "\"n_shared_experts\": 1,"
                + "\"num_experts_per_tok\": 8,"
                + "\"moe_intermediate_size\": 2048,"
                + "\"first_k_dense_replace\": 1,"
                + "\"moe_layer_freq\": 1,"
                + "\"norm_topk_prob\": true,"
                + "\"q_lora_rank\": null,"
                + "\"kv_lora_rank\": 512,"
                + "\"qk_nope_head_dim\": 128,"
                + "\"qk_rope_head_dim\": 64,"
                + "\"v_head_dim\": 128,"
                + "\"rope_theta\": 10000.0,"
                + "\"rms_norm_eps\": 1e-6,"
                + "\"max_position_embeddings\": 163840,"
                + "\"hidden_act\": \"silu\","
                + "\"num_nextn_predict\": 1,"
                + "\"scoring_func\": \"softmax\","
                + "\"unknown_future_field\": \"ignore me\""
                + "}";
        Config c = Config.fromJson(json);
        assertEquals(129280, c.vocabSize());
        assertEquals(61, c.numHiddenLayers());
        assertEquals(256, c.nRoutedExperts());
        assertEquals(2048, c.moeIntermediateSize());
        assertEquals(512, c.kvLoraRank());
        assertEquals(64, c.qkRopeHeadDim());
        assertEquals(163840, c.maxPositionEmbeddings());
        assertEquals(1, c.numNextnPredict());
        assertTrue(c.normTopkProb());
        assertEquals("silu", c.hiddenAct());
        // q_lora_rank 为 null 时保留默认值
        assertEquals(1536, c.qLoraRank());
    }

    @Test
    void configRejectsNonObjectJson() {
        assertThrows(IllegalArgumentException.class, () -> Config.fromJson("[1,2,3]"));
    }

    @Test
    void configMoEPlacementFollowsFirstKDenseReplace() {
        Config c = Config.deepseekV3();
        assertFalse(c.usesMoeAt(0), "第 0 层应是稠密层");
        assertTrue(c.usesMoeAt(1), "第 1 层起应是 MoE 层");
        assertTrue(c.usesMoeAt(60));
    }

    @Test
    void configEstimatesParameterCount() {
        Config c = Config.deepseekV3();
        long p = c.estimatedParams();
        // V3 是 671B 参数级；粗估应落在 100B..2T 区间
        assertTrue(p > 100_000_000_000L, "参数量估计过小: " + p);
        assertTrue(p < 2_000_000_000_000L, "参数量估计过大: " + p);
    }

    // ---------- DecoderLayer / Transformer ----------

    @Test
    void transformerStackMatchesConfigLayerCount() {
        Config c = tinyConfig();
        Transformer t = new Transformer(c, 7L);
        assertEquals(c.numHiddenLayers(), t.numLayers());
        for (int i = 0; i < t.numLayers(); i++) {
            assertNotNull(t.layer(i));
            assertEquals(i, t.layer(i).layerIndex());
        }
    }

    @Test
    void firstLayerIsDenseRestAreMoe() {
        Config c = tinyConfig();   // first_k_dense_replace = 1, moe_layer_freq = 1
        Transformer t = new Transformer(c, 7L);
        assertFalse(t.layer(0).isMoeLayer());
        assertNotNull(t.layer(0).denseFfn());
        assertNull(t.layer(0).moe());
        for (int i = 1; i < t.numLayers(); i++) {
            assertTrue(t.layer(i).isMoeLayer(), "第 " + i + " 层应为 MoE 层");
            assertNotNull(t.layer(i).moe());
        }
    }

    @Test
    void decoderLayerPreservesShape() {
        Config c = tinyConfig();
        DecoderLayer layer = new DecoderLayer(c, 1, 3L);
        Tensor x = Tensor.randn(Shape.of(4, c.hiddenSize()), 11L, 0.5f);
        Tensor y = layer.forward(x, 0, null);
        assertEquals(4, y.dim(0));
        assertEquals(c.hiddenSize(), y.dim(1));
    }

    @Test
    void transformerForwardProducesLogitsShape() {
        Config c = tinyConfig();
        Transformer t = new Transformer(c, 5L);
        int[] tokens = {1, 2, 3, 4, 5};
        Tensor logits = t.forward(tokens);
        assertEquals(tokens.length, logits.dim(0));
        assertEquals(c.vocabSize(), logits.dim(1));
    }

    @Test
    void forwardIsPureFunction() {
        // 关键：前向不能偷偷改状态（MoE 的均衡偏置若在前向里更新，
        // 同样的输入两次前向就会给出不同结果，增量解码也不再等于全量解码）
        Config c = tinyConfig();
        Transformer t = new Transformer(c, 9L);
        int[] tokens = {3, 7, 11, 13};
        Tensor a = t.forward(tokens);
        Tensor b = t.forward(tokens);
        assertEquals(a.size(), b.size());
        for (int i = 0; i < a.size(); i++) {
            assertEquals(a.data()[i], b.data()[i], EPS,
                    "两次前向第 " + i + " 个 logit 不一致——前向不是纯函数");
        }
    }

    @Test
    void incrementalDecodingMatchesFullForward() {
        Config c = tinyConfig();
        Transformer t = new Transformer(c, 9L);
        int[] tokens = {3, 7, 11, 13};
        Tensor full = t.forward(tokens);

        // 增量：prefill 前 3 个，再喂第 4 个
        List<MlaCache> caches = t.newCaches();
        Tensor prefill = t.forward(new int[]{tokens[0], tokens[1], tokens[2]}, 0, caches);
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < c.vocabSize(); j++) {
                assertEquals(full.data()[i * c.vocabSize() + j],
                        prefill.data()[i * c.vocabSize() + j], EPS,
                        "prefill 位置 " + i + " 的 logit 不匹配");
            }
        }
        Tensor step = t.forward(new int[]{tokens[3]}, 3, caches);
        for (int j = 0; j < c.vocabSize(); j++) {
            assertEquals(full.data()[3 * c.vocabSize() + j], step.data()[j], EPS,
                    "增量解码最后一个位置的 logit 不匹配");
        }
    }

    @Test
    void eachStepIncrementalMatchesFullForward() {
        Config c = tinyConfig();
        Transformer t = new Transformer(c, 13L);
        int[] tokens = {2, 4, 6};
        Tensor full = t.forward(tokens);

        // 逐个喂：每次都用同一个缓存
        List<MlaCache> caches = t.newCaches();
        for (int i = 0; i < tokens.length; i++) {
            Tensor logits = t.forward(new int[]{tokens[i]}, i, caches);
            float[] last = Transformer.lastLogits(logits);
            float[] expected = new float[c.vocabSize()];
            System.arraycopy(full.data(), i * c.vocabSize(), expected, 0, c.vocabSize());
            for (int j = 0; j < expected.length; j++) {
                assertEquals(expected[j], last[j], EPS,
                        "位置 " + i + " 的 logit 不匹配");
            }
        }
    }

    @Test
    void hiddenStatesShapeMatchesHiddenSize() {
        Config c = tinyConfig();
        Transformer t = new Transformer(c, 21L);
        Tensor h = t.hiddenStates(new int[]{1, 2, 3});
        assertEquals(3, h.dim(0));
        assertEquals(c.hiddenSize(), h.dim(1));
    }

    // ---------- Generator ----------

    @Test
    void generationIsDeterministicForSameSeed() {
        Config c = tinyConfig();
        Transformer t = new Transformer(c, 31L);
        Generator.Options opts = new Generator.Options(0.9f, 0.95f, 10, 1.1f, 12, 1234L);
        int[] prompt = {5, 6, 7};

        int[] a = new Generator(t, opts).generate(prompt);
        int[] b = new Generator(t, opts).generate(prompt);
        assertArrayEquals(a, b, "同 seed 的两次生成必须完全一致");
    }

    @Test
    void generatedTokensStayInVocab() {
        Config c = tinyConfig();
        Transformer t = new Transformer(c, 31L);
        int[] prompt = {5, 6, 7};
        int[] a = new Generator(t, new Generator.Options(1.5f, 1f, 0, 1f, 8, 1L)).generate(prompt);
        int[] b = new Generator(t, new Generator.Options(1.5f, 1f, 0, 1f, 8, 2L)).generate(prompt);
        for (int x : a) {
            assertTrue(x >= 0 && x < c.vocabSize(), "生成了越界的 token: " + x);
        }
        for (int x : b) {
            assertTrue(x >= 0 && x < c.vocabSize(), "生成了越界的 token: " + x);
        }
    }

    @Test
    void greedyGenerationIsStable() {
        Config c = tinyConfig();
        Transformer t = new Transformer(c, 31L);
        Generator.Options greedy = Generator.Options.greedy();
        int[] prompt = {9, 9, 9};
        int[] a = new Generator(t, greedy).generate(prompt);
        int[] b = new Generator(t, greedy).generate(prompt);
        assertArrayEquals(a, b, "贪心解码必须确定");
        assertEquals(greedy.maxNewTokens(), a.length);
    }

    @Test
    void generationStopsAtEos() {
        Config c = tinyConfig();
        Transformer t = new Transformer(c, 31L);
        // 构造一个「总是输出 token 3」的输出头，让 EOS（=3）必然被采到
        float[] w = new float[c.vocabSize() * c.hiddenSize()];
        float[] b = new float[c.vocabSize()];
        b[3] = 10f;
        t.overrideLmHead(new Linear(c.hiddenSize(), c.vocabSize(), w, b));

        Generator.Options greedy = new Generator.Options(0f, 1f, 0, 1f, 20, 1L);
        int[] out = new Generator(t, greedy).generate(new int[]{1, 2}, 3);
        assertEquals(0, out.length, "遇到 EOS 应立即停止，实际生成了 " + out.length + " 个");
    }

    @Test
    void generatorRejectsInvalidOptions() {
        assertThrows(IllegalArgumentException.class,
                () -> new Generator.Options(-1f, 0.9f, 10, 1f, 10, 1L));
        assertThrows(IllegalArgumentException.class,
                () -> new Generator.Options(0.7f, 1.5f, 10, 1f, 10, 1L));
        assertThrows(IllegalArgumentException.class,
                () -> new Generator.Options(0.7f, 0.9f, 10, 0f, 10, 1L));
        assertThrows(IllegalArgumentException.class,
                () -> new Generator.Options(0.7f, 0.9f, 10, 1f, 0, 1L));
    }

    @Test
    void repetitionPenaltyPushesSeenTokensDown() {
        Config c = tinyConfig();
        Transformer t = new Transformer(c, 31L);
        Generator g = new Generator(t, Generator.Options.defaults());
        float[] logits = {0f, 5f, 3f, 0f};
        int[] history = {1};
        int picked = g.sample(logits, history, new Random(1L));
        assertTrue(picked >= 0 && picked < logits.length);
        // 强重复惩罚下，被惩罚过的 token 1 不该再被选中
        Generator g2 = new Generator(t, new Generator.Options(0.7f, 0.9f, 40, 100f, 10, 1L));
        int picked2 = g2.sample(logits, history, new Random(1L));
        assertNotEquals(1, picked2, "强重复惩罚下不该再选到历史 token");
    }

    @Test
    void topKRestrictsCandidateSet() {
        Config c = tinyConfig();
        Transformer t = new Transformer(c, 31L);
        // top-k = 1 等价于贪心
        Generator g = new Generator(t, new Generator.Options(1f, 1f, 1, 1f, 10, 7L));
        float[] logits = {1f, 9f, 3f, 2f};
        for (int i = 0; i < 20; i++) {
            assertEquals(1, g.sample(logits, new int[0], new Random(i)),
                    "top-k=1 时必须总是选概率最高的 token");
        }
    }

    // ---------- MTP ----------

    @Test
    void mtpProducesTwoStepAheadLogits() {
        Config c = tinyConfig();
        Transformer t = new Transformer(c, 41L);
        MultiTokenPrediction mtp = new MultiTokenPrediction(c, 43L, 1,
                t.embedding(), t.lmHead());

        int[] tokens = {1, 2, 3};
        Tensor hidden = t.hiddenStates(tokens);
        int[] next = {2, 3, 4};
        Tensor logits = mtp.forward(hidden, next);
        assertEquals(tokens.length, logits.dim(0));
        assertEquals(c.vocabSize(), logits.dim(1));
    }

    @Test
    void mtpRejectsMismatchedTokenCount() {
        Config c = tinyConfig();
        Transformer t = new Transformer(c, 41L);
        MultiTokenPrediction mtp = new MultiTokenPrediction(c, 43L);
        Tensor hidden = t.hiddenStates(new int[]{1, 2, 3});
        assertThrows(IllegalArgumentException.class,
                () -> mtp.forward(hidden, new int[]{2, 3}));
    }

    @Test
    void mtpRejectsNonPositiveDepth() {
        Config c = tinyConfig();
        assertThrows(IllegalArgumentException.class,
                () -> new MultiTokenPrediction(c, 1L, 0, null, null));
    }

    // ---------- Tokenizer ----------

    @Test
    void tokenizerRoundTripsText() {
        Tokenizer tk = Tokenizer.byteLevel(512);
        String text = "hello world";
        int[] ids = tk.encode(text);
        assertEquals(text.getBytes(java.nio.charset.StandardCharsets.UTF_8).length, ids.length);
        assertEquals(text, tk.decode(ids));
    }

    @Test
    void tokenizerRoundTripsUnicode() {
        Tokenizer tk = Tokenizer.byteLevel(512);
        String text = "深度求索";
        int[] ids = tk.encode(text);
        assertEquals(text, tk.decode(ids));
    }

    @Test
    void tokenizerPreservesSpecialToken() {
        Tokenizer tk = Tokenizer.byteLevel(512);
        int eos = tk.idOf(Tokenizer.END_OF_TEXT);
        assertNotNull(eos);
        int[] ids = tk.encode("a" + Tokenizer.END_OF_TEXT + "b");
        boolean found = false;
        for (int id : ids) {
            if (id == eos) {
                found = true;
            }
        }
        assertTrue(found, "特殊 token 必须被原样保留");
    }

    @Test
    void tokenizerLearnsMergesFromCorpus() {
        List<String> corpus = new ArrayList<>();
        for (int i = 0; i < 20; i++) {
            corpus.add("the quick brown fox jumps over the lazy dog");
        }
        Tokenizer tk = Tokenizer.train(corpus, 300, 30);
        String text = "the quick brown fox";
        int[] ids = tk.encode(text);
        // 学到合并规则后，token 数应该少于字符数
        assertTrue(ids.length < text.length(),
                "学到合并后 token 数(" + ids.length + ") 应少于字符数(" + text.length() + ")");
        assertEquals(text, tk.decode(ids));
    }

    @Test
    void tokenizerByteTokenIsReversible() {
        for (int b = 0; b < 256; b++) {
            String tok = Tokenizer.byteToken(b);
            assertEquals(b, Tokenizer.tokenByte(tok), "字节 " + b + " 往返失败");
        }
    }

    @Test
    void tokenizerDecodeIsStableAfterTraining() {
        List<String> corpus = new ArrayList<>();
        corpus.add("你好世界 hello world");
        corpus.add("你好世界 hello world");
        Tokenizer tk = Tokenizer.train(corpus, 400, 50);
        String text = "你好世界 hello world";
        assertEquals(text, tk.decode(tk.encode(text)));
    }

    @Test
    void tokenizerRejectsUnknownTokenId() {
        Tokenizer tk = Tokenizer.byteLevel(300);
        assertThrows(IllegalArgumentException.class, () -> tk.tokenOf(999999));
    }

    @Test
    void unusedTokensAreNotDecodableAsText() {
        Tokenizer tk = Tokenizer.byteLevel(300);
        Integer unused = tk.idOf("<|unused_0|>");
        assertNotNull(unused);
        // 未使用的 token 没有字节来源，解码应当报错而不是静默返回垃圾
        assertThrows(IllegalArgumentException.class, () -> tk.decode(new int[]{unused}));
    }
}
