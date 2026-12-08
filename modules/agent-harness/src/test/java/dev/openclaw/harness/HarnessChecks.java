package dev.openclaw.harness;

import dev.openclaw.harness.Tool.ToolCall;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * 零依赖测试：不依赖 JUnit，javac 直接编译 + java 直接跑。
 * 这样「克隆下来就能验证」不需要联网拉依赖。
 */
public final class HarnessChecks {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) throws Exception {
        testToolLoop();
        testUnknownTool();
        testPermissionDenies();
        testToolExceptionIsCaught();
        testTimeout();
        testMemoryKeepsSystemAndRecent();
        testMemorySummarizes();
        testSharedStateAcrossTurns();
        testMaxTurnsStops();
        testPathTraversalBlocked();
        testWriteFileRefusesOverwrite();
        System.out.println();
        System.out.println("通过 " + passed + " / 失败 " + failed);
        if (failed > 0) System.exit(1);
    }

    // ---------- 测试 ----------

    public static void testToolLoop() {
        ScriptedModel m = new ScriptedModel()
                .pushCall("remember", Map.of("key", "k", "value", "v"))
                .pushText("done");
        AgentLoop loop = AgentLoop.builder().model(m).tools(BuiltinTools.standard()).build();
        String out = loop.run("go");
        check("工具循环最终返回文本", "done".equals(out));
        check("模型被调用 2 次", m.callCount() == 2);
        check("共享状态已写入", "v".equals(loop.shared().get("k")));
    }

    public static void testUnknownTool() {
        ScriptedModel m = new ScriptedModel()
                .pushCall("nope", Map.of())
                .pushText("ok");
        AgentLoop loop = AgentLoop.builder().model(m).tools(BuiltinTools.standard()).build();
        loop.run("go");
        boolean found = false;
        for (Message msg : loop.transcript()) {
            if (msg.isToolResult() && msg.content().contains("不存在名为 nope")) found = true;
        }
        check("未知工具返回可读错误", found);
    }

    public static void testPermissionDenies() {
        ScriptedModel m = new ScriptedModel()
                .pushCall("remember", Map.of("key", "k", "value", "v"))
                .pushText("ok");
        AgentLoop loop = AgentLoop.builder()
                .model(m).tools(BuiltinTools.standard())
                .permission(Permission.denyAll("测试拒绝"))
                .build();
        loop.run("go");
        boolean denied = false;
        for (Message msg : loop.transcript()) {
            if (msg.isToolResult() && msg.content().contains("权限拒绝")) denied = true;
        }
        check("权限拒绝被回灌给模型", denied);
        check("被拒工具未执行", !loop.shared().containsKey("k"));
    }

    public static void testToolExceptionIsCaught() {
        Tool boom = new Tool() {
            @Override public String name() { return "boom"; }
            @Override public String description() { return "炸"; }
            @Override public Map<String, Object> parameters() { return Map.of("type", "object"); }
            @Override public String execute(ToolContext c, Map<String, Object> a) {
                throw new IllegalStateException("炸了");
            }
        };
        ScriptedModel m = new ScriptedModel().pushCall("boom", Map.of()).pushText("ok");
        AgentLoop loop = AgentLoop.builder().model(m).tool(boom).build();
        String out = loop.run("go");
        check("工具异常不中断循环", "ok".equals(out));
        boolean caught = false;
        for (Message msg : loop.transcript()) {
            if (msg.isToolResult() && msg.content().contains("执行失败")) caught = true;
        }
        check("异常被转成可读文本", caught);
    }

    public static void testTimeout() {
        Tool slow = new Tool() {
            @Override public String name() { return "slow"; }
            @Override public String description() { return "慢"; }
            @Override public Map<String, Object> parameters() { return Map.of("type", "object"); }
            @Override public String execute(ToolContext c, Map<String, Object> a) throws Exception {
                Thread.sleep(5000);
                return "never";
            }
        };
        ScriptedModel m = new ScriptedModel().pushCall("slow", Map.of()).pushText("ok");
        long t0 = System.currentTimeMillis();
        AgentLoop loop = AgentLoop.builder()
                .model(m).tool(slow).toolTimeoutMs(200).maxTurns(3).build();
        String out = loop.run("go");
        long dt = System.currentTimeMillis() - t0;
        check("超时被中断", dt < 3000);
        boolean to = false;
        for (Message msg : loop.transcript()) {
            if (msg.isToolResult() && msg.content().contains("超时")) to = true;
        }
        check("超时文本回灌", to);
        check("超时后仍能返回", out != null);
    }

    public static void testMemoryKeepsSystemAndRecent() {
        Memory mem = new Memory(3);
        mem.add(Message.system("SYS"));
        for (int i = 0; i < 10; i++) mem.add(Message.user("u" + i));
        List<Message> snap = mem.snapshot();
        check("system 消息始终保留", snap.get(0).role() == Message.Role.SYSTEM);
        check("快照长度受限", snap.size() <= 5);
    }

    public static void testMemorySummarizes() {
        Memory mem = new Memory(2, dropped -> "摘要:" + dropped.size() + "条");
        mem.add(Message.system("SYS"));
        for (int i = 0; i < 10; i++) mem.add(Message.user("u" + i));
        List<Message> snap = mem.snapshot();
        boolean hasSummary = false;
        for (Message m : snap) {
            if (m.content() != null && m.content().startsWith("[历史摘要]")) hasSummary = true;
        }
        check("窗口外消息被摘要", hasSummary);
    }

    public static void testSharedStateAcrossTurns() {
        AtomicInteger n = new AtomicInteger();
        Tool counter = new Tool() {
            @Override public String name() { return "counter"; }
            @Override public String description() { return "计数"; }
            @Override public Map<String, Object> parameters() { return Map.of("type", "object"); }
            @Override public String execute(ToolContext c, Map<String, Object> a) {
                return "n=" + c.get("n");
            }
        };
        ScriptedModel m = new ScriptedModel()
                .pushCall("counter", Map.of())
                .pushCall("counter", Map.of())
                .pushText("ok");
        AgentLoop loop = AgentLoop.builder().model(m).tool(counter).build();
        loop.shared().put("n", 7);
        loop.run("go");
        boolean ok = false;
        for (Message msg : loop.transcript()) {
            if (msg.isToolResult() && msg.content().contains("n=7")) ok = true;
        }
        check("工具能读到跨轮共享状态", ok);
    }

    public static void testMaxTurnsStops() {
        ScriptedModel m = new ScriptedModel();
        for (int i = 0; i < 20; i++) m.pushCall("remember", Map.of("k", "v"));
        AgentLoop loop = AgentLoop.builder().model(m).tools(BuiltinTools.standard()).maxTurns(3).build();
        String out = loop.run("go");
        check("达到最大轮数会停", out.contains("最大轮数"));
        check("模型调用不超过 maxTurns", m.callCount() <= 3);
    }

    public static void testPathTraversalBlocked() {
        try {
            Path work = Files.createTempDirectory("harness-t");
            ScriptedModel m = new ScriptedModel()
                    .pushCall("read_file", Map.of("path", "../../etc/passwd"))
                    .pushText("ok");
            AgentLoop loop = AgentLoop.builder().model(m).tools(BuiltinTools.standard()).workDir(work).build();
            loop.run("go");
            boolean blocked = false;
            for (Message msg : loop.transcript()) {
                if (msg.isToolResult() && msg.content().contains("路径越界")) blocked = true;
            }
            check("路径穿越被拦截", blocked);
        } catch (Exception e) {
            check("路径穿越被拦截", false);
        }
    }

    public static void testWriteFileRefusesOverwrite() {
        try {
            Path work = Files.createTempDirectory("harness-t2");
            Files.writeString(work.resolve("exists.txt"), "x");
            ScriptedModel m = new ScriptedModel()
                    .pushCall("write_file", Map.of("path", "exists.txt", "content", "y"))
                    .pushText("ok");
            AgentLoop loop = AgentLoop.builder().model(m).tools(BuiltinTools.standard()).workDir(work).build();
            loop.run("go");
            boolean refused = false;
            for (Message msg : loop.transcript()) {
                if (msg.isToolResult() && msg.content().contains("已存在")) refused = true;
            }
            check("write_file 拒绝覆盖", refused);
            check("原文件未被改", "x".equals(Files.readString(work.resolve("exists.txt"))));
        } catch (Exception e) {
            check("write_file 拒绝覆盖", false);
        }
    }

    // ---------- 断言 ----------

    static void check(String name, boolean ok) {
        if (ok) {
            passed++;
            System.out.println("  ✓ " + name);
        } else {
            failed++;
            System.out.println("  ✗ " + name);
        }
    }
}
