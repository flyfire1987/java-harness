package dev.openclaw.harness;

import dev.openclaw.harness.Tool.ToolCall;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;

/**
 * Agent 主循环。整个 harness 的骨架就是这个方法：
 *
 * <pre>
 *   1. 把上下文发给模型
 *   2. 模型回「要调工具」→ 执行工具 → 结果回灌 → 回到 1
 *   3. 模型回纯文本 → 结束
 * </pre>
 *
 * 所有护栏都在这里收口：轮数上限、单次工具超时、异常兜底、权限拒绝回灌。
 */
public final class AgentLoop {

    private final ChatModel model;
    private final ToolRegistry registry;
    private final Memory memory;
    private final Permission permission;
    private final Path workDir;
    private final Map<String, Object> shared = new HashMap<>();
    private final int maxTurns;
    private final long toolTimeoutMs;
    private Consumer<String> logger = s -> {};

    public AgentLoop(Builder b) {
        this.model = b.model;
        this.registry = b.registry;
        this.memory = b.memory;
        this.permission = b.permission;
        this.workDir = b.workDir;
        this.maxTurns = b.maxTurns;
        this.toolTimeoutMs = b.toolTimeoutMs;
        if (b.logger != null) this.logger = b.logger;
    }

    public static Builder builder() {
        return new Builder();
    }

    public static final class Builder {
        private ChatModel model;
        private ToolRegistry registry = new ToolRegistry();
        private Memory memory = new Memory(20);
        private Permission permission = Permission.allowAll();
        private Path workDir = Path.of(".");
        private int maxTurns = 12;
        private long toolTimeoutMs = 30_000;
        private Consumer<String> logger;

        public Builder model(ChatModel m) { this.model = m; return this; }
        public Builder tools(ToolRegistry r) { this.registry = r; return this; }
        public Builder tool(Tool t) { this.registry.register(t); return this; }
        public Builder memory(Memory m) { this.memory = m; return this; }
        public Builder permission(Permission p) { this.permission = p; return this; }
        public Builder workDir(Path p) { this.workDir = p; return this; }
        public Builder maxTurns(int n) { this.maxTurns = n; return this; }
        public Builder toolTimeoutMs(long n) { this.toolTimeoutMs = n; return this; }
        public Builder logger(Consumer<String> l) { this.logger = l; return this; }

        public AgentLoop build() {
            if (model == null) throw new IllegalStateException("model 未设置");
            return new AgentLoop(this);
        }
    }

    /** 跑一轮完整对话，返回最终助手文本。 */
    public String run(String userInput) {
        memory.add(Message.user(userInput));
        return run();
    }

    /** 继续跑已有上下文。 */
    public String run() {
        for (int turn = 1; turn <= maxTurns; turn++) {
            List<Message> ctx = memory.snapshot();
            logger.accept("[turn " + turn + "] 上下文 " + ctx.size() + " 条 / 约 "
                    + memory.approxTokens() + " token");

            ChatModel.ChatResponse resp = model.chat(ctx, registry.schemas());

            if (resp == null || (resp.text() == null || resp.text().isBlank())
                    && (resp.toolCalls() == null || resp.toolCalls().isEmpty())) {
                return resp == null ? "" : (resp.text() == null ? "" : resp.text());
            }

            if (resp.text() != null && !resp.text().isBlank()) {
                memory.add(Message.assistant(resp.text()));
            }

            if (resp.toolCalls() == null || resp.toolCalls().isEmpty()) {
                return resp.text() == null ? "" : resp.text();
            }

            memory.add(Message.assistantCalls(resp.text() == null ? "" : resp.text(), resp.toolCalls()));

            for (ToolCall call : resp.toolCalls()) {
                memory.add(Message.toolResult(call.id(), executeTool(call)));
            }
        }
        return "[harness] 达到最大轮数 " + maxTurns + "，已停止。";
    }

    /** 执行一次工具调用，返回要回灌给模型的文本。任何异常都在这里被吃掉。 */
    public String executeTool(ToolCall call) {
        Tool tool = registry.find(call.name()).orElse(null);
        if (tool == null) {
            String msg = "错误：不存在名为 " + call.name() + " 的工具。可用工具：" + registry.names();
            logger.accept("[tool] 未找到 " + call.name());
            return msg;
        }

        String deny = permission.check(call, tool);
        if (deny != null) {
            logger.accept("[tool] 权限拒绝 " + call.name());
            return "[权限拒绝] " + deny;
        }

        long start = System.currentTimeMillis();
        try {
            String out = runWithTimeout(tool, call);
            logger.accept("[tool] " + call.name() + " ok " + (System.currentTimeMillis() - start) + "ms");
            return out == null ? "(工具返回空)" : out;
        } catch (TimeoutException te) {
            logger.accept("[tool] " + call.name() + " 超时 " + toolTimeoutMs + "ms");
            return "[超时] 工具 " + call.name() + " 执行超过 " + toolTimeoutMs + "ms 被中止。";
        } catch (Exception e) {
            logger.accept("[tool] " + call.name() + " 异常 " + e);
            return "[执行失败] 工具 " + call.name() + " 抛出异常：" + e.getClass().getSimpleName()
                    + (e.getMessage() == null ? "" : (" — " + e.getMessage()));
        }
    }

    private String runWithTimeout(Tool tool, ToolCall call) throws Exception {
        if (toolTimeoutMs <= 0) {
            return tool.execute(new ToolContext(workDir, shared), call.arguments());
        }
        final Object[] box = new Object[2];
        Thread t = new Thread(() -> {
            try {
                box[0] = tool.execute(new ToolContext(workDir, shared), call.arguments());
            } catch (Exception e) {
                box[1] = e;
            }
        }, "tool-" + call.name());
        t.setDaemon(true);
        t.start();
        t.join(toolTimeoutMs);
        if (t.isAlive()) {
            t.interrupt();
            throw new TimeoutException();
        }
        if (box[1] != null) {
            Exception e = (Exception) box[1];
            throw e;
        }
        return (String) box[0];
    }

    private static final class TimeoutException extends Exception {}

    public Memory memory() {
        return memory;
    }

    public ToolRegistry registry() {
        return registry;
    }

    /** 跨轮共享状态，工具之间可以用它传东西。 */
    public Map<String, Object> shared() {
        return shared;
    }

    /** 完整对话轨迹，便于调试与回放。 */
    public List<Message> transcript() {
        return new ArrayList<>(memory.snapshot());
    }
}
