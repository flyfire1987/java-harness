package dev.openclaw.harness;

import dev.openclaw.harness.Tool.ToolCall;
import dev.openclaw.harness.Tool.ToolSchema;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * 剧本式模型：按预设顺序返回响应，不联网。
 * 用来跑通 harness 的测试，也用来在没配模型时本地演练。
 */
public final class ScriptedModel implements ChatModel {

    private final List<ChatResponse> script = new ArrayList<>();
    private int idx = 0;
    private final List<List<Message>> received = new ArrayList<>();

    public ScriptedModel push(ChatResponse r) {
        script.add(r);
        return this;
    }

    public ScriptedModel pushText(String t) {
        return push(ChatResponse.text(t));
    }

    public ScriptedModel pushCall(String name, Map<String, Object> args) {
        return push(ChatResponse.calls("", List.of(new ToolCall("call-" + idx, name, args))));
    }

    @Override
    public ChatResponse chat(List<Message> messages, List<ToolSchema> tools) {
        received.add(List.copyOf(messages));
        if (idx >= script.size()) return ChatResponse.text("(剧本已用尽)");
        return script.get(idx++);
    }

    public int callCount() {
        return idx;
    }

    public List<List<Message>> received() {
        return received;
    }
}
