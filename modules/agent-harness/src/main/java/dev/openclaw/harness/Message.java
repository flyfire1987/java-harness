package dev.openclaw.harness;

import dev.openclaw.harness.Tool.ToolCall;
import java.util.List;

/** 上下文里的一条消息。 */
public record Message(Role role, String content, List<ToolCall> toolCalls, String toolCallId) {

    public enum Role { SYSTEM, USER, ASSISTANT, TOOL }

    public static Message system(String content) {
        return new Message(Role.SYSTEM, content, List.of(), null);
    }

    public static Message user(String content) {
        return new Message(Role.USER, content, List.of(), null);
    }

    public static Message assistant(String content) {
        return new Message(Role.ASSISTANT, content, List.of(), null);
    }

    /** 助手既说了话，又请求调用工具。 */
    public static Message assistantCalls(String content, List<ToolCall> calls) {
        return new Message(Role.ASSISTANT, content, calls, null);
    }

    /** 工具执行结果，回灌给模型。 */
    public static Message toolResult(String toolCallId, String content) {
        return new Message(Role.TOOL, content, List.of(), toolCallId);
    }

    public boolean isToolResult() {
        return role == Role.TOOL;
    }

    /** 粗略 token 估算：中文 1 字≈1 token，其他 4 字符≈1 token。 */
    public int approxTokens() {
        if (content == null || content.isEmpty()) return 0;
        int cjk = 0, other = 0;
        for (char c : content.toCharArray()) {
            if (c >= 0x4E00 && c <= 0x9FFF) cjk++; else other++;
        }
        return cjk + other / 4 + 1;
    }
}
