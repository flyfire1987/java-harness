package dev.openclaw.harness;

import dev.openclaw.harness.Tool.ToolCall;
import dev.openclaw.harness.Tool.ToolSchema;
import java.util.List;

/**
 * 模型接口。harness 只依赖这个接口，不依赖任何具体厂商 SDK。
 * 换模型 = 换一个实现类，循环/记忆/权限逻辑一行都不用改。
 */
public interface ChatModel {

    ChatResponse chat(List<Message> messages, List<ToolSchema> tools);

    record ChatResponse(String text, List<ToolCall> toolCalls) {
        public static ChatResponse text(String t) {
            return new ChatResponse(t, List.of());
        }

        public static ChatResponse calls(String t, List<ToolCall> c) {
            return new ChatResponse(t, c);
        }
    }
}
