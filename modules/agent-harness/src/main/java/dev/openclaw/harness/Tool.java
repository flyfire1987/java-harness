package dev.openclaw.harness;

import java.util.List;
import java.util.Map;

/**
 * 一个可被模型调用的工具。
 *
 * harness 的核心约定：模型只负责「说要调哪个工具、带什么参数」，
 * 真正的执行、权限判断、错误兜底全部由 harness 负责。
 */
public interface Tool {

    /** 工具名，模型用它来点名。要求唯一、见名知意。 */
    String name();

    /** 给模型看的说明：什么时候该用这个工具。 */
    String description();

    /** 参数 schema（JSON Schema 风格），告诉模型这个工具要什么。 */
    Map<String, Object> parameters();

    /** 真正执行。抛异常不要紧，harness 会兜住并把错误文本回灌给模型。 */
    String execute(ToolContext ctx, Map<String, Object> args) throws Exception;

    /** 模型发起的一次工具调用。 */
    record ToolCall(String id, String name, Map<String, Object> arguments) {}

    /** 工具的可序列化描述，发给模型用。 */
    record ToolSchema(String name, String description, Map<String, Object> parameters) {}
}
