package dev.openclaw.harness;

import dev.openclaw.harness.Tool.ToolCall;

/**
 * 权限闸门：模型想调什么工具，由你决定放不放行。
 *
 * 关键设计：权限判断发生在「执行前」，而且返回的是**给人看的文本**，
 * 模型看到这段文本就知道被拒了，可以换条路走。
 */
public interface Permission {

    /**
     * @param call 待执行的工具调用
     * @param tool 该工具的实现
     * @return 放行返回 null；拒绝则返回拒绝理由（会作为工具结果回灌给模型）
     */
    String check(ToolCall call, Tool tool);

    /** 全部放行（仅建议用于测试）。 */
    static Permission allowAll() {
        return (call, tool) -> null;
    }

    /** 全部拒绝。 */
    static Permission denyAll(String reason) {
        return (call, tool) -> reason;
    }

    /** 白名单：只允许指定工具名。 */
    static Permission only(java.util.Set<String> allowed) {
        return (call, tool) -> allowed.contains(call.name())
                ? null
                : "工具 " + call.name() + " 未获授权，已拒绝执行。";
    }

    /** 组合：所有闸门都通过才放行。 */
    static Permission all(Permission... gates) {
        return (call, tool) -> {
            for (Permission g : gates) {
                String deny = g.check(call, tool);
                if (deny != null) return deny;
            }
            return null;
        };
    }
}
