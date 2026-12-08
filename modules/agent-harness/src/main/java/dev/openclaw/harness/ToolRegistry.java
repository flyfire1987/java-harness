package dev.openclaw.harness;

import dev.openclaw.harness.Tool.ToolSchema;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/** 工具注册表：决定模型能看到哪些工具，以及名字到实现的路由。 */
public final class ToolRegistry {

    private final Map<String, Tool> tools = new LinkedHashMap<>();

    public ToolRegistry register(Tool tool) {
        if (tools.containsKey(tool.name())) {
            throw new IllegalArgumentException("duplicate tool: " + tool.name());
        }
        tools.put(tool.name(), tool);
        return this;
    }

    public Optional<Tool> find(String name) {
        return Optional.ofNullable(tools.get(name));
    }

    public Tool require(String name) {
        Tool t = tools.get(name);
        if (t == null) throw new IllegalArgumentException("unknown tool: " + name);
        return t;
    }

    public List<ToolSchema> schemas() {
        List<ToolSchema> out = new ArrayList<>();
        for (Tool t : tools.values()) {
            out.add(new ToolSchema(t.name(), t.description(), t.parameters()));
        }
        return out;
    }

    public Set<String> names() {
        return tools.keySet();
    }

    public int size() {
        return tools.size();
    }
}
