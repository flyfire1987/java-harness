package dev.openclaw.harness;

import java.nio.file.Path;
import java.util.Map;

/** 工具执行时能看到的上下文：工作目录 + 跨轮共享状态。 */
public record ToolContext(Path workDir, Map<String, Object> shared) {

    public Object get(String key) {
        return shared.get(key);
    }

    public void put(String key, Object value) {
        shared.put(key, value);
    }
}
