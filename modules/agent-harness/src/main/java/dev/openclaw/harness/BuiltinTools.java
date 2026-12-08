package dev.openclaw.harness;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

/** 一组开箱即用的工具，演示「工具该怎么写」。 */
public final class BuiltinTools {

    private BuiltinTools() {}

    /** 读文件。 */
    public static Tool readFile() {
        return new Tool() {
            @Override public String name() { return "read_file"; }

            @Override public String description() {
                return "读取工作目录下的文本文件，返回文件内容。适合查看配置、日志、代码。";
            }

            @Override public Map<String, Object> parameters() {
                Map<String, Object> props = new LinkedHashMap<>();
                props.put("path", Map.of("type", "string", "description", "相对工作目录的文件路径"));
                return Map.of("type", "object", "properties", props, "required", List.of("path"));
            }

            @Override public String execute(ToolContext ctx, Map<String, Object> args) throws IOException {
                String rel = String.valueOf(args.get("path"));
                Path p = ctx.workDir().resolve(rel).normalize();
                if (!p.startsWith(ctx.workDir().toAbsolutePath().normalize())) {
                    return "[拒绝] 路径越界：" + rel;
                }
                if (!Files.exists(p)) return "[未找到] " + rel;
                if (Files.size(p) > 512_000) return "[过大] 文件超过 500KB，不予读取。";
                return Files.readString(p, StandardCharsets.UTF_8);
            }
        };
    }

    /** 列目录。 */
    public static Tool listDir() {
        return new Tool() {
            @Override public String name() { return "list_dir"; }

            @Override public String description() {
                return "列出工作目录下的文件和子目录。";
            }

            @Override public Map<String, Object> parameters() {
                Map<String, Object> props = new LinkedHashMap<>();
                props.put("path", Map.of("type", "string", "description", "相对工作目录的路径，默认当前目录"));
                return Map.of("type", "object", "properties", props);
            }

            @Override public String execute(ToolContext ctx, Map<String, Object> args) throws IOException {
                String rel = args.get("path") == null ? "." : String.valueOf(args.get("path"));
                Path p = ctx.workDir().resolve(rel).normalize();
                if (!Files.isDirectory(p)) return "[非目录] " + rel;
                try (Stream<Path> s = Files.list(p)) {
                    List<String> names = s.map(x -> x.getFileName().toString()).sorted().toList();
                    return names.isEmpty() ? "(空目录)" : String.join("\n", names);
                }
            }
        };
    }

    /** 写文件（harness 里最危险的一个，务必配 Permission 闸门）。 */
    public static Tool writeFile() {
        return new Tool() {
            @Override public String name() { return "write_file"; }

            @Override public String description() {
                return "写入文本文件，会覆盖同名文件。需要谨慎使用。";
            }

            @Override public Map<String, Object> parameters() {
                Map<String, Object> props = new LinkedHashMap<>();
                props.put("path", Map.of("type", "string", "description", "相对工作目录的路径"));
                props.put("content", Map.of("type", "string", "description", "要写入的文本"));
                return Map.of("type", "object", "properties", props, "required", List.of("path", "content"));
            }

            @Override public String execute(ToolContext ctx, Map<String, Object> args) throws IOException {
                String rel = String.valueOf(args.get("path"));
                Path p = ctx.workDir().resolve(rel).normalize();
                if (!p.startsWith(ctx.workDir().toAbsolutePath().normalize())) {
                    return "[拒绝] 路径越界：" + rel;
                }
                if (Files.exists(p)) {
                    return "[拒绝] 文件已存在，不允许覆盖：" + rel;
                }
                if (p.getParent() != null) Files.createDirectories(p.getParent());
                Files.writeString(p, String.valueOf(args.get("content")), StandardCharsets.UTF_8);
                return "已写入 " + rel + "（" + Files.size(p) + " 字节）";
            }
        };
    }

    /** 记住一个值，跨轮共享。 */
    public static Tool remember() {
        return new Tool() {
            @Override public String name() { return "remember"; }

            @Override public String description() {
                return "把一个键值对存进共享状态，供后续步骤读取。";
            }

            @Override public Map<String, Object> parameters() {
                Map<String, Object> props = new LinkedHashMap<>();
                props.put("key", Map.of("type", "string", "description", "键"));
                props.put("value", Map.of("type", "string", "description", "值"));
                return Map.of("type", "object", "properties", props, "required", List.of("key", "value"));
            }

            @Override public String execute(ToolContext ctx, Map<String, Object> args) {
                String k = String.valueOf(args.get("key"));
                ctx.put(k, args.get("value"));
                return "已记住 " + k;
            }
        };
    }

    /** 回忆共享状态里的值。 */
    public static Tool recall() {
        return new Tool() {
            @Override public String name() { return "recall"; }

            @Override public String description() {
                return "按键读取之前记住的值。";
            }

            @Override public Map<String, Object> parameters() {
                Map<String, Object> props = new LinkedHashMap<>();
                props.put("key", Map.of("type", "string", "description", "键"));
                return Map.of("type", "object", "properties", props, "required", List.of("key"));
    }

            @Override public String execute(ToolContext ctx, Map<String, Object> args) {
                Object v = ctx.get(String.valueOf(args.get("key")));
                return v == null ? "(没有这个键)" : String.valueOf(v);
            }
        };
    }

    /** 把常用工具打包注册。 */
    public static ToolRegistry standard() {
        ToolRegistry r = new ToolRegistry();
        r.register(listDir());
        r.register(readFile());
        r.register(writeFile());
        r.register(remember());
        r.register(recall());
        return r;
    }
}
