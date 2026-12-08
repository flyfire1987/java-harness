package dev.openclaw.harness;

import dev.openclaw.harness.Tool.ToolCall;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * 可直接运行的演示：不需要联网、不需要任何模型 API key。
 *
 * 用法：
 *   javac -d out $(find src/main/java -name '*.java')
   java -cp out dev.openclaw.harness.Main
 */
public final class Main {

    public static void main(String[] args) throws Exception {
        Path work = Files.createTempDirectory("harness-demo");
        Files.writeString(work.resolve("hello.txt"), "你好，harness。\n第二行。\n");

        ScriptedModel model = new ScriptedModel()
                .pushCall("list_dir", Map.of("path", "."))
                .pushCall("read_file", Map.of("path", "hello.txt"))
                .pushCall("remember", Map.of("key", "mood", "value", "平静"))
                .pushCall("recall", Map.of("key", "mood"))
                .pushCall("write_file", Map.of("path", "../escape.txt", "content", "x"))
                .pushCall("nonexistent_tool", Map.of())
                .pushText("全部完成：读到了文件，记住并取回了 mood，越界写入被拒绝。");

        AgentLoop loop = AgentLoop.builder()
                .model(model)
                .tools(BuiltinTools.standard())
                .workDir(work)
                .maxTurns(12)
                .permission(Permission.all(
                        Permission.only(Set.of("list_dir", "read_file", "remember", "recall")),
                        (call, tool) -> tool.name().equals("write_file")
                                ? "写文件在本演示中被禁止。" : null))
                .logger(System.out::println)
                .build();

        System.out.println("=== 运行 ===");
        String out = loop.run("看看目录里有什么，读一下 hello.txt，然后记住 mood=平静并取回它。");
        System.out.println();
        System.out.println("=== 最终回答 ===");
        System.out.println(out);
        System.out.println();
        System.out.println("=== 轨迹（最后 4 条）===");
        List<Message> tr = loop.transcript();
        for (int i = Math.max(0, tr.size() - 4); i < tr.size(); i++) {
            Message m = tr.get(i);
            String c = m.content() == null ? "" : m.content();
            if (c.length() > 90) c = c.substring(0, 90) + "…";
            System.out.println("  [" + m.role() + "] " + c.replace("\n", " "));
        }
        System.out.println();
        System.out.println("共享状态: " + loop.shared());
        System.out.println("模型被调用 " + model.callCount() + " 次");
    }
}
