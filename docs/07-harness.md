# Agent Harness 手册（Java 版）

> 面向：会写 Java、不想读 TypeScript 的开发者。
> 目标：看完这一篇，你能在 30 行 Java 代码里搭出一个能跑、能测、能审计的 agent harness。

本文所有代码都可运行，仓库自带 `modules/agent-harness/src/main/java` 与 `modules/agent-harness/src/test/java`，**零第三方依赖**，`javac` 直接编译。

---

## 0. 先回答「网上有没有大神做过文档」

**有，但分散，而且大部分是 TypeScript / Python 的。** 我按「能不能读源码」筛了一遍 2026-12 的现状：

| 项目 | 语言 | License | 状态 | 能读源码 | 结论 |
|------|------|---------|------|---------|------|
| **OpenCode** | TS | MIT | 活跃 | ✅ | 读源码首选，架构清晰 |
| **Google ADK** | Python/TS/Go/**Java**/**Kotlin** | Apache-2.0 | 活跃 | ✅ | 少数有官方 Java/Kotlin 支持的 |
| **LangChain4j** | **Java** | Apache-2.0 | 活跃 | ✅ | Java 生态事实标准 |
| **Spring AI** | **Java** | Apache-2.0 | 活跃 | ✅ | Spring 用户首选 |
| **MCP Java SDK** | **Java** | MIT | 活跃 | ✅ | 官方维护 |
| **Claude Agent SDK** | TS / Python | 专有 | 活跃 | ❌ | 只有 TS/Python |
| **AutoGen / MS Agent Framework** | Python / .NET | **CC-BY-4.0** | 已弃用 | ⚠️ | **坑**：CC-BY 不是软件许可，且已被取代 |
| **Aider** | Python | Apache-2.0 | **2026-05 停更** | ✅ | **坑**：已停止维护 |
| **Roo Code** | TS | Apache-2.0 | **2026-05 停更** | ✅ | **坑**：已停止维护 |
| **Claude Code** | TS | **无 license** | 活跃 | ❌ | **坑**：无 license = 默认保留所有权利，不可合法读改 |

**四个坑要避开**：AutoGen（许可 + 已弃用）、Aider（停更）、Roo Code（停更）、Claude Code（无 license）。

**Java 侧推荐阅读顺序**：

1. **Anthropic《Building Effective Agents》** — <https://www.anthropic.com/research/building-effective-agents>
   讲的是 **workflow vs agent 的架构分界**，不是某个库的 API。这是全网 harness 领域最好的免费文档，而且明确说：**最成功的实现都没用复杂框架，而是用简单可组合的模式**。本文就是照这个思路写的。
2. **LangChain4j Agents 教程** — <https://docs.langchain4j.dev/tutorials/agents/>（Java 示例）
3. **Google ADK** — <https://google.github.io/adk-docs/>（有 Java/Kotlin 文档）
4. **MCP Java SDK** — <https://modelcontextprotocol.io/sdk/java/mcp-client>

---

## 1. Harness 是什么

**Harness = 模型外面那层「骨架 + 护栏」**。模型本身只会「根据上下文输出文本或工具调用」，剩下的全是 harness 的活：

```
用户输入
   │
   ▼
┌──────────────────────────────────────────┐
│  Harness                                 │
│  ┌────────┐  ┌──────────┐  ┌──────────┐  │
│  │ 记忆    │  │ 权限闸门  │  │ 工具注册  │  │
│  │ Memory │  │Permission│  │ Registry │  │
│  └────┬───┘  └────┬─────┘  └────┬─────┘  │
│       └──────────┼───────────┘           │
│            ┌─────▼──────┐                │
│            │ AgentLoop  │ ← 唯一核心     │
│            └─────┬──────┘                │
│                  │                       │
│            ┌─────▼──────┐                │
│            │ ChatModel  │ ← 接口，非 SDK  │
│            └────────────┘                │
└──────────────────────────────────────────┘
```

骨架拆成 **10 个 Java 文件、约 700 行**（含注释），每个文件都能单独读懂：

| 文件 | 职责 |
|------|------|
| `ChatModel.java` | 模型接口（换模型只换实现） |
| `Message.java` | 上下文里的一条消息 |
| `Tool.java` | 工具接口 + ToolCall / ToolSchema 记录 |
| `ToolRegistry.java` | 工具注册与路由 |
| `ToolContext.java` | 工具能看到的上下文（工作目录 + 共享状态） |
| `Memory.java` | 上下文窗口管理 + 摘要压缩 |
| `Permission.java` | 权限闸门 |
| `AgentLoop.java` | **主循环**，所有护栏在这里收口 |
| `BuiltinTools.java` | 5 个开箱即用工具 |
| `ScriptedModel.java` | 剧本模型（测试/演练用，不联网） |

---

## 2. 核心循环（先看这个）

整个 harness 的本质就是一个 for 循环：

```java
for (int turn = 1; turn <= maxTurns; turn++) {
    // 1) 把上下文发给模型
    ChatModel.ChatResponse resp = model.chat(memory.snapshot(), registry.schemas());

    // 2) 模型要调工具 → 执行 → 结果回灌 → 回到 1
    if (resp.toolCalls() != null && !resp.toolCalls().isEmpty()) {
        for (ToolCall call : resp.toolCalls()) {
            memory.add(Message.toolResult(call.id(), executeTool(call)));
        }
        continue;
    }

    // 3) 模型回纯文本 → 结束
    return resp.text();
}
```

**就这么多。** 剩下的都是「怎么把这 30 行做得不会炸」。

### 完整可运行示例

```java
ScriptedModel model = new ScriptedModel()
        .pushCall("list_dir", Map.of("path", "."))
        .pushCall("read_file", Map.of("path", "hello.txt"))
        .pushText("读完了");

AgentLoop loop = AgentLoop.builder()
        .model(model)
        .tools(BuiltinTools.standard())
        .workDir(Path.of("/tmp/work"))
        .maxTurns(12)
        .permission(Permission.all(
                Permission.only(Set.of("list_dir", "read_file")),        // 白名单
                (call, tool) -> tool.name().equals("write_file")
                        ? "写文件被禁止" : null))                       // 黑名单
        .logger(System.out::println)
        .build();

String answer = loop.run("看看目录里有什么");
```

> `ScriptedModel` 是**剧本式模型**：按预设顺序返回响应，不联网、不需要 API key。
> 所有测试和本地演练都用它，所以这套 harness **clone 下来就能验证**。

---

## 3. 工具（Tool）怎么写

工具就是一个 Java 接口，四件事：名字、说明、参数 schema、执行体。

```java
public interface Tool {
    String name();                                     // 模型用它点名
    String description();                              // 模型据此决定用不用
    Map<String, Object> parameters();                 // JSON Schema 风格
    String execute(ToolContext ctx, Map<String, Object> args) throws Exception;
}
```

### 一个完整的自定义工具

```java
public static Tool queryStock() {
    return new Tool() {
        @Override public String name() { return "query_stock"; }

        @Override public String description() {
            return "查询 A 股实时行情。参数 code 是 6 位股票代码，如 600519。";
        }

        @Override public Map<String, Object> parameters() {
            Map<String, Object> props = new LinkedHashMap<>();
            props.put("code", Map.of("type", "string", "description", "6 位股票代码"));
            return Map.of(
                    "type", "object",
                    "properties", props,
                    "required", List.of("code"));
        }

        @Override
        public String execute(ToolContext ctx, Map<String, Object> args) {
            String code = String.valueOf(args.get("code"));
            try {
                return akshare.stock(code);           // 你的真实逻辑
            } catch (Exception e) {
                // 关键：不要把异常抛到 harness 外面，返回可读文本，
                // 模型看到后能自己换条路走
                return "查询失败：" + e.getMessage();
            }
        }
    };
}
```

### 三条实战规矩

1. **`description` 是写给模型的 prompt，不是写给人看的注释。**
   模型靠它决定「什么时候调这个」。写清楚边界条件比写清楚功能有用。

2. **工具失败要返回文本，不要抛异常。**
   harness 虽然也会兜住异常，但兜住后的文本是「[执行失败] …」，信息量远不如你自己写的降级信息。

3. **参数校验放工具里，别指望模型。**
   `parameters()` 里的 `required` 只是给模型看的提示，不是运行时校验。

---

## 4. 权限闸门：模型想干什么，你说了算

这是 harness 存在的核心理由。**模型请求 ≠ 可以执行**。

```java
public interface Permission {
    // 返回 null = 放行；返回字符串 = 拒绝理由
    String check(ToolCall call, Tool tool);
}
```

**拒绝理由会被当成工具结果回灌给模型**，所以要写成模型能理解的话：

```java
Permission gate = Permission.all(
        // 白名单：只允许读
        Permission.only(Set.of("read_file", "list_dir", "query_stock")),
        // 黑名单：写操作要人工确认
        (call, tool) -> tool.name().startsWith("write_")
                ? "写操作需要人工确认，本次已拒绝。"
                : null);
```

内置实现：`allowAll()` / `denyAll(reason)` / `only(Set)` / `all(...)`。

> 生产环境别用 `allowAll()`。

---

## 5. 记忆：上下文窗口管理

模型上下文有上限，但「最近发生的事」必须留着。`Memory` 的策略：

1. `SYSTEM` 消息**永远保留**；
2. 最近 N 条消息**永远保留**（滑动窗口）；
3. 窗口外的老消息**压缩成一条摘要**。

```java
Memory memory = new Memory(
        20,                                                // 保留最近 20 条
        dropped -> "用户之前要求分析过 A、B、C 三只股票");   // 摘要策略
```

摘要器返回 `null` 就不压缩（直接丢弃老消息）。

---

## 6. 工具之间怎么传数据：共享状态

`ToolContext` 带一个 `Map<String,Object> shared`，所有工具、所有轮次共享：

```java
// 工具 A
ctx.put("股票代码", "600519");

// 工具 B（下一轮）
Object code = ctx.get("股票代码");
```

比塞在对话历史里干净得多，也不用自己造 DTO 序列化。

---

## 7. 换成真模型

`ChatModel` 是接口，接谁你自己写。下面用 **LangChain4j**（Java 生态最主流）。

### 依赖

```xml
<dependency>
  <groupId>dev.langchain4j</groupId>
  <artifactId>langchain4j</artifactId>
  <version>1.24.1</version>
</dependency>
<dependency>
  <groupId>dev.langchain4j</groupId>
  <artifactId>langchain4j-ollama</artifactId>
  <version>1.24.1</version>
</dependency>
<dependency>
  <groupId>dev.langchain4j</groupId>
  <artifactId>langchain4j-mcp</artifactId>
  <version>1.24.1-beta34</version>
</dependency>
```

### 把 LangChain4j 的模型包成 `ChatModel`

```java
public final class LangChain4jModel implements ChatModel {
    private final ChatLanguageModel lm;

    public LangChain4jModel(ChatLanguageModel lm) { this.lm = lm; }

    @Override
    public ChatResponse chat(List<Message> messages, List<ToolSchema> tools) {
        // 本仓库 Message -> LangChain4j ChatMessage
        List<dev.langchain4j.data.message.ChatMessage> lc = messages.stream()
                .map(LangChain4jModel::toLc)
                .toList();

        // 工具 schema 转换
        List<ToolSpecification> specs = tools.stream()
                .map(t -> ToolSpecification.builder()
                        .name(t.name())
                        .description(t.description())
                        .parameters(jsonSchema(t.parameters()))
                        .build())
                .toList();

        ChatResponse r = lm.chat(lc, specs);
        List<ToolCall> calls = r.toolExecutionRequests().stream()
                .map(q -> new ToolCall(q.id(), q.name(), q.arguments()))
                .toList();
        return ChatResponse.calls(r.text(), calls);
    }
}
```

Spring AI 同理，实现 `ChatModel` 即可。**harness 的循环、记忆、权限逻辑一行都不用改。**

---

## 8. 接 MCP（工具协议）

MCP 让 harness 复用别人做好的工具，不用自己写。MCP Java SDK 官方维护：

```xml
<dependency>
  <groupId>io.modelcontextprotocol.sdk</groupId>
  <artifactId>mcp</artifactId>
  <version>2.2.0</version>
</dependency>
```

```java
// 启动 MCP 客户端，把远端工具包装成本仓库的 Tool
McpClient client = McpClient.sync(transport)
        .capabilities(ClientCapabilities.builder().tools(true).build())
        .build();

ListToolsResult remote = client.listTools();
for (McpSchema.Tool t : remote.tools()) {
    registry.register(new McpToolAdapter(client, t));   // 适配器：转发调用
}
```

适配器要做的事只有两件：把 MCP 的 schema 转成 `ToolSchema`，把调用转发过去。

---

## 9. 目录结构与运行方式

```
java-harness/
├── pom.xml                     # Maven 配置（依赖可选，核心代码零依赖）
├── README.md                   # 项目首页
├── docs/07-harness.md          # 本手册
└── modules/agent-harness/
    ├── src/main/java/dev/openclaw/harness/
    │   ├── AgentLoop.java      # 主循环
    │   ├── ChatModel.java      # 模型接口
    │   ├── Message.java        # 消息
    │   ├── Memory.java         # 上下文窗口
    │   ├── Permission.java     # 权限闸门
    │   ├── Tool.java           # 工具接口
    │   ├── ToolContext.java    # 工具上下文
    │   ├── ToolRegistry.java   # 工具注册表
    │   ├── BuiltinTools.java   # 内置工具
    │   ├── ScriptedModel.java  # 剧本模型（测试用）
    │   └── Main.java           # 演示入口
    └── src/test/java/dev/openclaw/harness/
        ├── HarnessChecks.java  # 20 条断言，零依赖，可 main 直接跑
        └── HarnessTest.java    # JUnit 包装层，11 个 @Test（mvn test 跑这个）
```

### 零依赖编译 + 跑测试（不需要联网）

```bash
cd java-harness
javac -encoding UTF-8 -d out $(find modules/agent-harness/src/main/java modules/agent-harness/src/test/java -name '*.java' ! -name 'HarnessTest.java')
java -cp out dev.openclaw.harness.HarnessChecks
```

实际输出：

```
  ✓ 工具循环最终返回文本
  ✓ 模型被调用 2 次
  ✓ 共享状态已写入
  ✓ 未知工具返回可读错误
  ✓ 权限拒绝被回灌给模型
  ✓ 被拒工具未执行
  ✓ 工具异常不中断循环
  ✓ 异常被转成可读文本
  ✓ 超时被中断
  ✓ 超时文本回灌
  ✓ 超时后仍能返回
  ✓ system 消息始终保留
  ✓ 快照长度受限
  ✓ 窗口外消息被摘要
  ✓ 工具能读到跨轮共享状态
  ✓ 达到最大轮数会停
  ✓ 模型调用不超过 maxTurns
  ✓ 路径穿越被拦截
  ✓ write_file 拒绝覆盖
  ✓ 原文件未被改

通过 20 / 失败 0
```

### 跑演示

```bash
java -cp out dev.openclaw.harness.Main
```

### Maven 构建

```bash
mvn -B compile         # 编译全部模块（默认零依赖）
mvn -B test            # 跑全部 JUnit（133 个 @Test）
mvn -B -pl modules/agent-harness test   # 只跑 harness 的 11 个 @Test
```

---

## 10. 覆盖了什么、没覆盖什么

### ✅ 已实现

- 工具注册 / 路由 / schema 下发
- 工具执行结果回灌（带 tool_call_id 配对）
- 权限闸门（白名单 / 黑名单 / 组合 / 拒绝理由回灌）
- 工具异常兜底（转成可读文本，不中断循环）
- 工具超时（独立线程 + join + 中断）
- 最大轮数熔断
- 上下文窗口管理 + 摘要压缩 + SYSTEM 消息保护
- 跨轮共享状态
- 路径穿越防护、写操作拒绝覆盖
- 完整对话轨迹（可回放、可审计）

### ❌ 未实现（各家框架的差异化部分，按需自己接）

- 流式输出（SSE / 增量 token）
- 多 agent 编排（supervisor / handoff）
- RAG 与向量检索
- 结构化输出（JSON Schema 强约束）
- 断点续跑 / 持久化会话
- 成本核算与限流

**故意不实现的理由**：Anthropic 那篇明确说，最成功的实现是「简单可组合的模式」，框架越重越难调试。
这套骨架把**必需**的部分做对，把**可选**的部分留成清晰的接入口。

---

## 11. Java 生态框架版本速查（核验于 2026-12-08）

| 构件 | Maven 坐标 | 版本 |
|------|-----------|------|
| LangChain4j | `dev.langchain4j:langchain4j` | 1.24.1 |
| LangChain4j Agentic | `dev.langchain4j:langchain4j-agentic` | 1.24.1-beta34（**实验性**） |
| LangChain4j MCP | `dev.langchain4j:langchain4j-mcp` | 1.24.1-beta34 |
| Spring AI Core | `org.springframework.ai:spring-ai-core` | 1.0.0-M6 |
| Spring AI Chat | `org.springframework.ai:spring-ai-client-chat` | 2.1.0 |
| MCP Java SDK | `io.modelcontextprotocol.sdk:mcp` | 2.2.0 |
| MCP Spring WebFlux | `io.modelcontextprotocol.sdk:mcp-spring-webflux` | 0.18.5 |
| Spring AI Alibaba Graph | `com.alibaba.cloud.ai:spring-ai-alibaba-graph-core` | 2.1.0.1 |
| Google ADK (Java) | `com.google.adk:google-adk` | 1.16.0 |
| Anthropic Java SDK | `com.anthropic:anthropic-java` | 3.18.0 |
| OpenAI Java SDK | `com.openai:openai-java` | 5.0.0 |

> `langchain4j-agentic` 官方标注为 **experimental**，API 会变。生产上优先用稳定的 `langchain4j` 自己拼。

---

## 12. 下一步建议

1. 先跑 `HarnessChecks`（20 条断言，零依赖，秒过），确认环境没问题。
2. 读 `AgentLoop.java`——全文约 160 行，是整个 harness 的心脏。
3. 照第 3 节写一个你自己的工具（哪怕只是查股价），接进 `BuiltinTools.standard()`。
4. 需要真模型时，照第 7 节实现 `ChatModel` 接口；**不要**为了「用上框架」去改 AgentLoop。
5. 要接外部工具，照第 8 节写 MCP 适配器。

---

## 参考

- Anthropic, *Building Effective Agents* — <https://www.anthropic.com/research/building-effective-agents>
- LangChain4j Agents — <https://docs.langchain4j.dev/tutorials/agents/>
- LangChain4j MCP — <https://docs.langchain4j.dev/tutorials/mcp/>
- Google ADK — <https://google.github.io/adk-docs/>
- MCP Java SDK — <https://modelcontextprotocol.io/sdk/java/mcp-client>
- Spring AI Tools — <https://docs.spring.io/spring-ai/reference/api/tools.html>

<!-- project: path:/root/.openclaw/workspace -->
