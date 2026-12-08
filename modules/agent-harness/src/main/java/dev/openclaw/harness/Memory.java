package dev.openclaw.harness;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;

/**
 * 上下文窗口管理。harness 里最容易踩坑的地方：模型上下文有上限，
 * 但「最近发生的事」又必须留着。
 *
 * 这里的策略很简单但够用：
 *   1. system 消息永远保留；
 *   2. 最近 N 条消息永远保留（滑动窗口）；
 *   3. 窗口外的老消息压缩成一条摘要（由外部传入摘要器，默认取第一条 USER 消息）。
 */
public final class Memory {

    private final Deque<Message> messages = new ArrayDeque<>();
    private final int keepRecent;
    private final Summarizer summarizer;
    private int droppedCount = 0;

    public Memory(int keepRecent) {
        this(keepRecent, m -> null);
    }

    public Memory(int keepRecent, Summarizer summarizer) {
        this.keepRecent = Math.max(1, keepRecent);
        this.summarizer = summarizer == null ? m -> null : summarizer;
    }

    /** 把被挤出窗口的消息压缩成一句话；返回 null 表示不压缩。 */
    public interface Summarizer {
        String summarize(List<Message> dropped);
    }

    public void add(Message m) {
        messages.addLast(m);
    }

    public void addAll(List<Message> ms) {
        messages.addAll(ms);
    }

    /** 当前上下文快照（已应用压缩）。 */
    public List<Message> snapshot() {
        List<Message> all = new ArrayList<>(messages);
        if (all.size() <= keepRecent + 1) return all;

        List<Message> system = new ArrayList<>();
        int start = 0;
        while (start < all.size() && all.get(start).role() == Message.Role.SYSTEM) {
            system.add(all.get(start));
            start++;
        }

        List<Message> body = new ArrayList<>(all.subList(start, all.size()));
        int keepFrom = Math.max(0, body.size() - keepRecent);
        List<Message> dropped = new ArrayList<>(body.subList(0, keepFrom));
        List<Message> kept = new ArrayList<>(body.subList(keepFrom, body.size()));

        String summary = summarizer.summarize(dropped);
        List<Message> out = new ArrayList<>(system);
        if (summary != null && !summary.isBlank()) {
            out.add(Message.system("[历史摘要] " + summary));
        }
        out.addAll(kept);
        return out;
    }

    public int size() {
        return messages.size();
    }

    public int droppedCount() {
        return droppedCount;
    }

    public void clear() {
        messages.clear();
    }

    /** 粗略估算上下文 token 数。 */
    public int approxTokens() {
        int t = 0;
        for (Message m : snapshot()) t += m.approxTokens();
        return t;
    }
}
