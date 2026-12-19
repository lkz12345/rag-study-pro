"""多轮指代消解（Query Rewriting）与多查询扩展（Multi-Query Expansion）。

无 LLM 也能运行的确定性实现：
- 指代消解：检测到代词/省略式追问时，把上一轮用户问题拼到当前问题前，形成可独立检索的完整问题；
- 多查询扩展：原问题 + 去虚词后的关键词查询 + 领域词表扩展查询，三路分别召回后用 RRF 融合。
"""
import re

from .textutil import extract_keywords

_ANAPHORA = re.compile(
    r"(它|它们|他|他们|这个|那个|这种|那种|这些|那些|该|此|其|上面|上述|前面|刚才|这样|那样|"
    r"那如果|那末|那么|那它|那这个|那这种|那它们)"
)


def _history_questions(history) -> list[str]:
    out: list[str] = []
    if not history:
        return out
    for item in history:
        if isinstance(item, str):
            s = item.strip()
        elif isinstance(item, dict):
            if item.get("role") not in (None, "user"):
                continue
            s = str(item.get("content") or item.get("question") or "").strip()
        else:
            continue
        if s:
            out.append(s)
    return out


def is_followup(question: str) -> bool:
    q = question.strip()
    if _ANAPHORA.search(q):
        return True
    if q.startswith("那") or q.startswith("还有") or q.startswith("另外"):
        return True
    if q.endswith("呢？") or q.endswith("呢?") or q == "呢":
        return True
    return False


def resolve_followup(question: str, history=None) -> str:
    """把依赖上文的追问改写成独立完整的问题；非追问或没有历史时原样返回。"""
    q = question.strip()
    prev = _history_questions(history)
    if not prev or not is_followup(q):
        return q
    last = prev[-1]
    # 同一追问被重复提交时，历史里已经包含它，直接复用避免重复拼接、保证缓存命中
    if last == q or last.endswith(" " + q):
        return last
    # 问题过长时只保留上一轮问题，全量拼接也控制在 240 字以内
    combined = f"{last} {q}".strip()
    if len(combined) > 240:
        combined = combined[:240]
    return combined


# 领域词表：键为小写术语，值为同义/上下位/相关考点扩展
DOMAIN_LEXICON: dict[str, str] = {
    "tcp": "TCP 三次握手 四次挥手 可靠传输 拥塞控制 滑动窗口",
    "udp": "UDP 无连接 不可靠 传输层",
    "https": "HTTPS TLS 握手 证书 对称加密 非对称加密",
    "http": "HTTP HTTPS 请求 响应 状态码 报文",
    "dns": "DNS 域名解析 递归查询 迭代查询",
    "arp": "ARP 地址解析 IP MAC",
    "cidr": "CIDR 子网掩码 可用主机地址 网络号 广播地址",
    "mvcc": "MVCC 多版本并发控制 ReadView 快照读 当前读",
    "readview": "ReadView 活跃事务 ReadView 可见性 读已提交 可重复读",
    "innodb": "InnoDB 聚簇索引 B+树 事务 锁",
    "b+树": "B+树 叶子节点 双向链表 回表 覆盖索引 最左前缀",
    "索引": "索引 B+树 聚簇索引 回表 覆盖索引 最左前缀 索引失效",
    "事务": "事务 ACID 隔离级别 脏读 不可重复读 幻读",
    "隔离级别": "读未提交 读已提交 可重复读 串行化 脏读 不可重复读 幻读",
    "redo": "redo log 重做日志 WAL 崩溃恢复 两阶段提交",
    "undo": "undo log 回滚日志 回滚 版本链 MVCC",
    "binlog": "binlog 两阶段提交 主从复制 归档日志",
    "jvm": "JVM 运行时内存 堆 栈 方法区 GC 垃圾回收",
    "gc": "垃圾回收 可达性分析 标记清除 复制 收集器 CMS G1",
    "hashmap": "HashMap 数组 链表 红黑树 扩容 ConcurrentHashMap",
    "synchronized": "synchronized 锁升级 偏向锁 轻量级锁 重量级锁 volatile",
    "volatile": "volatile 可见性 有序性 synchronized",
    "aop": "AOP 切面 动态代理 JDK CGLIB",
    "spring": "Spring IoC AOP Bean 循环依赖 动态代理",
    "jpa": "JPA N+1 懒加载 抓取策略 分页",
    "vue": "Vue 响应式 Proxy 虚拟 DOM 组件 生命周期",
    "bfc": "BFC 块级格式化上下文 浮动 高度塌陷 margin 合并",
    "闭包": "闭包 作用域链 私有变量 内存",
    "事件循环": "事件循环 宏任务 微任务 Promise setTimeout",
    "epoll": "epoll select poll IO多路复用 红黑树 回调",
    "select": "select poll epoll IO多路复用",
    "kmp": "KMP next数组 前缀函数 字符串匹配",
    "dijkstra": "Dijkstra 最短路径 负权边 优先队列",
    "prim": "Prim Kruskal 最小生成树 稠密图 稀疏图",
    "快速排序": "快速排序 基准 划分 最坏 平方级 优化",
    "归并排序": "归并排序 分治 稳定 nlogn",
    "cache": "Cache 映射 直接映射 组相联 全相联 命中率 平均访问时间",
    "流水线": "指令流水线 数据冒险 控制冒险 旁路 分支预测",
    "补码": "补码 原码 反码 溢出 范围",
    "er": "ER图 实体 联系 关系模式 多对多",
    "rag": "RAG 检索增强生成 Recall@k MRR 重排 幻觉",
    "transformer": "Transformer 自注意力 缩放点积 位置编码 多头注意力",
    "注意力": "自注意力 缩放点积 多头注意力 复杂度",
    "过拟合": "过拟合 欠拟合 正则化 交叉验证 评估指标",
    "scrum": "Scrum 角色 会议 迭代 敏捷",
    "设计模式": "设计模式 单例 工厂 策略模式 行为型 结构型",
    "白盒": "白盒测试 语句覆盖 判定覆盖 条件覆盖 路径覆盖",
    "进程": "进程 线程 PCB 资源分配 调度 通信",
    "线程": "线程 进程 共享地址空间 调度",
    "死锁": "死锁 四个必要条件 银行家算法 安全状态 预防 避免",
    "虚拟内存": "虚拟内存 缺页中断 页面置换 LRU FIFO CLOCK OPT Belady",
    "页面置换": "页面置换 FIFO LRU OPT CLOCK Belady",
    "滑动窗口": "滑动窗口 流量控制 拥塞控制 接收窗口 发送窗口",
    "springboot": "Spring Boot 自动配置 starter 启动",
    "我的": "",  # 占位，避免误触发
}


def lexicon_expand(query: str, max_chars: int = 180) -> str:
    q = query.lower()
    hits: list[str] = []
    seen: set[str] = set()
    for term in sorted(DOMAIN_LEXICON, key=len, reverse=True):
        if not term or not DOMAIN_LEXICON[term]:
            continue
        if term.isascii():
            matched = re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", q) is not None
        else:
            matched = term in q
        if matched:
            exp = DOMAIN_LEXICON[term]
            if exp not in seen:
                seen.add(exp)
                hits.append(exp)
    extra = " ".join(hits)
    if not extra:
        return ""
    text = f"{query} {extra}"
    return text[:max_chars].strip()


def expand_queries(question: str) -> list[tuple[str, str]]:
    """返回 [(kind, query_text), ...]，至少包含 original 一项，按顺序去重。"""
    out: list[tuple[str, str]] = [("original", question)]
    seen = {question.strip().lower()}
    kw = extract_keywords(question)
    if kw and kw.lower() not in seen and len(kw) >= 2:
        out.append(("keywords", kw))
        seen.add(kw.lower())
    lex = lexicon_expand(question)
    if lex and lex.lower() not in seen:
        base_kw = {t for _, t in out}
        if lex not in base_kw:
            out.append(("lexicon", lex))
    return out