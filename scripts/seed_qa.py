"""生成核心评测集 data/eval/qa_core.jsonl = v1 的 74 条单轮题 + 24 条多轮追问（带 history）；
再由 scripts/expand_qa.py 扩展为 data/eval/qa.jsonl（342 条）。

用法：python scripts/seed_qa.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/eval/qa_v1.jsonl"
OUT = ROOT / "data/eval/qa_core.jsonl"

FOLLOWUPS = [
    {
        "history": ["MVCC 里的 ReadView 包含哪些内容，可见性怎么判断？"],
        "question": "那在读已提交和可重复读下，它分别是多久生成一次？",
        "gold_docs": ["db/mvcc-lock.md"],
        "reference": "读已提交每条语句生成新 ReadView；可重复读只在事务第一次快照读时生成一次。",
    },
    {
        "history": ["TCP 建立连接为什么是三次握手而不是两次？"],
        "question": "那第三次握手的确认号是多少，双方之后进入什么状态？",
        "gold_docs": ["net/tcp-handshake.md"],
        "reference": "确认号 y+1；客户端发送 ACK 后双方进入 ESTABLISHED。",
    },
    {
        "history": ["TIME_WAIT 状态为什么要等 2MSL？"],
        "question": "那大量连接停在这个状态会有什么问题，怎么缓解？",
        "gold_docs": ["net/tcp-handshake.md"],
        "reference": "大量 TIME_WAIT 会占用端口，可开启端口复用或调整内核参数缓解。",
    },
    {
        "history": ["TCP 收到三个重复的 ACK 之后会发生什么？快恢复怎么调整窗口？"],
        "question": "那如果是超时重传，窗口和阈值又怎么变？",
        "gold_docs": ["net/tcp-reliability.md"],
        "reference": "超时重传时阈值减半，拥塞窗口重置为 1，重新慢开始。",
    },
    {
        "history": ["进程和线程有什么区别，各自是资源分配还是调度的基本单位？"],
        "question": "那它们之间通信有哪些方式？",
        "gold_docs": ["os/process-thread.md"],
        "reference": "进程通信有管道、消息队列、共享内存、信号量、Socket；共享内存最快，需同步互斥；线程共享内存但要加锁。",
    },
    {
        "history": ["页面置换算法里 FIFO 和 LRU 有什么区别？"],
        "question": "那它和 OPT 相比，哪个能作为理论最优基准？",
        "gold_docs": ["os/memory.md"],
        "reference": "OPT 最佳置换无法实现，但可作基准；LRU 性能接近 OPT；FIFO 会出现 Belady 异常。",
    },
    {
        "history": ["死锁的四个必要条件是什么？银行家算法在哪个阶段起作用？"],
        "question": "那它具体是怎么判断系统处于安全状态的？",
        "gold_docs": ["os/deadlock.md"],
        "reference": "银行家算法计算进程剩余需求，寻找安全序列使所有进程能顺序完成，找不到就不批准本次分配。",
    },
    {
        "history": ["InnoDB 的聚簇索引和二级索引有什么区别？"],
        "question": "那普通索引查到主键后还要做什么，怎么避免？",
        "gold_docs": ["db/index-btree.md"],
        "reference": "二级索引叶子节点存主键，查到后要回表查完整行；覆盖索引让所需列都在索引里可避免回表。",
    },
    {
        "history": ["binlog 和 redo log 为什么要两阶段提交？"],
        "question": "那它当时只写到一半系统就崩溃了，重启后会怎么处理？",
        "gold_docs": ["db/log-recovery.md"],
        "reference": "redo 处于 prepare 状态时看对应 binlog 是否完整：完整则提交，不完整则回滚。",
    },
    {
        "history": ["synchronized 的锁升级过程是怎样的？"],
        "question": "那它和 volatile 的区别是什么？",
        "gold_docs": ["java/concurrency.md"],
        "reference": "synchronized 保证原子性、可见性、有序性；volatile 只保证可见性和有序性，不保证原子性。",
    },
    {
        "history": ["线程池的核心参数有哪些，任务提交后的执行流程是什么？"],
        "question": "那队列满了之后它会怎么办，有哪些拒绝策略？",
        "gold_docs": ["java/concurrency.md"],
        "reference": "队列满后扩容到最大线程数，仍满则执行拒绝策略：AbortPolicy、DiscardPolicy、DiscardOldestPolicy、CallerRunsPolicy。",
    },
    {
        "history": ["HashMap 的链表什么时候转换成红黑树？"],
        "question": "那它扩容的时候容量和元素是怎么重新分配的？",
        "gold_docs": ["java/collections.md"],
        "reference": "元素个数超过阈值就扩容为两倍并重新分配；容量保持 2 的幂次，用 (n-1)&hash 计算槽位。",
    },
    {
        "history": ["JVM 里方法执行时保存局部变量和返回地址的那块区域叫什么，它属于线程私有吗？"],
        "question": "那它会在什么情况下抛出什么错误？",
        "gold_docs": ["java/jvm-memory.md"],
        "reference": "虚拟机栈是线程私有区域；栈深度超过限制会抛出 StackOverflowError。",
    },
    {
        "history": ["Vue 3 的响应式从 defineProperty 改成了什么，好处是什么？"],
        "question": "那它为什么能监听到数组下标和新增属性的变化？",
        "gold_docs": ["web/vue-fundamentals.md"],
        "reference": "Vue 3 用 Proxy 代理整个对象，能监听属性增删、数组变化和 Map/Set。",
    },
    {
        "history": ["Vue 项目首屏加载慢可以从哪些方面优化？"],
        "question": "那路由懒加载具体是怎么做到的？",
        "gold_docs": ["web/vue-communication.md"],
        "reference": "路由懒加载用 import 动态导入，把代码分割成独立文件。",
    },
    {
        "history": ["什么是闭包，它有什么优缺点？"],
        "question": "那它常被用来实现哪类变量，滥用会有什么问题？",
        "gold_docs": ["web/js-scope.md"],
        "reference": "闭包常用于实现私有变量、柯里化、函数工厂、防抖节流；滥用会造成内存泄漏。",
    },
    {
        "history": ["怎样让模型做数学题时先写出中间推理过程，而不是直接甩出一个答案？"],
        "question": "那 temperature 在抽取代码和创意写作里分别该取多少？",
        "gold_docs": ["ai/llm-prompt.md"],
        "reference": "temperature 越低越稳定，抽取和代码取 0 到 0.3，创意写作调高。",
    },
    {
        "history": ["大模型回答私有资料问题时容易胡编，怎么让它先查资料再回答并标出出处？"],
        "question": "那长对话里上下文窗口不够用的时候一般怎么处理？",
        "gold_docs": ["ai/llm-prompt.md"],
        "reference": "按轮数、时间或 token 数量做截断和摘要，只保留最近几轮和关键信息。",
    },
    {
        "history": ["KMP 的 next 数组是什么意思，为什么主串指针不用回退？"],
        "question": "那它的时间复杂度为什么是线性的？",
        "gold_docs": ["ds/hash-string.md"],
        "reference": "主串指针不回退、模式串按 next 回退，整体时间复杂度 O(n+m)。",
    },
    {
        "history": ["Dijkstra 为什么不能处理负权边？Prim 和 Kruskal 分别适合什么图？"],
        "question": "那如果图里有负权边，还有哪个算法能求任意两点最短路，复杂度多少？",
        "gold_docs": ["ds/graph.md"],
        "reference": "Floyd 算法可处理负权边求任意两点最短路，三重循环复杂度 O(n³)，有负环时会出错。",
    },
    {
        "history": ["Cache 的三种映射方式有什么区别？"],
        "question": "那它满了之后有哪些替换算法，写策略怎么选？",
        "gold_docs": ["co/cache.md"],
        "reference": "替换算法有随机、FIFO、LRU、LFU；写策略分写直达和写回，写回配合脏位减少写主存次数。",
    },
    {
        "history": ["CPU 流水线有哪几类冒险，分别怎么解决？"],
        "question": "那它在什么情况下会出现数据冒险，怎么用转发解决？",
        "gold_docs": ["co/cpu-instruction.md"],
        "reference": "后一条指令用到前一条还没写回的结果时产生数据冒险，可通过转发技术或插入气泡解决。",
    },
    {
        "history": ["原码、反码和补码有什么区别，为什么计算机用补码？"],
        "question": "那 8 位补码能表示的范围是多少，怎么判断加减法溢出？",
        "gold_docs": ["co/number-rep.md"],
        "reference": "8 位补码范围 -128 到 127；单符号位同号相加结果为异号则溢出，双符号位结果两位不同表示溢出。",
    },
    {
        "history": ["策略模式和工厂模式分别解决什么问题？"],
        "question": "那它和观察者模式通常用在什么场景？",
        "gold_docs": ["se/design-patterns.md"],
        "reference": "策略模式用接口加实现类消除大量 if-else；观察者模式定义一对多依赖，状态改变时通知依赖者，常用于事件系统。",
    },
]


def main() -> None:
    base = [json.loads(l) for l in BASE.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = list(base)
    next_id = max(r["id"] for r in rows) + 1
    for f in FOLLOWUPS:
        rows.append(
            {
                "id": next_id,
                "type": "followup",
                "history": f["history"],
                "question": f["question"],
                "gold_docs": f["gold_docs"],
                "reference": f["reference"],
            }
        )
        next_id += 1
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    from collections import Counter

    print("wrote", OUT, "total", len(rows), dict(Counter(r["type"] for r in rows)))


if __name__ == "__main__":
    main()