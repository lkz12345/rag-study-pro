"""把核心 98 条评测集扩展为 300+ 条：自动生成小节题/文档综述题 + 手工无答案题 + 跨文档题。

用法：python scripts/expand_qa.py
输入：data/eval/qa_core.jsonl（原有 98 条：53 标准 + 21 口语化 + 24 多轮追问）
输出：data/eval/qa.jsonl（共 342 条）
"""
import json
from pathlib import Path

from ragpro.loader import load_documents
from ragpro.textutil import split_sentences

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "data/eval/qa_core.jsonl"
OUT = ROOT / "data/eval/qa.jsonl"

UNANSWERABLE = [
    "Kubernetes 的 Pod 调度流程包含哪些阶段？",
    "React Hooks 的 useEffect 依赖数组如何决定重新执行？",
    "Redis 的 RDB 和 AOF 持久化有什么区别？",
    "Kafka 如何保证同一分区内消息有序？",
    "Docker 镜像分层和联合文件系统的工作原理是什么？",
    "MySQL 分库分表后如何做跨分片分页查询？",
    "Prometheus 的四种指标类型分别是什么？",
    "OAuth 2.0 授权码模式的完整流程是什么？",
    "JWT 的 HS256 和 RS256 签名算法有什么区别？",
    "Python 的 GIL 是什么，为什么会影响多线程 CPU 密集型任务？",
    "Go 的 GMP 调度模型是如何工作的？",
    "Java ClassLoader 的双亲委派机制是什么？",
    "Istio 服务网格的 Sidecar 注入原理是什么？",
    "MyBatis 的一级缓存和二级缓存有什么区别？",
    "Maven 如何解决依赖冲突？",
    "Terraform 的 state 文件如何管理基础设施变更？",
    "Raft 共识算法的选主流程是什么？",
    "Paxos 算法是如何达成共识的？",
    "RPC 框架如何实现服务注册与发现？",
    "消息队列如何保证消息不丢失？",
    "分布式事务 TCC 的三个阶段分别做什么？",
    "微服务中的熔断、降级和限流有什么区别？",
    "Elasticsearch 倒排索引的底层结构是什么？",
    "ClickHouse 的 MergeTree 存储引擎原理是什么？",
    "HBase 的 RowKey 设计如何避免热点问题？",
    "Flink 的 Checkpoint 和 Savepoint 机制有什么区别？",
    "Spark 的 RDD 宽依赖和窄依赖有什么区别？",
    "Hadoop MapReduce 的 Shuffle 过程包含哪些步骤？",
    "Hive 的内部表和外部表有什么区别？",
    "微信小程序的页面生命周期有哪些函数？",
    "Flutter 的 Widget、Element 和 RenderObject 是什么关系？",
    "Android 的 Handler 消息机制是如何工作的？",
    "Swift 的 ARC 如何解决循环引用？",
    "C++ 的虚函数表内存布局是怎样的？",
    "C++ 智能指针 shared_ptr 的循环引用怎么解决？",
    "编译原理中 LL(1) 分析表的构造步骤是什么？",
    "LVS 的 NAT、DR 和 TUN 三种模式有什么区别？",
    "ZooKeeper 的 ZAB 协议如何选举 Leader？",
    "gRPC 的四种服务调用方式分别是什么？",
    "TLS 1.3 的 0-RTT 会话恢复有什么安全风险？",
]

MULTIHOP = [
    ("TCP 三次握手为什么不是两次？如果握手完成后发生超时重传，拥塞窗口和慢开始阈值会怎么变化？",
     ["net/tcp-handshake.md", "net/tcp-reliability.md"],
     "三次握手防止失效的连接请求突然到达；超时重传时慢开始阈值减半，拥塞窗口重置为 1 并重新慢开始。"),
    ("ACID 中的隔离性靠什么实现？MVCC 的 ReadView 在读已提交和可重复读下分别什么时候生成？",
     ["db/transaction-acid.md", "db/mvcc-lock.md"],
     "隔离性靠锁和 MVCC 实现；读已提交每条语句生成新 ReadView，可重复读只在事务第一次快照读时生成一次。"),
    ("数据库三范式消除冗余后，为什么查询还要用 JOIN？INNER JOIN 和 LEFT JOIN 返回结果有什么区别？",
     ["db/normalization.md", "db/sql-join.md"],
     "规范化会拆分表，查询时用 JOIN 还原；INNER JOIN 只返回匹配行，LEFT JOIN 保留左表全部行、右表无匹配补 NULL。"),
    ("进程和线程分别是什么样的分配和调度单位？时间片用完时调度器如何触发进程切换？",
     ["os/process-thread.md", "os/schedule.md"],
     "进程是资源分配基本单位，线程是 CPU 调度基本单位；时间片用完当前进程让出 CPU，调度程序从就绪队列选择下一个进程。"),
    ("虚拟内存按页映射，文件系统按索引块分配空间；缺页中断和索引分配各自如何支持随机访问？",
     ["os/memory.md", "os/io-fs.md"],
     "虚拟内存通过页表把页号映射到页框，缺页时从外存调入；索引分配用索引块存放块指针，支持随机访问。"),
    ("浏览器跨域请求时 CORS 怎么解决？HTTPS 的 TLS 握手又解决了哪些安全问题？",
     ["web/event-loop.md", "net/http-https.md"],
     "CORS 由服务端返回允许跨域的响应头；HTTPS 在 HTTP 和 TCP 之间加 TLS，通过证书校验和加密防止窃听与篡改。"),
    ("Vue3 的响应式原理是什么？父子组件间 v-model 又是如何用 props 和 emit 实现的？",
     ["web/vue-fundamentals.md", "web/vue-communication.md"],
     "Vue3 用 Proxy 拦截对象属性读写并收集依赖；v-model 是 props 与 emit 的语法糖，通过 modelValue 和 update 事件同步。"),
    ("JavaScript 闭包为什么会保存外层变量？setTimeout 回调在事件循环的宏任务中执行时如何访问到这些变量？",
     ["web/js-scope.md", "web/event-loop.md"],
     "闭包让函数持有外层作用域引用；setTimeout 属于宏任务，回调执行时仍保留定义时的作用域链，因此能访问外层变量。"),
    ("synchronized 的锁状态记录在对象头的哪个部分？JVM 堆的新生代和老年代又是怎么划分的？",
     ["java/concurrency.md", "java/jvm-memory.md"],
     "synchronized 的锁信息记录在对象头 Mark Word 中；堆分新生代和老年代，新生代又分 Eden 与两个 Survivor，默认比例 8:1:1。"),
    ("JVM 哪些内存区域是线程私有的？GC 的可达性分析中 GC Roots 包括哪些对象？",
     ["java/jvm-memory.md", "java/gc.md"],
     "线程私有区域有程序计数器、虚拟机栈和本地方法栈；GC Roots 包括虚拟机栈局部变量、方法区静态变量、常量、本地方法栈和同步锁等引用的对象。"),
    ("CPU Cache 利用了哪些局部性原理？指令流水线中的结构冒险和 Cache 分离又有什么关系？",
     ["co/cache.md", "co/cpu-instruction.md"],
     "利用时间局部性和空间局部性；流水线结构冒险是多条指令争用同一硬件资源，可通过分离指令 Cache 和数据 Cache 缓解。"),
    ("Transformer 的自注意力相比普通神经网络的全连接层有什么不同？神经网络训练时反向传播又如何更新权重？",
     ["ai/transformer.md", "ai/neural-nn.md"],
     "自注意力用 Q、K、V 计算注意力权重并加权求和，能建模词间依赖；反向传播用链式法则逐层求梯度，再按 w = w - 学习率 × 梯度更新参数。"),
]


def main() -> None:
    core = [json.loads(l) for l in CORE.read_text(encoding="utf-8").splitlines() if l.strip()]
    parents, _ = load_documents()
    out = list(core)
    nid = max(r["id"] for r in core) + 1

    # 1) 每个 `##` 小节一题：题干包含小节标题，gold 为该文档
    for p in parents:
        sents = split_sentences(p.text)
        ref = "".join(sents[:2])[:260]
        out.append({
            "id": nid, "type": "section", "question": f"请概括「{p.section}」这一节的核心要点。",
            "gold_docs": [p.doc_id], "gold_sections": [p.section], "reference": ref,
            "source": "auto_section", "review_status": "auto_generated_unreviewed",
        })
        nid += 1

    # 2) 每篇文档一题：文档综述
    by_doc: dict[str, list] = {}
    for p in parents:
        by_doc.setdefault(p.doc_id, []).append(p)
    for doc_id, ps in sorted(by_doc.items()):
        title = ps[0].title
        secs = "、".join(p.section for p in ps)
        out.append({
            "id": nid, "type": "docsum", "question": f"《{title}》这篇笔记主要讲了哪些内容？",
            "gold_docs": [doc_id], "reference": f"主要包括：{secs}。",
            "source": "auto_doc", "review_status": "auto_generated_unreviewed",
        })
        nid += 1

    # 3) 手工跨文档题（需要两份资料）
    for q, gold, ref in MULTIHOP:
        out.append({
            "id": nid, "type": "multihop", "question": q, "gold_docs": gold,
            "reference": ref, "source": "manual_multihop", "review_status": "manual_curated",
        })
        nid += 1

    # 4) 手工无答案题（资料库未覆盖，应拒答）
    for q in UNANSWERABLE:
        out.append({
            "id": nid, "type": "unanswerable", "question": q, "gold_docs": [],
            "reference": "根据现有资料无法回答。", "should_refuse": True,
            "source": "manual_unanswerable", "review_status": "manual_curated",
        })
        nid += 1

    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")
    from collections import Counter
    print(f"wrote {OUT} total={len(out)}")
    print(dict(Counter(r["type"] for r in out)))


if __name__ == "__main__":
    main()
