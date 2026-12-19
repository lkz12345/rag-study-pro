# 集合框架与 HashMap 原理

## List、Set、Map 概览

Java 集合分 Collection 和 Map 两大体系。List 有序可重复，ArrayList 底层是动态数组，查询快、中间插入慢，扩容为原来的 1.5 倍；LinkedList 是双向链表，头尾增删快。Set 不可重复，HashSet 基于 HashMap，TreeSet 基于 TreeMap 能排序，LinkedHashSet 保持插入顺序。Map 有 HashMap、TreeMap、LinkedHashMap、ConcurrentHashMap。Vector 和 Hashtable 是老的线程安全类，性能差，已不推荐使用。

## HashMap 底层结构

JDK 8 的 HashMap 底层是数组加链表加红黑树。数组长度是 2 的幂次，计算槽位用 (n-1)&hash 代替取模提高效率。通过 key 的 hashCode 再异或右移 16 位做扰动，让高位也参与运算降低冲突。冲突时采用尾插法挂到链表后面，当链表长度大于等于 8 且数组长度大于等于 64 时转换为红黑树，退化为链表阈值是 6。默认容量 16，装填因子 0.75，元素个数超过阈值就扩容为两倍并重新分配。

## HashMap 并发问题与 ConcurrentHashMap

HashMap 不是线程安全的：多线程扩容时可能形成环形链表导致死循环（JDK 8 改为尾插解决了成环但仍有数据覆盖问题）。多线程场景用 ConcurrentHashMap，JDK 8 用 CAS 加 synchronized 锁住链表头节点，锁粒度更细；size 用 LongAdder 分段统计。JDK 7 用分段锁 Segment。取模时用 (n-1)&hash 要求容量必须是 2 的幂，所以扩容时每次都是翻倍。
