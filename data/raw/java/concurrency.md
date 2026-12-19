# Java 并发编程

## synchronized 与 volatile

synchronized 修饰代码块、方法或静态方法，保证原子性、可见性和有序性。底层实现是对象监视器 monitor，锁状态在对象头 Mark Word 中。锁升级路径是无锁、偏向锁（JDK 15 后废除）、轻量级锁（CAS 自旋）、重量级锁（内核互斥量）。volatile 保证可见性和阻止指令重排，但不保证原子性，实现方式是对变量写加内存屏障，常用于状态标志和双重检查单例。

## CAS 与 AQS

CAS 比较并交换是一种乐观锁原语，包含内存位置、预期值和新值三个参数，只有当前值等于预期值时才更新。CAS 存在 ABA 问题（用版本号解决）、自旋开销大和只能保证单个变量的原子性。JUC 中的 AtomicInteger 等类基于 CAS，LongAdder 用分段累加降低竞争。AQS 抽象队列同步器用一个 volatile int state 表示同步状态，用双向链表存等待线程，ReentrantLock、Semaphore、CountDownLatch 都基于 AQS 实现。

## 线程池

线程池核心参数：corePoolSize 核心线程数、maximumPoolSize 最大线程数、keepAliveTime 空闲存活时间、workQueue 阻塞队列、threadFactory 线程工厂、handler 拒绝策略。提交任务时先判断核心线程是否已满，未满就新建核心线程；已满就加入队列；队列满则扩容到最大线程数；仍满就执行拒绝策略。拒绝策略有直接抛异常 AbortPolicy、丢弃任务 DiscardPolicy、丢最旧任务 DiscardOldestPolicy、调用者自己执行 CallerRunsPolicy。用 Executors 创建固定线程池可能导致 OOM，应手动指定有界队列和命名线程工厂。
