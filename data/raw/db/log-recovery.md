# 日志与崩溃恢复

## redo log 与 undo log

redo log 重做日志记录数据页做了什么物理修改，配合 WAL 先写日志再刷盘，提交时只需把 redo log 同步到磁盘就能保证持久性。undo log 回滚日志记录相反的操作，事务回滚时恢复旧值，同时为 MVCC 提供历史版本。redo log 是固定大小的文件循环写，undo log 是逻辑日志。

## binlog 与两阶段提交

binlog 是 MySQL Server 层的归档日志，记录逻辑操作，用于主从复制和数据恢复；redo log 是 InnoDB 层特有。更新时先写 redo log 处于 prepare 状态，再写 binlog，最后把 redo log 标记为 commit。这样崩溃恢复时如果 redo 是 prepare 状态，就看对应 binlog 是否完整，完整则提交，不完整则回滚，保证两份日志一致。

## 恢复流程

崩溃恢复分为前滚和回滚：重做阶段把 redo log 里已提交但尚未刷盘的数据页重放，恢复持久性；回滚阶段利用 undo log 撤销未提交事务的修改，保证原子性。刷脏页采用 checkpoint 机制，只有 checkpoint 之前的 redo 日志能被覆盖，因此崩溃后从 checkpoint 位置开始恢复。
