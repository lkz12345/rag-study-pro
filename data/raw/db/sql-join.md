# SQL 连接、聚合与窗口函数

## 多表连接

INNER JOIN 只返回两边都能匹配的行；LEFT JOIN 保留左表全部行，右表没有匹配时补 NULL；RIGHT JOIN 反之；FULL JOIN 保留两边所有行。ON 条件在连接阶段过滤，WHERE 在连接结果上过滤，因此左连接时把右表的过滤条件下写到 WHERE 会把 NULL 行过滤掉，效果和 INNER JOIN 一样，应该写在 ON 里。CROSS JOIN 产生笛卡尔积。

## 聚合与分组

聚合函数包括 COUNT、SUM、AVG、MAX、MIN，GROUP BY 把行按列分组后计算聚合。WHERE 在分组前过滤原始行，HAVING 在分组后过滤分组。SELECT 列表中非聚合列必须出现在 GROUP BY 中。COUNT(*) 统计所有行，COUNT(列) 忽略 NULL 值。

## 子查询与窗口函数

标量子查询返回单个值，IN 和 EXISTS 用于半连接判断，EXISTS 通常比 IN 在子表大时效率更高。窗口函数 OVER(PARTITION BY ... ORDER BY ...) 在不合并行的前提下做排名和累计，ROW_NUMBER、RANK、DENSE_RANK 的区别在于并列名次是否连续。相关子查询对外层每一行执行一次，性能较差时可用 JOIN 改写。
