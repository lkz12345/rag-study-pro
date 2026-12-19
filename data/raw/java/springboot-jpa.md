# Spring Boot 与 Spring Data JPA

## Spring Boot 自动配置

Spring Boot 的核心是约定优于配置。@SpringBootApplication 是三个注解的组合：@Configuration、@EnableAutoConfiguration、@ComponentScan。启动时 @EnableAutoConfiguration 通过上层的 @Import 导入 AutoConfigurationImportSelector，读取 classpath 下 META-INF/spring/org.springframework.boot.autoconfigure.AutoConfiguration.imports 中列出的自动配置类，配合 @ConditionalOnClass、@ConditionalOnMissingBean 等条件注解按需生效。starter 依赖把一组常用依赖捆绑起来，统一版本管理。配置文件 application.yml 中可以用 @ConfigurationProperties 把属性批量绑定到对象上。

## JPA 与实体映射

Spring Data JPA 是对 JPA 的封装，底层默认是 Hibernate。实体类用 @Entity 标注，@Id 指定主键，@GeneratedValue(strategy = GenerationType.IDENTITY) 自增。表名用 @Table 指定，字段映射用 @Column。关系映射有 @OneToMany、@ManyToOne、@ManyToMany 和 @JoinColumn。Repository 接口继承 JpaRepository 就拥有增删改查方法，还支持方法名派生查询和 @Query 自定义 JPQL。分页用 Pageable 配合 PageRequest 实现，返回 Page 对象包含总条数。

## 常见性能问题与解决

JPA 最常见的坑是 N+1 查询：查出一个列表后，遍历时每个实体的懒加载关联都要并发再发一条 SQL，变成 1+N 条。解决办法是 JPQL 中写 join fetch 预加载、或用 @EntityGraph 指定抓取的关联、或把多对一设为 EAGER 并用批量抓取 @BatchSize。另外要避免在循环中调用 save 逐条插入，应使用 saveAll 或批量批处理；分页查询注意关联排序导致内存分页；@Transactional 默认只对 RuntimeException 回滚，可以用 rollbackFor 指定。读写分离、缓存和合理的索引同样重要。
