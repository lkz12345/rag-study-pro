# Spring IoC 与 AOP

## IoC 与依赖注入

控制反转把对象的创建和依赖关系交给容器管理，而不是在代码里主动 new。Spring 容器通过反射实例化对象并注入依赖，注入方式有构造器注入（推荐，可保证依赖不为空）、setter 注入和字段注入。Spring 的 BeanFactory 和 ApplicationContext 是容器接口，ApplicationContext 额外支持国际化、事件发布等企业级功能。Bean 的作用域有 singleton（默认）、prototype、request、session。

## Bean 生命周期与循环依赖

Bean 的生命周期大致为：实例化、属性赋值（依赖注入）、初始化前后置处理（BeanPostProcessor）、自定义 init 方法、使用、销毁。循环依赖时 A 依赖 B、B 依赖 A，单例模式下可用三级缓存解决：先暴露提前实例化对象的引用，通过 ObjectFactory 生成早期引用。构造器注入的循环依赖无法解决，prototype 作用域的也无法解决。

## AOP 与代理

面向切面编程把日志、事务、权限、缓存等横切关注点从业务代码中抽离出来，关键概念有切面 Aspect、连接点 JoinPoint、切点 PointCut、通知 Advice（前置、后置、环绕、异常）。Spring AOP 用动态代理实现：目标类有接口时用 JDK 动态代理，通过 Proxy 和 InvocationHandler 生成代理类；没有接口时用 CGLIB 生成子类覆盖方法。代理基于反射调用，所以事务、缓存等注解加在同一个类内部方法之间直接调用不生效。
