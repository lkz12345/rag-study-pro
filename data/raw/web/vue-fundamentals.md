# Vue 3 核心原理

## 响应式原理

Vue 2 使用 Object.defineProperty 劫持属性 getter/setter，只能监听已有属性，新增删除和数组下标修改监听不到。Vue 3 改用 Proxy 代理整个对象，能监听属性的增删、数组变化和 Map、Set，惰性递归代理并在 get 时收集依赖、set 时触发更新。响应式实现依赖三个函数：reactive、ref、effect。ref 可以包装基本类型，通过 .value 访问，模板中自动解包；reactive 用于对象；toRefs 可解构响应式对象且保持响应性。

## 组件化与生命周期

组件是可复用、可组合、单元独立的 UI 单元。模板语法包括插值、v-bind 属性绑定、v-on 事件、v-if 条件渲染、v-for 列表渲染（必须配合 key 提升 diff 效率）、v-model 双向绑定。生命周期钩子：setup 取代 beforeCreate 和 created，之后有 onBeforeMount、onMounted、onBeforeUpdate、onUpdated、onBeforeUnmount、onUnmounted，放在 setup 中通过组合式 API 调用。单文件组件由 template、script、style 三块构成，scoped 样式保证不污染其他组件。

## 虚拟 DOM 与组合式 API

虚拟 DOM 是用 JS 对象描述真实 DOM 树。当数据变化时重新生成虚拟树，与旧树进行 diff 比较，只把差异更新到真实 DOM，减少直接操作 DOM 的开销。Vue 的 diff 采用双端对比和 key 匹配，同层比较不做跨层移动，因此列表稳定渲染需要唯一 key。组合式 API 把组件逻辑按功能组织成可复用的函数，作为 Vue Use 的基础，比选项式 API 更适合大型项目复用状态逻辑。Vue Router 提供路由配置、动态路由、导航守卫和懒加载。
