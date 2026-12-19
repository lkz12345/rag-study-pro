# Vue 组件通信与性能优化

## 组件通信方式

父传子用 props，子传父用 emit 事件，父组件用 v-on 监听。v-model 是 props 和 emit 的语法糖，组件上可以自定义 modelValue 和 update:modelValue。跨层级通信用 provide 和 inject 注入，祖先提供响应式数据，后代注入后可以直接使用。全局状态管理用 Pinia，它不依赖 Vue 实例，API 简洁、对 TypeScript 友好，state 定义数据、getter 类似计算属性、action 处理异步逻辑。全局共享也可以用 provide 配合 inject 或 event bus，但 Pinia 更易调试。访问 DOM 用 ref 模板引用。

## 路由与权限控制

Vue Router 用 history 或 hash 模式，通过 createRouter 创建路由实例，routes 数组配置 path 和 component。导航守卫有全局前置 beforeEach、后置 afterEach 和组件内守卫，前置守卫里可根据登录状态跳转或取消导航，实现登录鉴权。路由懒加载用 import 动态导入，代码分割成独立文件。路由参数有 params 和 query，动态路由匹配用 :id。

## 性能优化手段

常见的性能优化：路由和组件按需懒加载、图片懒加载和压缩成 webp、大列表使用虚拟滚动、v-if 和 v-show 按切换频率选择（频繁切换用 v-show 避免频繁创建销毁）、v-for 绑定稳定唯一的 key、计算属性缓存避免重复计算、用 shallowRef 和 effectScope 减少不必要的深度响应、长列表或高频事件用防抖节流。打包阶段用 Vite 的代码分割、分析 bundle 体积、按需引入 UI 库、开启 gzip 或 brotli 压缩。可以借助 Lighthouse 和 Chrome Performance 面板量化首屏时间、LCP 等指标。
