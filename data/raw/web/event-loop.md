# 事件循环与异步、工程化

## 事件循环

浏览器的事件循环中，同步代码在调用栈执行，异步回调放入任务队列。任务分宏任务和微任务：宏任务包括 script 整体代码、setTimeout、setInterval、DOM 事件回调、I/O 操作；微任务包括 Promise 的 then、queueMicrotask、MutationObserver。每执行完一个宏任务，就会清空当前所有微任务，然后进行页面渲染，再取下一个宏任务。因此 setTimeout 的最小延迟并不精确，时间片过长会导致卡顿。理解宏任务微任务可以帮助判断代码输出顺序。

## DOM 与事件

DOM 是文档的对象树模型，document 是入口。节点获取有 getElementById、querySelector、querySelectorAll，修改内容用 textContent 或 innerHTML。事件流分捕获、目标、冒泡三个阶段，addEventListener 第三个参数为 true 时在捕获阶段触发。事件委托把监听器绑在父元素上，利用冒泡处理子元素事件，减少监听器数量。常用事件如 click、input、change、submit。操作频繁时用防抖（等待一定时间才执行）和节流（固定时间内只执行一次）优化事件处理。

## 跨域与前端工程化

浏览器的同源策略要求协议、域名、端口都相同才能读取对方资源。解决跨域的方式有服务端设置 CORS 响应头、JSONP（只支持 GET）、同源代理服务器（开发时 Vite 的 proxy 配置）、以及 Nginx 反向代理。Cookie 的 SameSite 属性可以防止 CSRF。存储方式有 cookie（每次请求自动携带，容量小）、localStorage（持久存储，约 5MB）、sessionStorage（会话级）。前端工程化工具链包括包管理器 npm、构建工具 Vite 和 webpack、代码检查 ESLint、TypeScript 类型检查。
