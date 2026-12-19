# JavaScript 作用域与原型

## 作用域与闭包

JavaScript 的作用域有全局作用域、函数作用域和块级作用域（let 和 const 有块级作用域，var 会变量提升到函数作用域顶部）。作用域链是由内向外查找变量的路径。闭包是函数和其词法环境的组合，内部函数引用外部函数的变量，即使外部函数已经返回这些变量仍然留在内存中。闭包常用于实现私有变量、柯里化、函数工厂、防抖节流，但滥用会造成内存泄漏。this 的指向由调用方式决定：普通函数调用指向全局对象或 undefined（严格模式），对象方法调用指向调用对象，new 调用指向实例，箭头函数没有自己的 this 取外层作用域。

## 原型与继承

每个函数都有 prototype 属性就是原型对象，对象的 __proto__ 指向其构造函数的原型，原型上的 constructor 又指回构造函数。当访问对象属性时先查自身，找不到沿原型链逐级向上查找直到 null。instanceof 就是沿原型链判断，Object.prototype.toString.call 可精确判断类型。ES6 class 的 extends 本质仍是原型继承加语法糖，super 调用父类构造函数，子类构造函数中必须先用 super。寄生组合式继承是最理想的 ES5 继承方式：用 Object.create 继承父类原型，再借用构造函数初始化父类属性。

## ES6+ 常用特性

let 和 const 解决了变量提升和重复声明问题；解构赋值和展开运算符简化数据操作；模板字符串支持换行与插值；箭头函数让回调代码更简洁；class 提供更清晰的继承语法。Promise 把回调地狱改写成链式调用，有三种状态 pending、fulfilled、rejected，状态不可逆，then 返回新 Promise 支持链式，catch 捕获错误。async 和 await 是 Promise 的语法糖，使异步代码像同步一样书写，try/catch 捕获异常：用 await 等待一个 Promise，被 reject 时会抛出异常。
