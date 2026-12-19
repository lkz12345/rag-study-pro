# CSS 盒模型与布局

## 盒模型与选择器

盒模型由内容 content、内边距 padding、边框 border、外边距 margin 组成。默认 content-box 下设置宽高只含内容，padding 和 border 会撑大盒子；box-sizing: border-box 把 padding 和 border 计入宽高，让布局计算更直观。选择器优先级：内联样式最高，其次是 id 选择器、类选择器、属性选择器、伪类和伪元素、标签选择器、通配符，同级按照后出现者胜出，!important 可以强制最高。块级元素独占一行可以设置宽高，行内元素由内容决定宽高，inline-block 兼具两者特点。

## BFC 与 Float

BFC 块级格式化上下文是页面上的独立渲染区域，内部元素不会影响外部。触发方式有 overflow 不为 visible、浮动元素、绝对定位、flex 容器、display: flow-root 等。BFC 可用于清除浮动（防止父元素高度塌陷）、阻止外边距叠加、防止元素被浮动元素覆盖。清除浮动的传统方法有额外标签加 clear: both、父元素 overflow: hidden 或用 ::after 伪元素。

## Flex 与 Grid

Flex 弹性布局沿主轴和交叉轴排布元素。容器属性有 flex-direction 设置主轴方向、justify-content 主轴对齐、align-items 交叉轴对齐、flex-wrap 换行。子项属性 flex 是 grow、shrink、basis 的缩写，flex: 1 表示等分剩余空间，flex: auto 根据内容伸缩，flex: none 不伸缩。Grid 二维网格布局通过 grid-template-columns 和 rows 定义轨道，repeat 和 fr 单位分配比例，grid-area 指定元素所在区域，适合整体页面框架和整行整列的复杂排列。定位 position 有 static、relative、absolute、fixed、sticky 五种。
