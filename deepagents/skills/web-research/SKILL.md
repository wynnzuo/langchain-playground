---
name: web-research
description: "Use when the user asks for current information, news, web research, fact checking, or source-backed answers."
---

# Web Research

1. 将用户问题改写成一个清晰的搜索查询。
2. 调用 `bailian_web_search` 工具获取多个相关结果，优先选择近期、可信且直接相关的来源。
3. 对结果进行交叉比较，区分事实、推断和不确定信息。
4. 用中文输出简洁结论，附上最重要的来源标题和 URL。
5. 如果结果不足以支持结论，明确说明信息缺口，不要猜测。
