# WSE-lite 与 DeepInfer 950DT 的 B64 Decode 对比

两边均为 64 卡、每卡 64 请求，共 4,096 个并发请求。每请求上下文为 131,072 个位置，包含 126,976 个共享前缀位置和 4,096 个私有位置。每步最多预测 3 个草稿 token。两边均按 75% 的名义接受率折算，即每请求每步计 3.25 个输出 token。

| 指标 | WSE-lite | DeepInfer 950DT |
|---|---:|---:|
| 每步延迟 | 40.582 ms | 约 24.784 ms |
| 每用户吞吐 | 80.08 token/s | 约 131.13 token/s |
| 每卡吞吐 | 5,125.4 token/s | 约 8,373.8 token/s |

WSE-lite 每步多花 15.798 ms，时延是 950DT 的 1.64 倍。每卡吞吐低 38.8%。950DT 吞吐来自官方曲线读图，每步延迟由 3.25 除以图上的每用户吞吐反推。[DeepInfer 官方曲线](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/decode_pareto_ascend.png)

WSE-lite 只运行一次，无预热。950DT 曲线来自预热后的稳态测量。WSE-lite 这一步经过 3 层草稿、40 层主干、词表输出投影、采样及状态写回。事件模型使用确定性合成路由，部分向量服务时间参考 SuperScalarModel 校准。宿主运行 6848.1 秒。

以整步开始为零点，主干第 0 层最早在 7.720 ms 可开始，草稿端最晚完成于 8.318 ms，主干第 39 层最晚完成于 38.775 ms，最终于 40.582 ms 排空。各卡可以错峰，这些时刻用于定位工作区间。

本轮前五层从首卡可进入到末卡完成为 3.984 ms。[64 卡阶段泳道](../../../front5_timeline.html) · [Card 0 可展开硬件泳道](../../../resource_timeline.html)
