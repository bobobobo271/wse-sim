# 跨卡网关的信用与授予顺序

第 0 层八请求同时派发时，源端队列已进入生产模型，误差主要留在共享跨卡链路。此次从原生 WSE 提取跨卡网关的实际发送授予，逐笔核对信用持有和归还，再用九组独立流量检查批量模型。生产时序仍采用上一轮的源端队列。

## 原生信用账本

测试使用八卡线形 Scale-Up（SU）链路，单向传播 200 个网络周期。每条有向链路有 16 个接收信用，每周期最多发送 7 个 flit（链路传输单元）。Calendar 每 16 周期开放 4 个分区全局地址空间（PGAS）时隙。每笔是单播，端点位于核路由器。网关观察选取两条可能的本地入口以及跨卡端口。

每个 flit 在离开发送端时占一个信用。在下一网关转发到下一条跨卡链路，或送入目标卡的片上网络时归还该信用。审计以同一 flit 的两次原生授予为边界，检查传播时间、Calendar、同时发送数、逐链路信用上限、排空和字节。第 0 层单独跑 48 笔派发，全部到达和源退休时刻与上轮 384 笔归档的对应记录一致。

| 流量 | 有向 SU 链路 | SU flit 授予数 | 另一类输入已等待时，选上游转发 | 另一类输入已等待时，选本地注入 |
| --- | ---: | ---: | ---: | ---: |
| 三源同时送往一卡，每源 96 flit | 3 | 576 | 288 | 45 |
| 同路由和载荷，释放周期改为 12、46、138 | 3 | 576 | 288 | 119 |
| 八条交错流，载荷 16–72 flit | 9 | 984 | 269 | 96 |
| B8 第 0 层，共 48 笔派发 | 14 | 25,019 | 8,341 | 1,139 |

“已等待”只计另一类输入在授予周期开头前已到达网关且尚未转发的 flit，排除了同周期到达。三源错开发送后，路径和载荷相同，本地注入在有上游数据等待时的授予数从 45 增至 119。硬编码上游绝对优先会遗漏这类时序变化。网关必须保留有限入口缓存、到达相位，以及实际何时腾出前一跳的信用。

## 批量模型对照

候选只读取端点、字节和释放时刻。参考到达时间只用于评分。按最多四个 flit 为一组推进，在批次到达、发送和信用归还时更新。有限入口候选还为卡内注入端设置 16 个 flit 的缓冲，优先转发上游信用紧张的批次。弹性候选允许使用同一个 SU 时隙剩余的信用和线速服务一部分批次。独立用例覆盖同时和错峰汇聚、反向路由、不同长度、中途落地和双向混合。

| 模型 | 第 0 层跨卡派发低于 10% | 第 0 层六路到齐低于 10% | 第 0 层六路到齐最大绝对误差 | 独立跨卡流低于 10% | 独立流最大绝对误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 当前生产 | 16 / 42 | 3 / 8 | 67.75% | 16 / 37 | 104.85% |
| 批量，上游绝对优先 | 21 / 42 | 3 / 8 | 38.87% | 14 / 37 | 167.39% |
| 批量，有限入口与按信用仲裁 | 27 / 42 | 6 / 8 | 16.10% | 23 / 37 | 146.21% |
| 批量，同一时隙可服务部分批次 | 32 / 42 | 6 / 8 | 44.19% | 24 / 37 | 146.21% |

有限入口候选减少了第 0 层跨卡流完成反序，从 162 对降至 40 对。独立用例的最大误差同时变大，尤其是多个输入分支在不同网关汇聚的情况。这批证据支持继续修正转发队列和信用的时序粒度，尚不足以替换生产链路成本。没有为达到阈值改变参考释放、路由或容量，也没有把原生逐 flit 的观察模式接进快速仿真。

## 复现

在工作树根目录，用固定 GFSIM 版本的 `build-wse8` 静态库重新构建原生观察器。输入、原生引用、脚本、候选结果和哈希均在 `docs/gates/logs/wse8-directed-credit/`。

```bash
T=../.wse-toolchains
W=designs/wse_parallel
L=docs/gates/logs
O="$L/wse8-directed-credit"
PY="$T/wse8-decode/venv/bin/python"
SDK="$T/apple-sdk/Payload/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk"

"$T/LLVM-22.1.8-macOS-ARM64/bin/clang++" -std=c++11 -O3 -isysroot "$SDK" \
  -I "$W/include" "$W/tests/fast_accuracy_native.cpp" \
  build-wse8/libwse_parallel.a build-wse8/gfsim/libgfsim.a -o "$O/wse-grant-observer"
cp "$O/wse-grant-observer" "$O/wse-grant-observer-fresh"

"$O/wse-grant-observer-fresh" --su-grants < "$O/grants/layer0.stdin" \
  > "$O/grants/layer0.stdout"
"$PY" "$W/tests/su_grant_accuracy.py" --input "$O/grants/layer0.stdin" \
  --native-output "$O/grants/layer0.stdout" --output "$O/grants/layer0.json"

PYTHONPATH="$W" "$PY" "$O/compare-selected.py" "$O" "$L/wse8-ep-source-fifo"
```
