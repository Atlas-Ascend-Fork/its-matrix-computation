# CANN 9.3 Profiling 采集与结果核验

本文整理 Ascend 950PR 上使用 CANN 9.3.0-beta.2 采集矩阵乘性能数据的实践，供真实设备测试及后续仿真结果对照使用。

SimNPU 仿真本身不依赖 CANN 或实际 NPU。本文中的设备采集是独立验证流程，不改变仓库的默认仿真配置，也不将默认 910B1 配置视为 950PR 配置。

## 1. 适用环境与前提

本次验证使用：

- CANN Toolkit：9.3.0-beta.2。
- 算子包：与 Toolkit 配套的 950 算子包。
- 实际设备：Ascend 950PR。
- 数据类型：FP16。

运行前应先加载对应环境，并确认工具路径和设备健康状态：

```bash
echo "$ASCEND_HOME_PATH"
command -v msprof
command -v bisheng
npu-smi info
npu-smi info -t health -i 0

msprof op --help > msprof_op_help.txt 2>&1
```

不要混用旧版 CANN 的库路径、自定义算子包或诊断构建。

以下示例需要一个外部设备测试程序。它不由本仓库提供，其参数约定为：

```text
opapi_test M K N dtype warmup rounds seed transpose
```

注意程序参数顺序是 `M K N`，不是 `M N K`。

先按实际位置设置：

```bash
export BIN=/absolute/path/to/opapi_test
test -x "$BIN"
```

## 2. 先验证计算正确性

示例矩阵为 `[128,64] × [64,383]`，使用 FP16、NN 转置组合：

```bash
set -o pipefail

"$BIN" 128 64 383 fp16 3 4 42 nn \
  2>&1 | tee correctness.log

rc=${PIPESTATUS[0]}
echo "程序退出码：$rc"
```

同时检查程序退出码和正确性日志。示例程序中的 `SAMPLE_CHECK=PASS` 表示抽样检查通过，不等同于全矩阵逐元素检查。

## 3. 常规四轮性能采集

在本次验证环境中，使用 `Default` 指标组采集常规计数：

```bash
set -o pipefail

msprof op \
  --output=./profiling_regular \
  --aic-metrics=Default \
  --warm-up=3 \
  --launch-count=4 \
  --replay-mode=kernel \
  "$BIN" 128 64 383 fp16 0 4 42 nn \
  2>&1 | tee profiling_regular.log

rc=${PIPESTATUS[0]}
echo "采集退出码：$rc"
```

核验内容包括：

- 输入参数及正确性结果。
- 四轮设备任务记录。
- OpBasicInfo、PipeUtilization、ArithmeticUtilization、Memory、MemoryL0、MemoryUB、L2Cache、ResourceConflictRatio 等产物。
- 原始设备数据、采集命令及工具日志。

如果实验约定以第4轮为正式结果，应读取该轮 OpBasicInfo 的设备 Task Duration，不用四轮均值或主机程序计时代替。

文件名可能带后缀。查找 Memory 表时应区分 `Memory*.csv` 与 `MemoryL0*.csv`、`MemoryUB*.csv`，避免混算。

## 4. 指令级采集

先通过当前工具帮助确认 `InstrTimeline` 和 `--instr-timeline-pipe` 可用。

为了分别验证搬运、计算和写出，可逐个流水采集：

```bash
for pipe in mte2 cube fixp; do
  msprof op \
    --output="./profiling_instr_${pipe}" \
    --aic-metrics=InstrTimeline \
    --instr-timeline-pipe="$pipe" \
    --warm-up=3 \
    --launch-count=1 \
    --replay-mode=kernel \
    "$BIN" 128 64 383 fp16 0 1 42 nn \
    > "profiling_instr_${pipe}.log" 2>&1

  rc=$?
  echo "$pipe 采集退出码：$rc"
  if [ "$rc" -ne 0 ]; then
    break
  fi
done
```

本次代表样例分别采到了：

| 流水 | 指令事件 |
| --- | --- |
| MTE2 | MOV_OUT_TO_L1_MULTI_ND2NZ |
| CUBE | MMAD |
| FIXP | FIX_L0C_TO_OUT |

这些事件用于验证对应指令是否可观察。不同矩阵、转置或执行路径可能产生不同事件。

上述三个结果来自独立采集，不能直接拼接时间戳计算跨流水重叠或等待。其他流水是否需要采集，应由实际路径及测试目标决定。

## 5. 访存统计采集

```bash
msprof op \
  --output=./profiling_memory \
  --aic-metrics=MemoryDetail \
  --warm-up=3 \
  --launch-count=1 \
  --replay-mode=kernel \
  "$BIN" 128 64 383 fp16 0 1 42 nn \
  > profiling_memory.log 2>&1

rc=$?
echo "访存采集退出码：$rc"
```

不能仅凭是否存在名为 `MemoryDetail.csv` 的文件判断成功。应结合日志、实际输出表、字段和有效数值进行检查。

本次环境中，相关数据输出在 Memory、L2Cache、MemoryUB 等表中。使用时注意：

- 区分真实零值、不适用字段和缺失数据。
- 表内多行可能对应不同核或核类型，不代表多个算例。
- 不直接把各行最大值当作整个算子的总流量。
- 带宽统计不等同于逐笔请求完成事件。
- 比较工作集大小时，应同时记录矩阵形状、转置和执行路径等差异。

## 6. Tiling 与源码定位

保存设备实际选择的 tilingKey 和原始 tiling 数据，不仅记录预设路径。

本次验证中，同一输入在新版本下使用了不同于旧探针预期的 key。处理方法是核对当前安装包的模板参数编码与结构定义，而不是直接修改预期值使检查通过。

解析时应注意：

- 不跨版本硬套字段顺序。
- 正确处理结构内的 uint8 打包字段及对齐。
- 保留原始 dump，便于重新解析。
- 日志文件名不能单独证明最终执行路径。

InstrTimeline 中存在指令 PC，不代表已经完成源码行定位。如果工具提示缺少 `debug_line`，需要使用匹配版本、带调试信息的内核继续验证。仅给主机测试程序添加 `-g` 不能保证设备内核具备源码映射。

## 7. 分层记录验证结果

建议分别报告：

1. 基础运行：输入、正确性、环境和设备任务记录。
2. 采集能力：指标及目标指令事件是否实际产出。
3. 路径确认：实际 tiling 是否符合样例承担的测试目标。
4. 业务时序：通知、等待、归还、重填等事件是否在同一轮内正确关联。

采到 MMAD 或 FIX 指令，不等于已经识别最后一个 K 段、指定输出块或结果槽归还。

原始时间单位、物理核与逻辑块映射未经核验时，应保留原值并注明待确认。FIX 写出事件也不能直接当作 HBM 实际写完的设备事件。

## 8. 结果留存

每个样例建议保留：

- case ID、M、N、K、数据类型、转置和 batch。
- 工具路径、环境版本及设备健康记录。
- 完整命令、退出码和正确性日志。
- 原始 tiling 数据及解析依据。
- 各轮 CSV、trace.json、visualize_data.bin 和相关 dump。
- 已通过事项、缺失字段和失败原因。
- 压缩包及 SHA256 校验值。

本次实践验证了代表样例的常规四轮采集，以及搬运、计算、写出三类指令的可观察性。完整业务时序和其他路径仍需逐项验证。