<!--
Copyright (c) 2026 Southeast University.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# 算子开发与测试指南

用 [Add](../src/add.py) 了解形状推导、成本统计和 CPU 数值检查。开发另一个同形状二元逐元素算子时，可直接复制下方两个模板。只需安装仓库已有的 Python 依赖。

## 运行 Add

在 `src` 目录下执行以下 Python 代码。

```python
import numpy as np

from add import Add
from utils import Tensor, data_type_dict

fp16 = data_type_dict["fp16"]
op = Add(fp16)
out = op(Tensor([2, 3], fp16), Tensor([2, 3], fp16))
print(out.shape, op.flop_count, op.logical_read_bytes, op.logical_write_bytes)
# [2, 3] 6 24 12

left = np.array([1.5, -3, 0], dtype=np.float16)
right = np.array([0.5, 2, -1], dtype=np.float16)
np.testing.assert_array_equal(op.reference(left, right), [2, -1, -1])
```

- `op(left, right)` 接收两个 `Tensor`，返回独立的形状描述。按连续稠密布局建模，不分配数值数组。只有调用成功才更新本次统计。
- `op.reference(left, right)` 在 CPU 上计算并返回独立的 NumPy 数组，不改变仿真统计。输入应为 C 连续、无掩码的数组。
- 两个输入的形状必须逐轴相同，类型必须与算子一致。使用 `data_type_dict` 中的 `fp16` 或 `fp32`。不做广播、类型提升或原地写入。类型错误抛出 `TypeError`，负维度、形状不匹配和不支持的布局抛出 `ValueError`。
- 形状使用列表或元组，轴长为非负整数，不能使用布尔值或浮点数。空形状表示一个标量，任何轴长为零时元素数为零。计算成本前将轴长转为 Python 整数。

## 核对成本

设 `E` 为所有轴长的乘积，`w` 为每元素字节数。FP16 的 `w = 2`，FP32 的 `w = 4`。假定两个独立输入各读一次，另写一份完整输出。

| 字段 | Add 公式 | 含义 |
|---|---:|---|
| `output_elements` | E | 输出元素数 |
| `flop_count` | E | 浮点加法次数 |
| `logical_read_bytes`、`load_count` | 2Ew | 读取两个输入的字节数 |
| `logical_write_bytes`、`store_count` | Ew | 写入输出的字节数 |
| `io_count` | 3Ew | 逻辑读写总字节数 |
| `workspace_bytes` | 0 | 额外临时空间字节数 |
| `peak_memory_usage` | 3Ew | 两个输入和输出同时驻留时的字节数 |

这些单位适用于 [BinaryElementwise](../src/elementwise.py) 的子类。实际设备访存还会受到缓存、对齐及分块的影响。当前未估计传输量、周期和设备时延，`latency` 与 `latency_on_gpu` 为 `None`。

| 两侧输入形状 | 类型 | 加法次数 | 读取 | 写入 | 总计 |
|---|---|---:|---:|---:|---:|
| `[2, 3]` | FP16 | 6 | 24 B | 12 B | 36 B |
| `[2, 3]` | FP32 | 6 | 48 B | 24 B | 72 B |
| `[]` | FP16 | 1 | 4 B | 2 B | 6 B |
| `[4, 0, 8]` | FP16 | 0 | 0 B | 0 B | 0 B |
| `[256, 256]`，维度由 int16 表示 | FP16 | 65,536 | 262,144 B | 131,072 B | 393,216 B |

## 复制开发模板和测试模板

[开发模板](../templates/operator_template.py)以乘法 `ExampleMul` 演示如何填写公式和每元素浮点运算次数。[测试模板](../templates/test_operator_template.py)包含成本、手算数值、空轴和非法输入四项检查。这个乘法示例仅放在模板目录中。

在仓库根目录先运行模板自测。

```bash
python -m unittest discover -s templates -v
```

下面的 Python 示例可在仓库根目录创建 `Mul` 和对应测试。目标文件已存在时会停止，避免覆盖本地工作。

```python
from pathlib import Path

for source, target in (
    ("operator_template.py", "src/multiply.py"),
    ("test_operator_template.py", "tests/test_multiply.py"),
):
    code = (Path("templates") / source).read_text(encoding="utf-8")
    code = code.replace("operator_template", "multiply").replace("ExampleMul", "Mul")
    with open(target, "x", encoding="utf-8") as file:
        file.write(code)
```

1. 将示例中的模块名、算子类名、用途说明改为目标算子的内容。在 `_compute` 中把结果写入 `output`，保持两侧输入不变。
2. 按数学公式填写 `flops_per_element`，同步修改测试中的预期次数与手算结果。选择能区分新旧公式的输入。涉及舍入时说明误差容限及依据。
3. 参考 [Add 测试](../tests/test_add.py)补充标量、非对齐长度、零长度、定宽维度、类型不匹配、广播及重复调用。验证输出和输入不共享存储。
4. 记录所用布局、类型、输入约束、读写次数、临时空间和未建模项。对于广播、归约、原地运算或多阶段搬运，应单独推导输出形状及访存公式，再选择合适的基类。

在仓库根目录运行复制后的测试和回归测试。

```bash
python -m unittest discover -s tests -p test_multiply.py -v
python -m unittest discover -s tests
python -m unittest discover -s src
```

如后续增加设备性能对比，单独记录芯片、算子版本、输入、预热和重复次数、计时范围及原始数据来源，分开列出预测值和实测值。
