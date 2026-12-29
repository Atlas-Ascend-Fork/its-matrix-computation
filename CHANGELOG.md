<!--
Copyright (c) 2026 Southeast University.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->
# Changelog

本文档记录 SimNPU 的重要变更。

格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。版本号建议遵循语义化版本规范。尚未发布的改动记录在 `Unreleased` 部分，正式发布时再移动到对应版本条目。

## [Unreleased]

### Added

- 新增独立 FP16 BatchMatMul 的形状推导、逻辑读写量、Roofline 与串行时延估算。

- 新增 `CONTRIBUTING.md`，说明贡献流程、Issue 创建规范、PR 提交规范、测试要求和交付件清单。
- 新增 `SECURITY.md`，说明运行用户建议、文件权限、构建与运行安全、公网地址声明和漏洞报告机制。
- 增加 QA-SIG 文档完备性相关说明。
- 新增二元逐元素算子开发与测试模板，以及 FP16、FP32 同形状 Add 的形状推导、逻辑成本统计和 NumPy 数值参考。

### Changed

- 将 IO_BW 中按字节/周期给出的假设带宽与访问粒度分离，保留默认数值并记录待标定路径（#22）。

### Fixed

- 修正 Matmul 对中间批次和尾批输出写回周期的估算，按 `L2→DRAM` 带宽计算。
- 修复 Bayes 仅有一个合法分块时搜索区间上下界相等导致的异常，按预算比较不同循环顺序（#39）。
- 修正 Matmul 静默忽略右矩阵批次维度的问题，显式校验秩、内维和数据类型，保留左侧多维输入共享二维权重的行为。
- 修复 Matmul 忽略 910B1 配置中 FP16 矩阵算力、MEM1 容量和带宽的问题。支持指定配置文件并校验必填字段，保留默认仿真结果（#16）。
- 修复 NumPy 定宽整数维度在张量元素数、矩阵运算量、读写量和分块周期计算中溢出的问题。
- 先按 rank 归一化现有负轴索引，再确认每个轴恰好出现一次；非法、重复或越界轴统一抛 ValueError，增加 CPU 回归测试并说明规则。
- 在任何比较与切片前按 rank 归一化负轴，并显式拒绝越界轴；增加 CPU 回归测试，记录负轴规则和边界行为。
- 修正 L1 到 L0A/L0B 带宽效率曲线中丢失小数点的测量值。
- 校验效率曲线输入，保留 L1→L0B 两个高流量点的原始带宽并将模型效率限制为 1（#18、#19）。

### Security

- 明确 SimNPU 默认本地运行，不要求开放网络端口或访问固定公网地址。
- 明确禁止在仓库中提交密码、Token、私钥、内部地址和其他敏感信息。
- 增加普通用户运行、文件权限和依赖安装安全建议。

---

## 版本记录模板

正式发布新版本时，请复制以下模板，并将版本号和日期替换为实际信息：

```markdown
## [X.Y.Z] - YYYY-MM-DD

### Added

- 新增功能。

### Changed

- 行为、接口、配置或依赖变化。

### Deprecated

- 已弃用但尚未删除的功能。

### Removed

- 已删除的功能。

### Fixed

- Bug 修复。

### Security

- 安全修复或安全策略变化。
```

## 记录规则

更新 `CHANGELOG.md` 时请遵循以下规则：

1. 只记录对用户、开发者、测试或部署有实际影响的变更。
2. 不逐条复制全部 Commit。
3. 使用明确、可理解的描述。
4. 对不兼容变化显著标注。
5. 对配置格式、命令行参数、输入输出和默认行为变化进行说明。
6. 对性能和精度变化说明测试条件。
7. 对安全修复避免在补丁发布前公开可利用细节。
8. 每个正式版本必须包含版本号和发布日期。
9. 尚未发布的变更统一放在 `Unreleased`。
10. 发布后将对应内容从 `Unreleased` 移入正式版本条目。

## 变更类别说明

| 类别 | 含义 |
|---|---|
| Added | 新增功能、文件、配置或测试 |
| Changed | 已有行为、接口、默认值或依赖变化 |
| Deprecated | 即将删除的功能 |
| Removed | 已删除的功能 |
| Fixed | Bug 修复 |
| Security | 安全修复和安全策略变化 |

## 版本历史补录

如果 SimNPU 已存在正式发布版本，请根据 Release、Tag、Commit 和历史文档补录版本记录。补录时不得猜测版本日期、性能数据或测试结论，应以可审计的仓库记录和测试材料为准。
