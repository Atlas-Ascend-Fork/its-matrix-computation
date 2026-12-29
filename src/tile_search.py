# Copyright (c) 2026 Southeast University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Candidate generation and selection for L1 tile searches."""
import logging
from itertools import product


LOGGER = logging.getLogger(__name__)
LOOP_ORDERS = ("mkn", "nkm", "mnk", "nmk", "knm", "kmn")


def _dimensions(dim, mode):
    if mode == "fast":
        candidates = [size for size in (32, 64, 128, 256, 512) if size <= max(32, dim)]
    else:
        candidates = range(16, max(16, dim) + 1, 16)
    return sorted(candidates, key=lambda size: (dim % size != 0, -size))


def candidate_tiles(shape, capacity, mode):
    """Prefer 60% L1 occupancy and relax it only if no tile meets it."""
    axes = [_dimensions(dim, mode) for dim in shape]
    counts = [len(axis) for axis in axes]
    total = counts[0] * counts[1] * counts[2]
    if mode == "exhaustive":
        LOGGER.info(
            "[exhaustive] 候选空间: M×N×K×order = %d×%d×%d×%d = %d",
            counts[0], counts[1], counts[2], len(LOOP_ORDERS), total * len(LOOP_ORDERS),
        )
    for threshold in (0.60, 0.0):
        count = 0
        for m, n, k in product(*axes):
            elements = m * n + n * k + m * k
            if elements <= capacity and elements / max(1, capacity) >= threshold:
                count += 1
                yield m, n, k
        if mode == "bayes":
            if threshold:
                LOGGER.info("[贝叶斯] 有效 tile 组合数: %d / %d（总候选）", count, total)
            else:
                LOGGER.info("[贝叶斯] 放宽约束后有效 tile 组合数: %d", count)
        if count:
            return


def _search_bayes(objective, tile_count, order_count, n_calls):
    """Return the best indices, cycle count and observed costs."""
    if n_calls <= 0:
        raise ValueError("n_calls must be positive")
    if tile_count == 1:
        # A single tile leaves only the loop order to optimize.
        values = [objective((0, index)) for index in range(min(order_count, n_calls))]
        best = min(range(len(values)), key=values.__getitem__)
        return (0, best), values[best], values

    from skopt import gp_minimize
    from skopt.space import Integer

    space = [
        Integer(0, tile_count - 1, name="tile_idx"),
        Integer(0, order_count - 1, name="lo_idx"),
    ]
    result = gp_minimize(
        objective,
        space,
        n_calls=n_calls,
        n_initial_points=min(15, tile_count, n_calls),
        random_state=42,
        noise=1e-10,
        acq_func="EI",
    )
    return result.x, result.fun, result.func_vals


def _report_bayes(tile, order, cycles, values, clock_freq):
    LOGGER.info("[贝叶斯 完成] 共评估 %d 次", len(values))
    LOGGER.info("[贝叶斯 最优分块策略] tile_M=%d, tile_N=%d, tile_K=%d", tile[0], tile[1], tile[2])
    LOGGER.info("[贝叶斯 循环顺序] %s", order)
    LOGGER.info("[贝叶斯 预估执行时间] %.3f μs  (%d cycles)", cycles / clock_freq * 1e6, cycles)
    LOGGER.info("[贝叶斯 收敛曲线] call -> best_cycles_so_far:")
    best = float("inf")
    for index, cost in enumerate(values, start=1):
        if cost < best:
            best = cost
            LOGGER.info("  #%03d: %.0f", index, best)


def bayes_mapping(tiles, evaluate, n_calls, clock_freq):
    """Evaluate tile and order indices and return the selected mapping's parameters."""
    calls = 0

    def objective(params):
        nonlocal calls
        calls += 1
        tile = tiles[int(params[0])]
        order = LOOP_ORDERS[int(params[1])]
        cost = float(evaluate(tile, order))
        LOGGER.info(
            "[贝叶斯 #%03d] tile=(%5d,%5d,%5d) order=%s  cycles=%.0f",
            calls, tile[0], tile[1], tile[2], order, cost,
        )
        return cost

    try:
        best, cycles, values = _search_bayes(objective, len(tiles), len(LOOP_ORDERS), n_calls)
    except ImportError:
        LOGGER.error("[贝叶斯] scikit-optimize 未安装，请执行: pip install scikit-optimize")
        raise
    tile = tiles[int(best[0])]
    order = LOOP_ORDERS[int(best[1])]
    _report_bayes(tile, order, int(cycles), values, clock_freq)
    return tile, order, int(cycles)
