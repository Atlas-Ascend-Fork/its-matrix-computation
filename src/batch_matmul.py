# Copyright (c) 2026 Southeast University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shape and cycle model for independent, non-transposed FP16 matrix pairs."""

from math import isfinite
from numbers import Integral
from operator import attrgetter, index

from hardware import HW
from new_matmul_threemode import Matmul
from operators import Operator
from utils import Tensor, data_type_dict


def _efficiency(curve, byte_count, default):
    """Match the measured threshold at or below the transfer size."""
    for size_kib, efficiency in reversed(curve):
        if byte_count >= size_kib * 1024:
            return efficiency
    return default


def _dimension_alias(legacy_name):
    """Share storage with Matmul-style upper-case dimension fields."""
    def write(instance, value):
        setattr(instance, legacy_name, value)

    return property(attrgetter(legacy_name), write)


class BatchMatMul(Operator):
    """[B, M, K] x [B, K, N] -> [B, M, N], without broadcasting."""

    dim_m = _dimension_alias("M")
    dim_k = _dimension_alias("K")
    dim_n = _dimension_alias("N")

    def __init__(self, data_type):
        if data_type != data_type_dict["fp16"]:
            raise TypeError("BatchMatMul currently models FP16 only")
        super().__init__(0, 0, 0, 0, data_type)
        self._single = Matmul(data_type)
        self.batch_size = None

    def __call__(self, left: Tensor, right: Tensor) -> Tensor:
        if left.data_type != self.data_type or right.data_type != self.data_type:
            raise TypeError("BatchMatMul requires two FP16 tensors")
        if len(left.shape) != 3 or len(right.shape) != 3:
            raise ValueError("Expected [B, M, K] and [B, K, N]")
        dims = (*left.shape, *right.shape)
        if any(isinstance(d, bool) or not isinstance(d, Integral) or d <= 0 for d in dims):
            raise ValueError("BatchMatMul dimensions must be positive integers")
        # Reject time intervals that NumPy registers as Integral but cannot use as indices.
        b, m, k, other_b, other_k, n = map(index, dims)
        if b != other_b:
            raise ValueError("Batch sizes must match, broadcasting is not supported")
        if k != other_k:
            raise ValueError("Inner dimensions K must match")

        self._single(Tensor([m, k], self.data_type), Tensor([k, n], self.data_type))
        self.batch_size = b
        self.dim_m, self.dim_k, self.dim_n = m, k, n
        self.input1_shape, self.input2_shape = [b, m, k], [b, k, n]
        self.output_shape = [b, m, n]
        word = self.data_type.word_size
        self.flop_count = 2 * b * m * n * k
        self.load_count = b * (m * k + k * n) * word
        self.store_count = b * m * n * word
        self.io_count = self.load_count + self.store_count
        self.peak_memory_usage = self.io_count
        self._clear_estimate()
        self.roofline_latency = None
        return Tensor(self.output_shape.copy(), self.data_type)

    def roofline_model(self, chip_type=HW):
        """Return Matmul's five Roofline fields, using whole-batch logical bytes."""
        self._check_ready(chip_type)
        peak = (chip_type.CUBE_UTILIZATION * chip_type.CUBE_MACS_PER_CORE
                * 2 * chip_type.AI_CORE_COUNT * chip_type.CLOCK_FREQ)
        efficiency = _efficiency(self._single.OUT2L1_eff_list, self.io_count, 0.2)
        compute = self.flop_count / peak
        transfer = self.io_count / (chip_type.IO_BW["MEM1"] * efficiency * chip_type.CLOCK_FREQ)
        self.roofline_latency = max(compute, transfer)
        return self.flop_count, peak, compute, transfer, self.roofline_latency

    def compile_and_simulate(self, chip_type=HW, compile_mode="fast"):
        """Search one matrix once, then repeat its execution B times. Return seconds."""
        self._clear_estimate()
        self._check_ready(chip_type)
        if compile_mode not in ("fast", "exhaustive"):
            raise ValueError("BatchMatMul supports fast and exhaustive")
        self._single.best_mapping = None
        seconds = self._single.compile_and_simulate(chip_type, compile_mode=compile_mode)
        if self._single.best_mapping is None and min(self.dim_m, self.dim_n) > 1:
            raise ValueError("No legal Matmul tile fits the L1 capacity")
        if not isfinite(seconds) or seconds <= 0:
            raise ValueError("Invalid single-matrix estimate")
        self.best_mapping = self._single.best_mapping
        self.best_latency = self.latency = self.batch_size * seconds
        self.best_cycle_count = self.latency * chip_type.CLOCK_FREQ
        return self.latency

    def _clear_estimate(self):
        self.latency = self.best_latency = None
        self.best_mapping = self.best_cycle_count = None

    def _check_ready(self, chip):
        if self.batch_size is None:
            raise RuntimeError("Bind two tensors before estimating BatchMatMul")
        if (isinstance(chip.AI_CORE_COUNT, bool) or not isinstance(chip.AI_CORE_COUNT, Integral)
                or chip.AI_CORE_COUNT <= 0):
            raise ValueError("AI_CORE_COUNT must be a positive integer")
        rates = [chip.CLOCK_FREQ, chip.CUBE_MACS_PER_CORE, chip.CUBE_UTILIZATION]
        rates.extend(chip.IO_BW[key] for key in ("MEM1", "Real DRAM→L1", "L2→DRAM", "L1→L0A", "L1→L0B"))
        if any(not isfinite(rate) or rate <= 0 for rate in rates):
            raise ValueError("BMM requires finite positive clock, throughput and bandwidth")
