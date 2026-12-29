# Copyright (c) 2026 Southeast University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Regression coverage for the bandwidth used by Matmul output writes."""

import copy
import unittest

from hardware import HW
from new_matmul_threemode import Matmul
from utils import data_type_dict


class MatmulWritebackBandwidthTests(unittest.TestCase):
    @staticmethod
    def _writeback_penalty(m):
        fp16 = data_type_dict["fp16"]
        model = Matmul(fp16)
        graph = model.ComputationalGraph(m, 128, 256, fp16)
        mapping = model.Mapping(128, 128, 128, "mnk")

        slower_write = copy.deepcopy(HW)
        slower_write.IO_BW["L2→DRAM"] /= 2
        return model.simulate(graph, mapping, slower_write) - model.simulate(graph, mapping)

    def test_tail_writeback_uses_output_bandwidth(self):
        self.assertGreater(self._writeback_penalty(128), 0)

    def test_intermediate_writeback_uses_output_bandwidth(self):
        # A full batch of 24 tiles is followed by the same two tiles as the tail-only case.
        self.assertGreater(self._writeback_penalty(1664), self._writeback_penalty(128))

    def test_partial_tiles_in_all_loop_orders(self):
        # 5 x 4 x 3 tiles with remainders on all axes and a half-full last batch.
        model = Matmul(data_type_dict["fp16"])
        graph = model.ComputationalGraph(275, 201, 147, data_type_dict["fp16"])
        expected = {
            "mkn": 473.67356933169873,
            "nkm": 444.3138106820739,
            "mnk": 473.67356933169873,
            "nmk": 439.3138106820739,
            "knm": 416.9226343681702,
            "kmn": 413.9226343681702,
        }
        for order, cycles in expected.items():
            with self.subTest(order=order):
                mapping = model.Mapping(64, 64, 64, order)
                self.assertAlmostEqual(model.simulate(graph, mapping), cycles, places=9)


if __name__ == "__main__":
    unittest.main()
