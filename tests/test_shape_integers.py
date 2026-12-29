# Copyright (c) 2026 Southeast University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fixed-width shape values must give the same model as Python integers."""

import sys
import unittest
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from new_matmul_threemode import Matmul
from operators import Concat, Reshape, Transpose
from utils import Tensor, data_type_dict, size, size_of_list

FP16 = data_type_dict["fp16"]


class ShapeIntegerTests(unittest.TestCase):
    def setUp(self):
        previous = np.seterr(over="raise")
        self.addCleanup(np.seterr, **previous)

    def test_products_widen_before_multiplication(self):
        cases = ((np.int16, 256), (np.int32, 65536), (np.int64, 2**32), (np.uint64, 2**32))
        for (kind, length), container in product(cases, (list, tuple)):
            with self.subTest(kind=kind, container=container):
                dims = container([kind(length), kind(length)])
                tensor = Tensor(dims)
                for result in (size_of_list(dims), size(dims), tensor.size):
                    self.assertIs(type(result), int)
                    self.assertEqual(result, length**2)
                self.assertIsInstance(dims[0], kind)
                self.assertIs(type(tensor.shape), container)
                self.assertIs(type(tensor.shape[0]), int)

    def test_empty_zero_and_mixed_shapes(self):
        self.assertEqual(size([]), 1)
        self.assertEqual(Tensor(()).size, 1)
        self.assertEqual(size((np.int16(256), np.int16(256), 0)), 0)
        self.assertEqual(Tensor([2, np.uint16(256), np.int32(256)]).size, 131072)
        self.assertEqual(size(np.empty((2, 3))), 6)
        self.assertIs(Tensor([True]).shape[0], True)
        self.assertEqual(Tensor([3.5]).shape[0], 3.5)

    def test_intervals_are_not_shape_indices(self):
        # int() silently converts nanoseconds to a dimension on some NumPy versions.
        for unit in ("ns", "s"):
            with self.subTest(unit=unit), self.assertRaises(TypeError):
                Tensor([np.timedelta64(3, unit)])

    def test_shared_weight_counts_and_roofline(self):
        op = Matmul(FP16)
        for dims, kind in (((8, 64, 128, 128), np.int16),
                           ((128, 512, 512, 256), np.int32),
                           ((1, 2**22, 2**22, 2**22), np.int64)):
            with self.subTest(kind=kind):
                b, m, k, n = dims
                op(Tensor([b, m, k]), Tensor([k, n]))
                reference = op.roofline_model()
                out = op(Tensor(list(map(kind, [b, m, k]))), Tensor((kind(k), kind(n))))
                self.assertEqual(out.size, b * m * n)
                self.assertEqual(op.flop_count, 2 * b * m * k * n)
                self.assertEqual(op.io_count, 2 * (b * m * k + k * n + b * m * n))
                self.assertEqual(op.roofline_model(), reference)
                for value in (op.M, op.K, op.N, op.flop_count, op.io_count):
                    self.assertIs(type(value), int)

    def test_int16_inputs_fit_but_computed_totals_do_not(self):
        op = Matmul(FP16)

        def fast(value):
            a = Tensor([value, value])
            out = op(a, a)
            self.assertEqual(out.size, 16384)
            self.assertEqual(op.flop_count, 4194304)
            self.assertEqual(op.io_count, 98304)
            return op.compile_and_simulate(compile_mode="fast")

        self.assertEqual(fast(np.int16(128)), fast(128))

    def test_concat_reshape_and_transpose(self):
        part = Tensor([np.int16(20000)])
        result = Concat(FP16)(part, part, 0)
        self.assertEqual(result.shape, [40000])
        dims = [np.int16(256)] * 2
        square = Reshape(FP16)(Tensor([65536]), dims)
        transpose = Transpose(FP16)
        self.assertEqual(transpose(square, [1, 0]).size, 65536)
        self.assertEqual(transpose.io_count, 131072)

    def test_dimension_aliases_share_legacy_storage(self):
        graph = Matmul.ComputationalGraph(M=np.int16(8), N=16, K=32, data_type=FP16)
        mapping = Matmul.Mapping(l1_tile_M=4, l1_tile_N=np.int16(8), l1_tile_K=16, l1_loop_order="mnk")
        for obj, prefix, alias_prefix in ((graph, "", "dim_"), (mapping, "l1_tile_", "l1_tile_")):
            for axis in ("M", "N", "K"):
                legacy = prefix + axis
                alias = alias_prefix + axis.lower()
                self.assertIs(type(getattr(obj, legacy)), int)
                setattr(obj, alias, np.int16(64))
                self.assertIs(type(getattr(obj, legacy)), int)
                self.assertEqual(getattr(obj, legacy), 64)
                setattr(obj, legacy, 128)
                self.assertEqual(getattr(obj, alias), 128)

    def test_direct_graph_and_tile_simulation(self):
        op = Matmul(FP16)

        def simulate(graph_type, tile_type):
            graph = op.ComputationalGraph(*([graph_type(128)] * 3), FP16)
            dims = [tile_type(64)] * 3
            mapping = op.Mapping(*dims, "mnk")
            tile = op.L1TileSimulator(*dims, FP16, mapping)
            return op.simulate(graph, mapping), tile.compute_cycle_count

        baseline = simulate(int, int)
        self.assertGreater(baseline[0], 0)
        self.assertEqual(baseline[1], 66)
        mapping = op.Mapping(64, 64, 64, "mnk")
        direct = op.L1TileSimulator.simulate_l1_tile_compute_cycle_count
        self.assertEqual(direct(*([np.int16(64)] * 3), FP16, mapping), baseline[1])
        for graph_type, tile_type in ((np.int16, int), (int, np.int16), (np.int16, np.int16)):
            self.assertEqual(simulate(graph_type, tile_type), baseline)
