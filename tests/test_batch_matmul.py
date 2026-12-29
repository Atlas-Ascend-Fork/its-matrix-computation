# Copyright (c) 2026 Southeast University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import contextlib
import io
import sys
import unittest
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from batch_matmul import BatchMatMul
from hardware import HW
from new_matmul_threemode import Matmul
from utils import Tensor, data_type_dict


class BatchMatMulTests(unittest.TestCase):
    def setUp(self):
        self.fp16 = data_type_dict["fp16"]
        self.op = BatchMatMul(self.fp16)

    def test_numpy_shapes_and_logical_bytes(self):
        for b, m, k, n in [(1, 7, 5, 3), (4, 64, 32, 16), (3, 1, 31, 19), (2, 5, 3, 1)]:
            with self.subTest(b=b, m=m, k=k, n=n):
                a = np.ones((b, m, k), dtype=np.float16)
                w = np.ones((b, k, n), dtype=np.float16)
                c = a @ w
                out = self.op(Tensor(a.shape), Tensor(w.shape))
                self.assertEqual(out.shape, list(c.shape))
                self.assertEqual(self.op.load_count, a.nbytes + w.nbytes)
                self.assertEqual(self.op.store_count, c.nbytes)
                self.assertEqual(self.op.io_count, a.nbytes + w.nbytes + c.nbytes)
                self.assertEqual(self.op.flop_count, 2 * c.size * k)

    def test_independent_weights_and_batch_roofline(self):
        self.op(Tensor([4, 64, 32]), Tensor([4, 32, 16]))
        self.assertEqual(self.op.io_count, 28672)
        flops, peak, compute, transfer, seconds = self.op.roofline_model()
        self.assertEqual(flops, 262144)
        self.assertEqual(compute, flops / peak)
        self.assertEqual(seconds, max(compute, transfer))
        slow = deepcopy(HW)
        slow.IO_BW["MEM1"] /= 2
        self.assertEqual(self.op.roofline_model(slow)[3], 2 * transfer)

    def test_b1_matches_matmul_and_serial_repeats(self):
        single = Matmul(self.fp16)
        shapes = [(64, 32, 16), (1, 17, 31), (7, 9, 1)]
        for (m, k, n), mode, b in product(shapes, ("fast", "exhaustive"), (1, 5)):
            with self.subTest(shape=(b, m, k, n), mode=mode), contextlib.redirect_stdout(io.StringIO()):
                single(Tensor([m, k]), Tensor([k, n]))
                reference = single.compile_and_simulate(compile_mode=mode)
                self.op(Tensor([b, m, k]), Tensor([b, k, n]))
                if b == 1:
                    self.assertEqual(self.op.roofline_model(), single.roofline_model())
                self.assertEqual(self.op.compile_and_simulate(compile_mode=mode), b * reference)
                if min(m, n) == 1:
                    self.assertIsNone(self.op.best_mapping)

    def test_integer_dimensions_preserve_matmul_fields(self):
        b, m, k, n = map(np.int16, (2, 32, 64, 128))
        self.op(Tensor([b, m, k]), Tensor([b, k, n]))
        self.assertEqual((self.op.M, self.op.K, self.op.N), (32, 64, 128))
        self.assertEqual(self.op.flop_count, 2 * 2 * 32 * 64 * 128)
        for axis in ("M", "K", "N"):
            alias = "dim_" + axis.lower()
            self.assertIs(type(getattr(self.op, axis)), int)
            setattr(self.op, alias, 32)
            self.assertEqual(getattr(self.op, axis), 32)
            setattr(self.op, axis, 16)
            self.assertEqual(getattr(self.op, alias), 16)

    def test_time_intervals_are_not_batch_indices(self):
        batch = np.timedelta64(2, "ns")
        with self.assertRaises(TypeError):
            self.op(Tensor([batch, 3, 4]), Tensor([batch, 4, 5]))

    def test_no_broadcast_or_invalid_dimensions(self):
        for a, w in [
            ([3, 8], [1, 8, 4]), ([4, 3, 8], [8, 4]), ([4, 3, 8], [1, 8, 4]),
            ([4, 3, 8], [5, 8, 4]), ([4, 3, 8], [4, 9, 4]), ([0, 3, 8], [0, 8, 4]),
            ([4, -3, 8], [4, 8, 4]), ([4, 3, 0], [4, 0, 4]), ([2, 3.5, 8], [2, 8, 4]),
            ([True, 3, 8], [1, 8, 4]), ([1, 2, 3, 8], [1, 2, 8, 4]),
        ]:
            with self.subTest(left=a, right=w), self.assertRaises(ValueError):
                self.op(Tensor(a), Tensor(w))

    def test_dtype_and_unbound_model(self):
        with self.assertRaises(TypeError):
            BatchMatMul(data_type_dict["fp32"])
        with self.assertRaises(TypeError):
            self.op(Tensor([2, 4, 8]), Tensor([2, 8, 3], data_type_dict["int8"]))
        for method in (self.op.compile_and_simulate, self.op.roofline_model):
            with self.assertRaises(RuntimeError):
                method()

    def test_invalid_mode_or_no_tile_never_reports_old_result(self):
        self.op(Tensor([2, 32, 32]), Tensor([2, 32, 32]))
        self.op.compile_and_simulate()
        with self.assertRaises(ValueError):
            self.op.compile_and_simulate(compile_mode="unknown")
        self.assertIsNone(self.op.best_mapping)
        chip = deepcopy(HW)
        chip.L1_CAPACITY = 16
        with self.assertRaisesRegex(ValueError, "L1"):
            self.op.compile_and_simulate(chip)
        self.assertIsNone(self.op.latency)

    def test_invalid_rates_rejected_before_estimation(self):
        self.op(Tensor([1, 4, 8]), Tensor([1, 8, 4]))
        for key in ("CLOCK_FREQ", "CUBE_MACS_PER_CORE", "CUBE_UTILIZATION", "MEM1"):
            chip = deepcopy(HW)
            if key == "MEM1":
                chip.IO_BW[key] = float("nan")
            else:
                setattr(chip, key, 0)
            with self.assertRaises(ValueError):
                self.op.roofline_model(chip)
            with self.assertRaises(ValueError):
                self.op.compile_and_simulate(chip)
