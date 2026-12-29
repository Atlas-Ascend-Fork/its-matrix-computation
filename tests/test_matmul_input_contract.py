# Copyright (c) 2026 Southeast University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from new_matmul_threemode import Matmul
from utils import Tensor, data_type_dict


class MatmulInputContractTests(unittest.TestCase):
    def setUp(self):
        self.op = Matmul(data_type_dict["fp16"])

    def test_shared_right_matrix_is_counted_once(self):
        for shape in ([256, 32], [4, 64, 32], (2, 2, 64, 32)):
            with self.subTest(shape=shape):
                output = self.op(Tensor(shape), Tensor((32, 16)))
                self.assertEqual(output.shape, [*shape[:-1], 16])
                self.assertEqual(self.op.M, 256)
                self.assertEqual(self.op.flop_count, 262144)
                self.assertEqual(self.op.io_count, 25600)

    def test_rejects_batched_weights_instead_of_ignoring_batch_dimensions(self):
        for shape in ([1, 32, 16], [4, 32, 16], [5, 32, 16], [2, 2, 32, 16]):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "BatchMatMul"):
                self.op(Tensor([4, 64, 32]), Tensor(shape))

    def test_rejects_scalars_and_vectors(self):
        for shape in ([], [32]):
            with self.subTest(left=shape), self.assertRaisesRegex(ValueError, "left"):
                self.op(Tensor(shape), Tensor([32, 16]))
            with self.subTest(right=shape), self.assertRaisesRegex(ValueError, "right"):
                self.op(Tensor([64, 32]), Tensor(shape))

    def test_invalid_k_does_not_replace_last_valid_graph(self):
        self.op(Tensor([64, 32]), Tensor([32, 16]))
        graph = self.op.computational_graph
        with self.assertRaisesRegex(ValueError, "K"):
            self.op(Tensor([4, 7, 8]), Tensor([32, 16]))
        self.assertIs(self.op.computational_graph, graph)
        self.assertEqual(self.op.input1_shape, [64, 32])
        self.assertEqual((self.op.M, self.op.K, self.op.N), (64, 32, 16))

    def test_rejects_mismatched_data_types(self):
        fp32 = data_type_dict["fp32"]
        with self.assertRaises(TypeError):
            self.op(Tensor([64, 32], fp32), Tensor([32, 16]))
        with self.assertRaises(TypeError):
            self.op(Tensor([64, 32]), Tensor([32, 16], fp32))

    def test_zero_k_keeps_the_output_shape(self):
        output = self.op(Tensor([4, 64, 0]), Tensor([0, 16]))
        self.assertEqual(output.shape, [4, 64, 16])
        self.assertEqual(self.op.flop_count, 0)
        self.assertEqual(self.op.io_count, 4 * 64 * 16 * 2)
