# Copyright (c) 2026 Southeast University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU checks for Add shape inference, cost accounting and numerical reference."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from add import Add
from utils import Tensor, data_type_dict

FP16 = data_type_dict["fp16"]
FP32 = data_type_dict["fp32"]


class AddTests(unittest.TestCase):
    def test_logical_costs(self):
        for dtype, read, write in ((FP16, 24, 12), (FP32, 48, 24)):
            with self.subTest(dtype=dtype.name):
                op = Add(dtype)
                output = op(Tensor([2, 3], dtype), Tensor((2, 3), dtype))
                self.assertEqual(output.shape, [2, 3])
                self.assertIs(output.data_type, dtype)
                self.assertEqual((output.size, op.output_elements, op.flop_count), (6, 6, 6))
                self.assertEqual((op.logical_read_bytes, op.logical_write_bytes), (read, write))
                self.assertEqual((op.load_count, op.store_count), (read, write))
                self.assertEqual(op.io_count, read + write)
                self.assertEqual(op.peak_memory_usage, read + write)
                self.assertEqual(op.workspace_bytes, 0)
                self.assertIsNone(op.latency)

    def test_scalar_and_empty_axis_replace_previous_costs(self):
        op = Add(FP16)
        self.assertEqual(op(Tensor([]), Tensor(())).shape, [])
        self.assertEqual((op.output_elements, op.flop_count, op.io_count), (1, 1, 6))
        output = op(Tensor([4, 0, 8]), Tensor([4, 0, 8]))
        self.assertEqual(output.shape, [4, 0, 8])
        self.assertEqual((op.output_elements, op.flop_count, op.io_count), (0, 0, 0))
        self.assertEqual((op.load_count, op.store_count, op.peak_memory_usage), (0, 0, 0))

    def test_fixed_width_dimensions_are_widened_before_multiplication(self):
        op = Add(FP16)
        shape = [np.int16(256), np.int16(256)]
        # Older Tensor versions can overflow their cached size during construction.
        with np.errstate(over="ignore"):
            left, right = Tensor(shape), Tensor(shape)
        with np.errstate(over="raise"):
            output = op(left, right)
        self.assertTrue(all(type(axis) is int for axis in output.shape))
        self.assertEqual((output.size, op.flop_count), (65536, 65536))
        self.assertEqual((op.load_count, op.store_count, op.io_count), (262144, 131072, 393216))
        self.assertIsInstance(shape[0], np.int16)

    def test_large_shape_requires_no_array_allocation(self):
        op = Add(FP32)
        shape = [2**32, 2**32]
        output = op(Tensor(shape, FP32), Tensor(shape, FP32))
        self.assertEqual(output.size, 2**64)
        self.assertEqual(op.io_count, 12 * 2**64)

    def test_output_shape_is_independent_of_inputs_and_operator(self):
        op = Add(FP16)
        left, right = Tensor([2, 3]), Tensor([2, 3])
        output = op(left, right)
        output.shape[0] = 1
        self.assertEqual(left.shape, [2, 3])
        self.assertEqual(right.shape, [2, 3])
        self.assertEqual(op.output_shape, [2, 3])

    def test_rejects_broadcast_and_reshape_without_changing_last_success(self):
        op = Add(FP16)
        op(Tensor([7]), Tensor([7]))
        for shape in ([1, 3], [3], [3, 2], [6], []):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                op(Tensor([2, 3]), Tensor(shape))
        self.assertEqual((op.output_shape, op.flop_count, op.io_count), ([7], 7, 42))

    def test_validates_each_dimension_on_both_sides(self):
        op = Add(FP16)
        for dim in (True, np.bool_(True), 1.0, np.float32(1), 1.5):
            with self.subTest(dim=dim):
                with self.assertRaises(TypeError):
                    op(Tensor([1]), Tensor([dim]))
                with self.assertRaises(TypeError):
                    op(Tensor([dim]), Tensor([1]))
        with self.assertRaises(ValueError):
            op(Tensor([-1, 0]), Tensor([-1, 0]))
        with self.assertRaises(TypeError):
            op(Tensor([1]), np.array([1]))

    def test_time_intervals_are_not_dimension_indices(self):
        right = Tensor([3])
        right.shape[0] = np.timedelta64(3, "ns")
        with self.assertRaises(TypeError):
            Add(FP16)(Tensor([3]), right)

    def test_rejects_unsupported_or_mismatched_types(self):
        with self.assertRaises(TypeError):
            Add(data_type_dict["int8"])
        with self.assertRaises(TypeError):
            Add(np.array(FP16))
        for a, b in ((FP16, FP32), (FP32, FP16), (FP32, FP32), (FP16, np.array(FP16))):
            with self.assertRaises(TypeError):
                Add(FP16)(Tensor([1], a), Tensor([1], b))

    def test_reference_values_dtype_and_independent_output(self):
        for dtype, np_type in ((FP16, np.float16), (FP32, np.float32)):
            with self.subTest(dtype=dtype.name):
                op = Add(dtype)
                left = np.array([[1.5, -3, 0], [2, -1, 4]], dtype=np_type)
                right = np.array([[0.5, 2, -1], [-2, 1, 0.25]], dtype=np_type)
                before = left.copy(), right.copy()
                output = op.reference(left, right)
                np.testing.assert_array_equal(output, [[2, -1, -1], [0, 0, 4.25]])
                self.assertEqual(output.dtype, np_type)
                for item, original in zip((left, right), before):
                    np.testing.assert_array_equal(item, original)
                    self.assertFalse(np.shares_memory(item, output))
                self.assertIsNone(op.output_shape)

    def test_reference_supports_scalar_and_empty_array(self):
        op = Add(FP16)
        scalar = np.array(1.5, dtype=np.float16)
        output = op.reference(scalar, scalar)
        self.assertIsInstance(output, np.ndarray)
        self.assertEqual((output.shape, output.item()), ((), 3.0))
        empty = np.empty((4, 0, 8), dtype=np.float16)
        self.assertEqual(op.reference(empty, empty).shape, empty.shape)

    def test_reference_rejects_implicit_conversions_and_broadcasting(self):
        op = Add(FP16)
        left = np.ones((2, 3), dtype=np.float16)
        with self.assertRaises(ValueError):
            op.reference(left, left[:1])
        with self.assertRaises(TypeError):
            op.reference(left, left.astype(np.float32))
        with self.assertRaises(TypeError):
            op.reference(left.tolist(), left)
        with self.assertRaises(ValueError):
            op.reference(left.T, left.T)
        masked = np.ma.array(left, mask=True)
        for a, b in ((left, masked), (masked, left)):
            with self.assertRaises(TypeError):
                op.reference(a, b)


if __name__ == "__main__":
    unittest.main()
