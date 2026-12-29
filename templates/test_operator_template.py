# Copyright (c) 2026 Southeast University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Copy to tests/test_<module>.py and update the import and expected values."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from operator_template import ExampleMul
from utils import Tensor, data_type_dict


class TestExampleMul(unittest.TestCase):
    def test_shape_and_logical_costs(self):
        # Replace the expected FLOPs if the formula changes. Units are bytes for IO.
        for name, read, write in (("fp16", 24, 12), ("fp32", 48, 24)):
            with self.subTest(dtype=name):
                dtype = data_type_dict[name]
                op = ExampleMul(dtype)
                output = op(Tensor([2, 3], dtype), Tensor([2, 3], dtype))
                self.assertEqual(output.shape, [2, 3])
                self.assertIs(output.data_type, dtype)
                self.assertEqual(op.output_elements, 6)
                self.assertEqual(op.flop_count, 6)
                self.assertEqual(op.logical_read_bytes, read)
                self.assertEqual(op.logical_write_bytes, write)
                self.assertEqual(op.io_count, read + write)
                self.assertEqual(op.workspace_bytes, 0)

    def test_reference(self):
        # Choose hand-computed values that distinguish the new formula from others.
        op = ExampleMul(data_type_dict["fp16"])
        left = np.array([2, -3, 0], dtype=np.float16)
        right = np.array([4, 2, -1], dtype=np.float16)
        output = op.reference(left, right)
        np.testing.assert_array_equal(output, [8, -6, 0])
        self.assertEqual(output.dtype, np.float16)

    def test_empty_axis(self):
        op = ExampleMul(data_type_dict["fp16"])
        output = op(Tensor([4, 0, 8]), Tensor([4, 0, 8]))
        self.assertEqual(output.shape, [4, 0, 8])
        self.assertEqual((op.flop_count, op.io_count), (0, 0))

    def test_unsupported_inputs(self):
        op = ExampleMul(data_type_dict["fp16"])
        with self.assertRaises(ValueError):
            op(Tensor([2, 3]), Tensor([1, 3]))
        with self.assertRaises(TypeError):
            op(Tensor([2, 3]), Tensor([2, 3], data_type_dict["fp32"]))


if __name__ == "__main__":
    unittest.main()
