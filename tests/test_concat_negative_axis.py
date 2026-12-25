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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from operators import Concat, Transpose
from utils import Tensor, data_type_dict

DTYPE = data_type_dict["fp16"]


class ConcatAxisTests(unittest.TestCase):
    def test_negative_last_axis_preserves_rank_and_size(self):
        result = Concat(DTYPE)(Tensor([2, 3]), Tensor([2, 3]), -1)
        self.assertEqual(result.shape, [2, 6])
        self.assertEqual(result.size, 12)

    def test_negative_axis_allows_different_concat_dimensions(self):
        result = Concat(DTYPE)(Tensor([2, 3]), Tensor([2, 4]), -1)
        self.assertEqual(result.shape, [2, 7])

    def test_first_axis_alias_and_positive_axis(self):
        for axis in (-2, 0):
            self.assertEqual(Concat(DTYPE)(Tensor([2, 3]), Tensor([4, 3]), axis).shape, [6, 3])

    def test_out_of_range_axes_are_rejected(self):
        for axis in (-3, 2):
            with self.assertRaises(ValueError):
                Concat(DTYPE)(Tensor([2, 3]), Tensor([2, 3]), axis)


if __name__ == "__main__":
    unittest.main()
