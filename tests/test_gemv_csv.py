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

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from test_new_matmul_threemode import parse_dim


class GemvCsvTests(unittest.TestCase):
    def test_default_csv_reader_and_matrix_shapes(self):
        table = pd.read_csv(ROOT / "data" / "矩阵向量乘维度.csv")
        self.assertEqual(table.columns[0], "Input Shapes")
        self.assertIn("Compass roofline(original efficiency)", table.columns)
        # Ignore separator rows only. Partially filled rows still require a shape.
        shapes = table.dropna(how="all")["Input Shapes"]
        self.assertFalse(shapes.empty)
        for index, shape in shapes.items():
            with self.subTest(row=index + 2):
                self.assertIsInstance(shape, str)
                m, n, k = parse_dim(shape)
                self.assertGreater(min(m, n, k), 0)
                self.assertIn(1, (m, n))
