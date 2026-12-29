# Copyright (c) 2026 Southeast University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import csv
import sys
import unittest
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from new_matmul_threemode import load_efficiency_dict


class EfficiencyValidationTests(unittest.TestCase):
    def test_invalid_efficiency_reports_data_row(self):
        for value in ("0", "-1", "1.001", "997183", "997964", "nan", "inf", "-inf", "", "oops"):
            with self.subTest(value=value):
                source = StringIO(f"traffic_size(KB),efficiency\n0,0.5\n28.5,{value}\n")
                with self.assertRaisesRegex(ValueError, "efficiency.*row 3"):
                    load_efficiency_dict(source)

    def test_invalid_traffic_sizes_are_rejected(self):
        for value in ("-1", "nan", "inf", "oops"):
            with self.subTest(value=value):
                source = StringIO(f"traffic_size(KB),efficiency\n{value},0.5\n")
                with self.assertRaisesRegex(ValueError, "traffic_size"):
                    load_efficiency_dict(source)

    def test_missing_column_and_empty_profile(self):
        for text in ("size,efficiency\n2,0.4\n", "traffic_size(KB),efficiency\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                load_efficiency_dict(StringIO(text))

    def test_zero_traffic_and_unit_efficiency_are_valid(self):
        source = StringIO("traffic_size(KB),efficiency\n4,1\n0,0.3\n")
        self.assertEqual(load_efficiency_dict(source), [(0, 0.3), (4, 1)])

    def test_l0b_preserves_bandwidth_and_bounds_model_efficiency(self):
        path = ROOT / "data/l12L0B_efficiency.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            rows = {float(row["traffic_size(KB)"]): row for row in csv.DictReader(stream)}
        curve = dict(load_efficiency_dict(path))
        for size, bandwidth in ((60, 220.06798), (63.5, 220.09394)):
            self.assertAlmostEqual(float(rows[size]["bandwidth(GB/s)"]), bandwidth)
            self.assertEqual(curve[size], 1.0)
        self.assertEqual(curve[28.5], 0.997964)
