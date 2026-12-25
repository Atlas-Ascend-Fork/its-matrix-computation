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
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils import size


class SizeTests(unittest.TestCase):
    def test_list_and_tuple_have_the_same_product(self):
        self.assertEqual(size([2, 3, 4]), 24)
        self.assertEqual(size((2, 3, 4)), 24)

    def test_single_element(self):
        self.assertEqual(size([7]), 7)
        self.assertEqual(size((7,)), 7)

    def test_object_with_size_attribute(self):
        self.assertEqual(size(SimpleNamespace(size=11)), 11)


if __name__ == "__main__":
    unittest.main()
