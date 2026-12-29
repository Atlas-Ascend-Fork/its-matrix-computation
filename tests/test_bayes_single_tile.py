# Copyright (c) 2026 Southeast University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from new_matmul_threemode import Matmul
from tile_search import candidate_tiles
from utils import Tensor, data_type_dict


def single_tile_model():
    model = Matmul(data_type_dict["fp16"])
    model(Tensor([16, 16]), Tensor([16, 16]))
    return model


class SingleTileBayesTests(unittest.TestCase):
    def test_uses_distinct_orders_within_budget(self):
        for budget, expected in ((1, 1), (5, 5), (15, 6)):
            with self.subTest(budget=budget):
                model = single_tile_model()
                with patch.object(model, "simulate", wraps=model.simulate) as simulate:
                    latency = model.compile_and_simulate(compile_mode="bayes", n_calls=budget)
                orders = [call.args[1].l1_loop_order for call in simulate.call_args_list]
                self.assertEqual(len(orders), expected)
                self.assertEqual(len(set(orders)), expected)
                self.assertIn(model.best_mapping.l1_loop_order, orders)
                self.assertTrue(math.isfinite(latency))
                self.assertGreater(latency, 0)

    def test_selects_lowest_cost_order(self):
        model = single_tile_model()
        with patch.object(model, "simulate", side_effect=[21, 12, 19]) as simulate:
            model.compile_and_simulate(compile_mode="bayes", n_calls=3)
        best = simulate.call_args_list[1].args[1]
        self.assertEqual(model.best_mapping.l1_loop_order, best.l1_loop_order)
        self.assertEqual(model.best_cycle_count, 12)

    def test_requires_positive_budget(self):
        for budget in (0, -1):
            with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, "n_calls"):
                single_tile_model().compile_and_simulate(compile_mode="bayes", n_calls=budget)


class CandidateTileTests(unittest.TestCase):
    def test_occupancy_preference_and_fallback(self):
        for mode in ("bayes", "exhaustive"):
            with self.subTest(mode=mode):
                self.assertEqual(list(candidate_tiles((32, 16, 16), 1500, mode)), [(32, 16, 16)])
                self.assertEqual(list(candidate_tiles((32, 16, 16), 1000, mode)), [(16, 16, 16)])
                self.assertEqual(list(candidate_tiles((32, 16, 16), 700, mode)), [])

    def test_fast_and_exhaustive_keep_candidate_order(self):
        fast = list(candidate_tiles((96, 32, 32), 30000, "fast"))
        full = list(candidate_tiles((96, 16, 16), 30000, "exhaustive"))
        self.assertEqual([tile[0] for tile in fast], [32, 64])
        self.assertEqual([tile[0] for tile in full], [96, 48, 32, 16, 80, 64])
