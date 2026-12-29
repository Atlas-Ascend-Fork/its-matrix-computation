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
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hardware import HardwareSpec
from modules import IOModule


class CoarseAccessSpec(HardwareSpec):
    def _init_bandwidth(self, mem1_gbps):
        for layer in ("L0A", "L0B", "L0C", "L1"):
            self.MIN_ACCESS[layer] *= 4
        super()._init_bandwidth(mem1_gbps)


class AlternateClockSpec(HardwareSpec):
    def _init_bandwidth(self, mem1_gbps):
        self.CLOCK_FREQ = 2e9
        super()._init_bandwidth(mem1_gbps)


class BandwidthTests(unittest.TestCase):
    def test_rates_do_not_depend_on_access_granularity(self):
        self.assertEqual(CoarseAccessSpec().IO_BW, HardwareSpec().IO_BW)

    def test_only_per_second_rates_scale_with_clock(self):
        spec = AlternateClockSpec()
        self.assertAlmostEqual(spec.IO_BW["MEM1"], 800.0)
        self.assertAlmostEqual(spec.IO_BW["L2→L1"], 145.0)
        self.assertAlmostEqual(spec.IO_BW["L1→L0B"], 110.0)
        self.assertEqual(spec.IO_BW["L0A→L1"], 512.0)
        self.assertEqual(spec.IO_BW["L0C→L2"], 86.0)
        self.assertEqual(spec.IO_BW["UB→L1"], 32.0)

    def test_dma_uses_aligned_bytes_and_per_cycle_rate(self):
        spec = CoarseAccessSpec()
        io = IOModule()
        with patch("modules.HW", HardwareSpec()), patch.object(io, "_bw_eff_from_curve", return_value=1.0):
            self.assertEqual(io.load(33, "UB", "L1"), 2.0)
        with patch("modules.HW", spec), patch.object(io, "_bw_eff_from_curve", return_value=1.0):
            self.assertEqual(spec.MIN_ACCESS["L1"], 128)
            self.assertEqual(io.store(33, "UB", "L1"), 4.0)
            spec.IO_BW["UB→L1"] = 64.0
            self.assertEqual(io.load(33, "UB", "L1"), 2.0)
            self.assertEqual(HardwareSpec().IO_BW["UB→L1"], 32.0)
