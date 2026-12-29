# Copyright (c) 2026 Southeast University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hardware import HW, HardwareSpec
from new_matmul_threemode import Matmul
from utils import Tensor, data_type_dict


class HardwareProfileTests(unittest.TestCase):
    @staticmethod
    def fast_latency(spec, m=1096, k=1600, n=1096):
        op = Matmul(data_type_dict["fp16"])
        op(Tensor([m, k]), Tensor([k, n]))
        return op.compile_and_simulate(spec, compile_mode="fast")

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "profile.json"
        self.profile = json.loads((ROOT / "data/npu_910B1.json").read_text(encoding="utf-8"))

    def load_profile(self):
        self.path.write_text(json.dumps(self.profile), encoding="utf-8")
        return HardwareSpec(self.path)

    def test_default_profile_preserves_910b1_estimate(self):
        legacy = copy.deepcopy(HW)
        legacy.IO_BW["L2→DRAM"] = legacy.IO_BW["Real DRAM→L1"]
        self.assertAlmostEqual(self.fast_latency(legacy) * 1e6, 15.432770338037084, places=9)
        self.assertAlmostEqual(self.fast_latency(HW) * 1e6, 15.861418986685733, places=9)
        self.assertEqual(self.fast_latency(self.load_profile()), self.fast_latency(HW))

    def test_no_argument_constructor_reads_the_default_file(self):
        self.profile["matrix"]["float16"]["tflops"] = 176.5
        self.profile["mem1"]["GBps"] = 800
        self.path.write_text(json.dumps(self.profile), encoding="utf-8")
        with patch("hardware.DEFAULT_PROFILE", self.path):
            spec = HardwareSpec()
        self.assertEqual(spec.CUBE_MACS_PER_CORE, HW.CUBE_MACS_PER_CORE / 2)
        self.assertEqual(spec.IO_BW["MEM1"], HW.IO_BW["MEM1"] / 2)
        self.assertGreater(self.fast_latency(spec), self.fast_latency(HW))

    def test_lower_compute_rate_slows_tiled_matmul(self):
        self.profile["matrix"]["float16"]["tflops"] = 176.5
        spec = self.load_profile()
        self.assertEqual(spec.CUBE_MACS_PER_CORE, HW.CUBE_MACS_PER_CORE / 2)
        self.assertEqual(spec.IO_BW, HW.IO_BW)
        self.assertGreater(self.fast_latency(spec), self.fast_latency(HW))

    def test_bandwidth_affects_tiled_matmul_and_gemv(self):
        self.profile["mem1"]["GBps"] = 800
        spec = self.load_profile()
        self.assertEqual(spec.CUBE_MACS_PER_CORE, HW.CUBE_MACS_PER_CORE)
        self.assertEqual(spec.IO_BW["MEM1"], 800e9 / HW.CLOCK_FREQ)
        self.assertGreater(self.fast_latency(spec), self.fast_latency(HW))
        self.assertAlmostEqual(self.fast_latency(spec, m=1) / self.fast_latency(HW, m=1), 2)

    def test_capacity_is_converted_from_gib_to_bytes(self):
        self.profile["mem1"]["GiB"] = 32
        self.assertEqual(self.load_profile().MEM_CAPACITY, 32 * 1024**3)
        self.assertEqual(HW.MEM_CAPACITY, 64 * 1024**3)

    def test_legacy_profile_attributes_share_storage(self):
        spec = self.load_profile()
        spec.cube_macs_per_core = 2048
        spec.mem_capacity = 32 * 1024**3
        self.assertEqual(spec.CUBE_MACS_PER_CORE, 2048)
        self.assertEqual(spec.MEM_CAPACITY, 32 * 1024**3)
        spec.CUBE_MACS_PER_CORE = 1024
        spec.MEM_CAPACITY = 16 * 1024**3
        self.assertEqual(spec.cube_macs_per_core, 1024)
        self.assertEqual(spec.mem_capacity, 16 * 1024**3)

    def test_missing_and_malformed_files(self):
        with self.assertRaises(FileNotFoundError):
            HardwareSpec(self.path)
        self.path.write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "profile.json"):
            HardwareSpec(self.path)

    def test_required_fields_must_be_positive_finite_numbers(self):
        for field in ("matrix.float16.tflops", "mem1.GBps", "mem1.GiB"):
            *sections, key = field.split(".")
            parent = self.profile
            for section in sections:
                parent = parent[section]
            original = parent.pop(key)
            with self.subTest(missing=field), self.assertRaisesRegex(ValueError, field):
                self.load_profile()
            for value in (0, -1, True, "12", None, float("nan"), float("inf"), 5e-324, 1e308):
                parent[key] = value
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    self.load_profile()
            parent[key] = original


if __name__ == "__main__":
    unittest.main()
