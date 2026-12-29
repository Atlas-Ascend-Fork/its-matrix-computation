# Copyright (c) 2026 Southeast University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the documented copy-and-rename workflow in a separate project."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TemplateTests(unittest.TestCase):
    def test_renamed_operator_and_tests_run_without_templates_directory(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "src").mkdir()
            (project / "tests").mkdir()
            for module in ("utils.py", "operators.py", "elementwise.py"):
                shutil.copyfile(root / "src" / module, project / "src" / module)

            for source, target in (
                ("operator_template.py", "src/multiply.py"),
                ("test_operator_template.py", "tests/test_multiply.py"),
            ):
                code = (root / "templates" / source).read_text(encoding="utf-8")
                code = code.replace("operator_template", "multiply").replace("ExampleMul", "Mul")
                (project / target).write_text(code, encoding="utf-8")

            run = subprocess.run(
                [sys.executable, "-E", "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
                cwd=project, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("test_multiply.TestMul", run.stderr)


if __name__ == "__main__":
    unittest.main()
