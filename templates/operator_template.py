# Copyright (c) 2026 Southeast University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Copy to src/<module>.py and rename ExampleMul in both template files."""

import numpy as np

from elementwise import BinaryElementwise


class ExampleMul(BinaryElementwise):
    """Example only. Replace the formula and operation count together."""

    # The shared model assumes two reads, one write and no temporary tensor.
    flops_per_element = 1

    def _compute(self, left: np.ndarray, right: np.ndarray, output: np.ndarray) -> None:
        # Use out= to preserve the requested dtype and zero-dimensional outputs.
        np.multiply(left, right, out=output)
