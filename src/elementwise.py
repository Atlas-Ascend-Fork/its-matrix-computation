# Copyright (c) 2026 Southeast University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Logical costs for dense, out-of-place binary elementwise operators."""

from abc import ABC, abstractmethod
from numbers import Integral
from operator import index
from typing import List

import numpy as np

from operators import Operator
from utils import DataType, Tensor, data_type_dict


def _shape(tensor: Tensor) -> List[int]:
    if not isinstance(tensor.shape, (list, tuple)):
        raise TypeError("Expected a list or tuple of dimensions")
    dims = []
    for dim in tensor.shape:
        if isinstance(dim, bool) or not isinstance(dim, Integral):
            raise TypeError("Dimensions must be integers, excluding bool")
        # Unlike int(), index() rejects time deltas registered as NumPy integers.
        value = index(dim)
        if value < 0:
            raise ValueError("Dimensions must be non-negative")
        dims.append(value)
    return dims


class BinaryElementwise(Operator, ABC):
    """Read two equal dense tensors once and write a separate output, in bytes."""

    flops_per_element = 1

    def __init__(self, data_type: DataType):
        if data_type is data_type_dict["fp16"]:
            self._numpy_dtype = np.float16
        elif data_type is data_type_dict["fp32"]:
            self._numpy_dtype = np.float32
        else:
            raise TypeError("Only fp16 and fp32 are supported")
        super().__init__(0, 0, 0, 0, data_type)
        self.output_shape = None
        self.output_elements = 0
        self.workspace_bytes = 0
        self.latency = None
        self.latency_on_gpu = None

    def __call__(self, left: Tensor, right: Tensor) -> Tensor:
        """Infer shape and logical costs without allocating tensor data."""
        if not isinstance(left, Tensor) or not isinstance(right, Tensor):
            raise TypeError("Both inputs must be Tensor objects")
        if left.data_type is not self.data_type or right.data_type is not self.data_type:
            raise TypeError("Both input types must match the operator data type")
        # Validate each side before comparing. Python considers True, 1 and 1.0 equal.
        shape = _shape(left)
        if shape != _shape(right):
            raise ValueError("Input shapes must match exactly, broadcasting is unsupported")

        output = Tensor(shape.copy(), self.data_type)
        self.output_shape = shape
        self.output_elements = output.size
        self.flop_count = output.size * self.flops_per_element
        self.store_count = output.size * self.data_type.word_size
        self.load_count = 2 * self.store_count
        self.io_count = self.load_count + self.store_count
        # Two distinct inputs and one output are live together.
        self.peak_memory_usage = self.io_count + self.workspace_bytes
        return output

    @property
    def logical_read_bytes(self) -> int:
        return self.load_count

    @property
    def logical_write_bytes(self) -> int:
        return self.store_count

    def reference(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Evaluate a NumPy reference without changing simulation statistics."""
        if not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray):
            raise TypeError("Both inputs must be NumPy arrays")
        if np.ma.isMaskedArray(left) or np.ma.isMaskedArray(right):
            raise TypeError("Masked arrays are unsupported")
        if left.dtype != self._numpy_dtype or right.dtype != self._numpy_dtype:
            raise TypeError("Both array types must match the operator data type")
        if left.shape != right.shape:
            raise ValueError("Input shapes must match exactly, broadcasting is unsupported")
        if not left.flags.c_contiguous or not right.flags.c_contiguous:
            raise ValueError("Both inputs must be C-contiguous")
        output = np.empty_like(left)
        self._compute(left, right, output)
        return output

    @abstractmethod
    def _compute(self, left: np.ndarray, right: np.ndarray, output: np.ndarray) -> None:
        """Write the elementwise result into output, leaving both inputs unchanged."""
