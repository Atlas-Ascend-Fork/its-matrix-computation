# Copyright (c) 2026 Southeast University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from math import prod
from numbers import Integral
from operator import index
from typing import List


def normalize_dimension(value):
    """Widen fixed-width integer scalars before arithmetic, without coercing bool or float."""
    if not isinstance(value, int) and isinstance(value, Integral):
        # NumPy also registers time intervals as Integral, but they cannot index an axis.
        return index(value)
    return value


def dimension_property(legacy_name):
    """Normalize an axis on assignment and keep its existing public storage name."""
    def read(instance):
        return getattr(instance, legacy_name)

    def write(instance, value):
        setattr(instance, legacy_name, normalize_dimension(value))

    return property(read, write)


def size_of_list(list: List):
    return prod(map(normalize_dimension, list))


def size(value):
    if isinstance(value, (list, tuple)):
        return size_of_list(value)
    else:
        return value.size

def closest_factors(n):
    x = int(n**0.5)
    while x >= 1:
        if n % x == 0:
            return x, n // x
        x -= 1
    return 0,0


class DataType:
    def __init__(self, name: str, word_size: int) -> None:
        self.name = name
        self.word_size:int = word_size

data_type_dict = {"int8": DataType("int8", 1), "fp16": DataType("fp16", 2), "fp32": DataType("fp32", 4)}

class Tensor:
    def __init__(
        self, shape: List, data_type=data_type_dict["fp16"]
    ) -> None:
        if isinstance(shape, (list, tuple)):
            # Operators also use individual axes, not just the element count.
            dims = map(normalize_dimension, shape)
            self.shape = tuple(dims) if isinstance(shape, tuple) else list(dims)
            self.size = prod(self.shape)
        else:
            self.shape = shape
            self.size = size(shape)
        self.data_type = data_type
        
