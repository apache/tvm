# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Accuracy and shape of long TOPI sums through the Relax LLVM VM."""

import numpy as np
import pytest

import tvm_tirx
from tvm import relax
from tvm.relax import script as R
from tvm_tirx.testing import env

pytestmark = pytest.mark.skipif(not env.has_llvm(), reason="LLVM is required")


def _reduce(data, axis, keepdims=False, op=R.sum):
    shape, dtype = data.shape, str(data.dtype)

    @tvm_tirx.script.ir_module
    class Module:
        @R.function
        def main(x: R.Tensor(shape, dtype)):
            return op(x, axis=axis, keepdims=keepdims)

    vm = relax.VirtualMachine(relax.build(Module, target="llvm"), tvm_tirx.cpu())
    result = vm["main"](tvm_tirx.runtime.tensor(data)).numpy()
    assert result.dtype == data.dtype
    return result


def _check_sum(data, axis, keepdims=False):
    result = _reduce(data, axis, keepdims)
    expected = data.sum(axis=axis, keepdims=keepdims, dtype="float64").astype(data.dtype)
    assert result.shape == expected.shape
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("n", [2**21, 3_000_000, 2**22, 2**22 + 3, 2**24])
@pytest.mark.parametrize("keepdims", [False, True])
def test_long_sum(n, keepdims):
    # Above 2**24, adding 5 to a running float32 total can advance it by only 4.
    _check_sum(np.full(n, 5, dtype="float32"), 0, keepdims)


@pytest.mark.parametrize("axis", [0, 1])
def test_long_axis(axis):
    data = np.full((2, 2**22), 5, dtype="float32")
    data[1] *= -1
    _check_sum(data if axis == 1 else data.T.copy(), axis, keepdims=True)


def test_multiple_axes():
    # No individual extent is long, but each output sums 2**22 values.
    data = np.full((2048, 2, 2048), 5, dtype="float32")
    data[:, 1, :] *= -1
    _check_sum(data, (0, -1), keepdims=True)
    _check_sum(data[:, 0, :].copy(), None)


def test_uneven_blocks():
    # Distinct values expose any omitted or double-counted elements at block boundaries.
    data = np.random.default_rng(0).integers(-9, 10, size=(257, 3, 257)).astype("float32")
    _check_sum(data, (0, 2))


@pytest.mark.parametrize("last", [1, -(2**24)])
def test_small_terms_and_cancellation(last):
    data = np.ones(2**20 + 1, dtype="float32")
    data[0], data[-1] = 2**24, last
    _check_sum(data, 0)


def test_small_and_empty_reductions():
    data = np.array([2**24, 1, -(2**24)], dtype="float32")
    np.testing.assert_array_equal(_reduce(data, 0), np.add.accumulate(data)[-1])
    _check_sum(data, ())
    _check_sum(np.empty((2, 0, 3), dtype="float32"), 1)


@pytest.mark.parametrize("dtype", ["float16", "float64", "int32"])
def test_other_sum_dtypes(dtype):
    data = np.zeros(2**17, dtype=dtype)
    data[0], data[-1] = 7, -3
    _check_sum(data, 0)


@pytest.mark.parametrize("op, expected", [(R.min, -3), (R.max, 7), (R.prod, -21)])
def test_other_reductions(op, expected):
    data = np.ones(2**17, dtype="float32")
    data[0], data[-1] = 7, -3
    np.testing.assert_array_equal(_reduce(data, 0, op=op), expected)
