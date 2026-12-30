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

"""Numerical regressions for TOPI Winograd convolution."""

import numpy as np
import pytest

import tvm_tirx
import tvm_tirx.runtime
import tvm_tirx.testing
from tvm import te
from tvm.topi.nn.conv2d import _conv2d_winograd_nchw_impl, _conv2d_winograd_nhwc_impl


@pytest.mark.skipif(not tvm_tirx.runtime.enabled("llvm"), reason="LLVM is not enabled")
@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_winograd_float16_tile8(layout):
    data = np.zeros((2, 1, 10, 10), dtype="float16")
    weight = np.zeros((1, 1, 3, 3), dtype="float16")
    weight[0, 0, 2, 2] = 0.125
    # The first impulse exposes underflow in the transformed weight.
    # The second can overflow the data transform even with a small result.
    data[0, 0, 8, 8] = 1
    data[1, 0, 4, 4] = 1024
    expected = data[:, :, 2:, 2:] * weight[0, 0, 2, 2]
    conv = _conv2d_winograd_nchw_impl
    if layout == "NHWC":
        data = data.transpose(0, 2, 3, 1)
        weight = weight.transpose(2, 3, 1, 0)
        expected = expected.transpose(0, 2, 3, 1)
        conv = _conv2d_winograd_nhwc_impl

    x = te.placeholder(data.shape, "float16")
    w = te.placeholder(weight.shape, "float16")
    y = conv(x, w, 1, 0, 1, "float16", tile_size=8)
    assert y.dtype == "float16"
    func = tvm_tirx.tirx.compile(te.create_function([x, w, y]), target="llvm")
    result = tvm_tirx.runtime.empty(expected.shape, "float16")
    func(tvm_tirx.runtime.tensor(data), tvm_tirx.runtime.tensor(weight), result)
    actual = result.numpy()
    tvm_tirx.testing.assert_allclose(actual[0], expected[0], atol=1e-6, rtol=0)
    tvm_tirx.testing.assert_allclose(actual[1], expected[1], atol=1e-3, rtol=0)


def test_winograd_float16_tile8_precomputed():
    x = te.placeholder((1, 1, 10, 10), "float16")
    packed = te.placeholder((10, 10, 1, 1), "float32")
    y = _conv2d_winograd_nchw_impl(x, packed, 1, 0, 1, "float16", 8, pre_computed=True)
    assert y.dtype == "float16"

    packed = te.placeholder((10, 10, 1, 1), "float16")
    with pytest.raises(ValueError, match="precomputed weights in float32"):
        _conv2d_winograd_nchw_impl(x, packed, 1, 0, 1, "float16", 8, pre_computed=True)


if __name__ == "__main__":
    tvm_tirx.testing.main()
