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

"""Image resize computation and generated index expressions."""

import numpy as np
import pytest
import tvm_ffi

import tvm_tirx
import tvm_tirx.testing
from tvm import te, topi
from tvm_tirx import tirx


def _nearest(data, size, rounding_method, mode="asymmetric"):
    return topi.image.resize2d(
        data,
        (0.0, 0.0, 1.0, 1.0),
        size,
        method="nearest_neighbor",
        coordinate_transformation_mode=mode,
        rounding_method=rounding_method,
    )


@pytest.mark.skipif(not tvm_tirx.runtime.enabled("llvm"), reason="LLVM is not enabled")
@pytest.mark.parametrize(
    "rounding_method, round_index",
    [
        ("", np.floor),
        ("floor", np.floor),
        ("ceil", np.ceil),
        ("round", np.rint),
        ("round_prefer_floor", lambda x: np.ceil(x - 0.5)),
        ("round_prefer_ceil", lambda x: np.floor(x + 0.5)),
    ],
)
def test_resize2d_nearest_power_of_two(rounding_method, round_index):
    # Include even and odd ties, non-ties and the final clamped pixel on both axes.
    data = np.arange(12, dtype="float32").reshape(1, 1, 3, 4)
    x = te.placeholder(data.shape, "float32")
    y = _nearest(x, (6, 16), rounding_method)
    func = tirx.compile(te.create_function([x, y]), target="llvm")
    result = tvm_tirx.runtime.empty((1, 1, 6, 16), "float32")
    func(tvm_tirx.runtime.tensor(data), result)
    rows = np.minimum(round_index(np.arange(6) / 2).astype(int), 2)
    cols = np.minimum(round_index(np.arange(16) / 4).astype(int), 3)
    np.testing.assert_array_equal(result.numpy(), data[:, :, rows[:, None], cols])


@pytest.mark.parametrize(
    "rounding_method", ["round", "ceil", "round_prefer_floor", "round_prefer_ceil"]
)
def test_resize2d_nearest_mixed_scales(rounding_method):
    # The 4x axis can use integer division. On the 14x axis, float32(1/14) * 91
    # is slightly above 6.5, so rounding the exact ratio could change the sample.
    x = te.placeholder((1, 1, 3, 8), "float32")
    y = _nearest(x, (12, 112), rounding_method)
    row, col = y.op.body[0].args[-2:]
    row_nodes, col_nodes = [], []
    tvm_ffi.structural_walk(row, row_nodes.append)
    tvm_ffi.structural_walk(col, col_nodes.append)
    assert any(isinstance(node, tirx.Div | tirx.FloorDiv) for node in row_nodes)
    assert not any(isinstance(node, tvm_tirx.ir.FloatImm) for node in row_nodes)
    assert any(isinstance(node, tvm_tirx.ir.FloatImm) for node in col_nodes)


@pytest.mark.parametrize(
    "width, output_width, mode",
    [
        (4, 8, "half_pixel"),
        (4, 8, "pytorch_half_pixel"),
        (4, 8, "align_corners"),
        (4, 2, "asymmetric"),
        (te.var("w"), 8, "asymmetric"),
        (2, 2 * 131072, "asymmetric"),  # 1 / factor is smaller than the ceil epsilon.
    ],
)
def test_resize2d_nearest_ceil_fallback(width, output_width, mode):
    x = te.placeholder((1, 1, 3, width), "float32")
    y = _nearest(x, (6, output_width), "ceil", mode)
    nodes = []
    tvm_ffi.structural_walk(y.op.body[0].args[-1], nodes.append)
    assert any(isinstance(node, tvm_tirx.ir.Call) and node.op.name == "prim.ceil" for node in nodes)


if __name__ == "__main__":
    tvm_tirx.testing.main()
