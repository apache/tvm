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
"""GridSample must retain the image dtype for independently typed coordinates."""

import numpy as np
import pytest

pytest.importorskip("onnx")

import onnx

import tvm
import tvm_tirx
from tvm import relax
from tvm.relax.frontend.onnx import from_onnx


@pytest.mark.parametrize("constant", [False, True])
@pytest.mark.parametrize(
    "data_dtype, grid_dtype",
    [("float32", "float64"), ("float64", "float32"), ("float32", "float32")],
)
@pytest.mark.parametrize(
    "mode, ndim", [("linear", 2), ("cubic", 2), ("nearest", 2), ("linear", 3), ("nearest", 3)]
)
def test_grid_sample_output_dtype(constant, data_dtype, grid_dtype, mode, ndim):
    data = np.arange(1, 2**ndim + 1, dtype=data_dtype).reshape((1, 1) + (2,) * ndim)
    grid = np.zeros((1,) + (1,) * ndim + (ndim,), dtype=grid_dtype)
    precise_nearest = mode == "nearest" and grid_dtype == "float64"
    if precise_nearest:
        # Float32 coordinate arithmetic would round (1 + 1e-8) / 2 to
        # exactly 0.5, selecting the other pixel under round-to-even.
        grid[..., 0] = 1e-8
    output_shape = (1, 1) + (1,) * ndim
    offset = np.zeros(output_shape, dtype=data_dtype)
    feeds = {"offset": offset} if constant else {"data": data, "grid": grid, "offset": offset}
    input_infos = [
        onnx.helper.make_tensor_value_info(
            name, onnx.helper.np_dtype_to_tensor_dtype(value.dtype), list(value.shape)
        )
        for name, value in feeds.items()
    ]
    initializers = (
        [onnx.numpy_helper.from_array(data, "data"), onnx.numpy_helper.from_array(grid, "grid")]
        if constant
        else []
    )
    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            [
                onnx.helper.make_node(
                    "GridSample",
                    ["data", "grid"],
                    ["sample"],
                    mode=mode,
                    padding_mode="reflection",
                    align_corners=1,
                ),
                onnx.helper.make_node("Add", ["sample", "offset"], ["output"]),
            ],
            "grid_sample_dtype",
            input_infos,
            [
                onnx.helper.make_tensor_value_info(
                    "output", onnx.helper.np_dtype_to_tensor_dtype(data.dtype), list(output_shape)
                )
            ],
            initializers,
        ),
        opset_imports=[onnx.helper.make_opsetid("", 20)],
        ir_version=8,
    )
    onnx.checker.check_model(model, full_check=True)
    mod = from_onnx(model, keep_params_in_input=False)
    if constant:
        mod = relax.transform.FoldConstant()(mod)
    mod = relax.transform.DecomposeOpsForInference()(mod)
    mod = relax.transform.LegalizeOps()(mod)
    vm = relax.VirtualMachine(tvm.compile(mod, target="llvm"), tvm_tirx.cpu())
    actual = vm["main"](*[tvm_tirx.runtime.tensor(value) for value in feeds.values()]).numpy()

    # At the image center, linear/cubic interpolation of this affine field
    # gives its mean. Nearest also checks the side of the round-to-even boundary.
    nearest_value = 2 if precise_nearest else 1
    expected = np.full(
        output_shape, nearest_value if mode == "nearest" else data.mean(), dtype=data_dtype
    )
    assert actual.dtype == data.dtype
    assert actual.shape == output_shape
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
