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
"""Empty half-pixel Resize must not construct a zero-divisor coordinate."""

import numpy as np
import pytest

pytest.importorskip("onnx")

import onnx
import tvm_ffi

import tvm
import tvm_tirx
from tvm import relax, te, topi
from tvm.relax.frontend.onnx import from_onnx
from tvm.topi.image.resize import get_inx


def verify_output(mod, data, shape, dtype):
    vm = relax.VirtualMachine(tvm.compile(mod, target="llvm"), tvm_tirx.cpu())
    actual = vm["main"](tvm_tirx.runtime.tensor(data)).numpy()
    assert actual.shape == tuple(shape)
    assert actual.dtype == np.dtype(dtype)
    # Empty outputs have no values; constant-one inputs also check nonempty controls.
    np.testing.assert_array_equal(actual, np.ones(shape, dtype=dtype))


@pytest.mark.parametrize("spatial_shape", [(0, 2), (2, 0), (0, 0), (2, 2)])
@pytest.mark.parametrize("method", ["nearest", "linear"])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_resize_empty_half_pixel(spatial_shape, method, dtype):
    shape = [4, 2, *spatial_shape]
    scales = [1, 1, 0.7, 2.5]
    output_shape = [int(dim * scale) for dim, scale in zip(shape, scales)]
    tensor_type = onnx.TensorProto.FLOAT16 if dtype == "float16" else onnx.TensorProto.FLOAT
    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            [
                onnx.helper.make_node(
                    "Resize",
                    ["data", "roi", "scales"],
                    ["output"],
                    mode=method,
                    coordinate_transformation_mode="half_pixel",
                )
            ],
            "resize_empty_half_pixel",
            [onnx.helper.make_tensor_value_info("data", tensor_type, shape)],
            [onnx.helper.make_tensor_value_info("output", tensor_type, output_shape)],
            [
                onnx.numpy_helper.from_array(np.zeros(8, dtype="float32"), "roi"),
                onnx.numpy_helper.from_array(np.array(scales, dtype="float32"), "scales"),
            ],
        ),
        opset_imports=[onnx.helper.make_opsetid("", 11)],
        ir_version=8,
    )
    onnx.checker.check_model(model, full_check=True)
    mod = from_onnx(model, shape_dict={"data": shape}, keep_params_in_input=False)
    mod = relax.transform.LegalizeOps()(mod)
    verify_output(mod, np.ones(shape, dtype=dtype), output_shape, dtype)


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("out_dtype", [None, "float16"])
@pytest.mark.parametrize("layout", ["NCW", "NCHW", "NHWC", "NCDHW"])
def test_topi_resize_empty_half_pixel(layout, out_dtype, empty):
    extent = 0 if empty else 2
    target_extent = 0 if empty else 1
    if layout == "NCW":
        shape, size = [1, 2, extent], [target_extent]
        output_shape = [1, 2, target_extent]
        resize = topi.image.resize1d
    elif layout == "NCHW":
        shape, size = [1, 2, extent, 2], [target_extent, 5]
        output_shape = [1, 2, target_extent, 5]
        resize = topi.image.resize2d
    elif layout == "NHWC":
        shape, size = [1, extent, 2, 2], [target_extent, 5]
        output_shape = [1, target_extent, 5, 2]
        resize = topi.image.resize2d
    else:
        shape, size = [1, 2, extent, 2, 2], [target_extent, 1, 5]
        output_shape = [1, 2, target_extent, 1, 5]
        resize = topi.image.resize3d

    data = relax.Var("data", relax.TensorType(shape, "float32"))
    bb = relax.BlockBuilder()
    with bb.function("main", [data]):
        with bb.dataflow():
            output = bb.emit_output(
                bb.call_te(
                    resize,
                    data,
                    roi=[0.0] * len(size) + [1.0] * len(size),
                    size=size,
                    layout=layout,
                    method="linear",
                    coordinate_transformation_mode="half_pixel",
                    out_dtype=out_dtype,
                )
            )
        bb.emit_func_output(output)
    verify_output(bb.get(), np.ones(shape, dtype="float32"), output_shape, out_dtype or "float32")


@pytest.mark.parametrize("symbolic", [False, True])
def test_resize_nonempty_coordinate_unchanged(symbolic):
    x = tvm_tirx.tirx.Var("x", "int32")
    image_width = tvm_tirx.tirx.const(7, "int32")
    target_width = (
        tvm_tirx.tirx.Var("width", "int32") if symbolic else tvm_tirx.tirx.const(5, "int32")
    )
    actual = get_inx(x, image_width, target_width, "half_pixel")
    scale = te.div(image_width.astype("float"), target_width.astype("float"))
    expected = (x + 0.5) * scale - 0.5
    assert tvm_ffi.structural_equal(actual, expected)
