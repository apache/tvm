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
"""Resize sizes scoped to spatial axes."""

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

import onnx
import onnxruntime

import tvm
import tvm_tirx
from tvm import relax
from tvm.relax.frontend.onnx import from_onnx


def make_resize(axes, sizes, mode="nearest", dynamic=False):
    attributes = {} if axes is None else {"axes": axes}
    output_shape = [1, 1, 2, 3]
    if axes is None:
        output_shape = list(sizes)
    else:
        for axis, size in zip(axes, sizes):
            output_shape[axis] = size
    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            [
                onnx.helper.make_node(
                    "Resize",
                    ["data", "", "", "sizes"],
                    ["output"],
                    mode=mode,
                    coordinate_transformation_mode="asymmetric",
                    nearest_mode="floor",
                    **attributes,
                )
            ],
            "resize_axes",
            [
                onnx.helper.make_tensor_value_info(
                    "data", onnx.TensorProto.FLOAT, ["N" if dynamic else 1, 1, 2, 3]
                )
            ],
            [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, output_shape)],
            [onnx.numpy_helper.from_array(np.array(sizes, dtype="int64"), "sizes")],
        ),
        opset_imports=[onnx.helper.make_opsetid("", 18)],
        ir_version=8,
    )
    return model


def verify_resize(model, feeds, reference_model=None):
    onnx.checker.check_model(model, full_check=True)
    reference_model = model if reference_model is None else reference_model
    reference_inputs = {info.name for info in reference_model.graph.input}
    expected = onnxruntime.InferenceSession(
        reference_model.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {name: value for name, value in feeds.items() if name in reference_inputs})[0]

    mod = from_onnx(model, keep_params_in_input=False)
    mod = relax.transform.LegalizeOps()(mod)
    vm = relax.VirtualMachine(tvm.compile(mod, target="llvm"), tvm_tirx.cpu())
    actual = vm["main"](*[tvm_tirx.runtime.tensor(value) for value in feeds.values()]).numpy()
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("mode", ["nearest", "linear"])
@pytest.mark.parametrize(
    "axes, sizes",
    [
        (None, [1, 1, 4, 6]),
        ([2, 3], [4, 6]),
        ([3, 2], [6, 4]),
        ([-2, -1], [4, 6]),
        ([3], [6]),
        ([2], [4]),
    ],
)
def test_resize_axes_sizes(axes, sizes, mode, dynamic):
    model = make_resize(axes, sizes, mode, dynamic)
    data = (np.arange(6, dtype="float32") + 1).reshape(1, 1, 2, 3)
    reference_model = None
    if axes is not None and any(axis < 0 for axis in axes):
        # Older ORT versions reject negative axes. Use equivalent full-rank sizes.
        full_sizes = list(data.shape)
        for axis, size in zip(axes, sizes):
            full_sizes[axis] = size
        reference_model = make_resize(None, full_sizes, mode, dynamic)
    verify_resize(model, {"data": data}, reference_model)


@pytest.mark.parametrize("mode", ["nearest", "linear"])
@pytest.mark.parametrize("axes, sizes", [([2, 3], [4, 6]), ([3], [6])])
def test_resize_axes_shape_expr_sizes(mode, axes, sizes):
    model = make_resize(axes, sizes, mode)
    del model.graph.initializer[:]
    model.graph.input.append(
        onnx.helper.make_tensor_value_info("shape_source", onnx.TensorProto.FLOAT, sizes)
    )
    model.graph.node.insert(0, onnx.helper.make_node("Shape", ["shape_source"], ["sizes"]))
    feeds = {
        "data": (np.arange(6, dtype="float32") + 1).reshape(1, 1, 2, 3),
        "shape_source": np.zeros(sizes, dtype="float32"),
    }
    verify_resize(model, feeds)


@pytest.mark.parametrize(
    "axes, error, message",
    [
        ([2], ValueError, "same length"),
        ([2, 2], ValueError, "unique"),
        ([2, 4], ValueError, "input rank"),
        ([1, 3], NotImplementedError, "spatial axes"),
    ],
)
def test_resize_axes_invalid_or_unsupported(axes, error, message):
    model = make_resize([2, 3], [4, 6])
    axis_attr = next(attr for attr in model.graph.node[0].attribute if attr.name == "axes")
    axis_attr.ints[:] = axes
    with pytest.raises(error, match=message):
        from_onnx(model, keep_params_in_input=False)


def test_resize_axes_scoped_roi_unsupported():
    model = make_resize([2, 3], [4, 6])
    coord_attr = next(
        attr
        for attr in model.graph.node[0].attribute
        if attr.name == "coordinate_transformation_mode"
    )
    coord_attr.s = b"tf_crop_and_resize"
    with pytest.raises(NotImplementedError, match="axes-scoped ROI"):
        from_onnx(model, keep_params_in_input=False)
