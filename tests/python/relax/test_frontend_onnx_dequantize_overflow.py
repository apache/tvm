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
"""ONNX floating dequantization must not saturate float16 overflow."""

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


@pytest.mark.parametrize("opset", [19, 21, 23])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("per_axis", [False, True])
@pytest.mark.parametrize("constant", [False, True])
def test_dequantize_linear_overflow(opset, dtype, per_axis, constant):
    data = np.array([[126, 127, 128, 129, 130]] * 2, dtype="uint8")
    scale = np.array([40000, 20000] if per_axis else 40000, dtype=dtype)
    zero_point = np.array([128, 128] if per_axis else 128, dtype="uint8")
    initializers = [
        onnx.numpy_helper.from_array(scale, "scale"),
        onnx.numpy_helper.from_array(zero_point, "zero_point"),
    ]
    inputs = [onnx.helper.make_tensor_value_info("data", onnx.TensorProto.UINT8, [2, 5])]
    if constant:
        initializers.append(onnx.numpy_helper.from_array(data, "data"))
        inputs = []
    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            [
                onnx.helper.make_node(
                    "DequantizeLinear", ["data", "scale", "zero_point"], ["output"], axis=0
                )
            ],
            "dequantize_overflow",
            inputs,
            [
                onnx.helper.make_tensor_value_info(
                    "output", onnx.helper.np_dtype_to_tensor_dtype(scale.dtype), [2, 5]
                )
            ],
            initializers,
        ),
        opset_imports=[onnx.helper.make_opsetid("", opset)],
        ir_version=8,
    )
    onnx.checker.check_model(model, full_check=True)
    feeds = {} if constant else {"data": data}
    expected = onnxruntime.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, feeds)[0]
    with np.errstate(over="ignore"):
        multiplier = scale.astype("float32").reshape(2, 1) if per_axis else scale.astype("float32")
        reference = ((data.astype("float32") - 128) * multiplier).astype(dtype)
    np.testing.assert_array_equal(expected, reference)

    mod = from_onnx(model, keep_params_in_input=False)
    if constant:
        mod = relax.transform.FoldConstant()(mod)
    mod = relax.transform.LegalizeOps()(mod)
    vm = relax.VirtualMachine(tvm.compile(mod, target="llvm"), tvm_tirx.cpu())
    actual = vm["main"](*[tvm_tirx.runtime.tensor(value) for value in feeds.values()]).numpy()

    assert actual.dtype == reference.dtype
    assert actual.shape == reference.shape
    np.testing.assert_array_equal(np.isposinf(actual), np.isposinf(reference))
    np.testing.assert_array_equal(np.isneginf(actual), np.isneginf(reference))
    np.testing.assert_array_equal(actual, reference)
