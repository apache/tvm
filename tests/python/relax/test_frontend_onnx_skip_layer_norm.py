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
"""Numerical regression tests for SkipLayerNormalization's residual output."""

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

import onnx
import onnxruntime as ort

import tvm
import tvm_tirx
from tvm import relax
from tvm.relax.frontend.onnx import from_onnx


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize(
    "node_outputs, selected_outputs",
    [
        (["output"], ["output"]),
        (["output", "mean", "std_dev"], ["output"]),
        (["output", "", "", "sum"], ["sum"]),
        (["output", "", "", "sum"], ["output", "sum"]),
    ],
)
def test_skip_layer_norm_residual_output(dynamic, node_outputs, selected_outputs):
    feeds = {
        "input": np.arange(24, dtype="float32").reshape(2, 3, 4) / 8,
        "skip": np.linspace(-1, 1, 24, dtype="float32").reshape(2, 3, 4),
        "gamma": np.array([0.5, 1.5, 2, 0.75], dtype="float32"),
        "beta": np.array([-0.5, 0.25, 1, -1], dtype="float32"),
        "bias": np.array([1, -2, 0.5, 3], dtype="float32"),
    }
    shape = ["batch", "sequence", 4] if dynamic else [2, 3, 4]
    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            [
                onnx.helper.make_node(
                    "SkipLayerNormalization",
                    list(feeds),
                    node_outputs,
                    domain="com.microsoft",
                    epsilon=1e-5,
                )
            ],
            "skip_layer_norm_residual",
            [
                onnx.helper.make_tensor_value_info(
                    name, onnx.TensorProto.FLOAT, shape if value.ndim == 3 else [4]
                )
                for name, value in feeds.items()
            ],
            [
                onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
                for name in selected_outputs
            ],
        ),
        opset_imports=[
            onnx.helper.make_opsetid("", 18),
            onnx.helper.make_opsetid("com.microsoft", 1),
        ],
        ir_version=8,
    )
    onnx.checker.check_model(model, full_check=True)
    expected = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, feeds)

    mod = from_onnx(model, keep_params_in_input=False)
    mod = relax.transform.DecomposeOpsForInference()(mod)
    mod = relax.transform.LegalizeOps()(mod)
    vm = relax.VirtualMachine(tvm.compile(mod, target="llvm"), tvm_tirx.cpu())
    actual = vm["main"](*[tvm_tirx.runtime.tensor(value) for value in feeds.values()])
    actual = [actual] if len(selected_outputs) == 1 else list(actual)

    assert len(actual) == len(expected)
    for name, result, reference in zip(selected_outputs, actual, expected):
        result = result.numpy()
        assert result.dtype == reference.dtype == np.dtype("float32")
        assert result.shape == reference.shape == (2, 3, 4)
        np.testing.assert_allclose(result, reference, rtol=1e-5, atol=1e-5)
        if name == "sum":
            np.testing.assert_allclose(
                result, feeds["input"] + feeds["skip"] + feeds["bias"], rtol=1e-6, atol=1e-6
            )
