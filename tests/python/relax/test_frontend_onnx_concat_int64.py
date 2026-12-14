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
"""Distinguish INT64 tensor concatenation from symbolic shape construction."""

import numpy as np
import pytest

pytest.importorskip("onnx")

import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

import tvm
import tvm_tirx
from tvm import relax
from tvm.relax.frontend.onnx import from_onnx


def verify_model(model, feeds, keep_params):
    onnx.checker.check_model(model, full_check=True)
    expected = ReferenceEvaluator(model).run(None, feeds)
    mod, params = relax.frontend.detach_params(from_onnx(model, keep_params_in_input=keep_params))
    mod = relax.transform.LegalizeOps()(mod)
    vm = relax.VirtualMachine(tvm.compile(mod, target="llvm"), tvm_tirx.cpu())
    arguments = [tvm_tirx.runtime.tensor(value) for value in feeds.values()]
    weights = list(params.get("main", []))
    actual = vm["main"](*arguments, *weights)
    actual = [actual] if len(expected) == 1 else list(actual)
    for result, reference in zip(actual, expected):
        result = result.numpy()
        assert result.dtype == reference.dtype
        assert result.shape == reference.shape
        np.testing.assert_array_equal(result, reference)
    return vm, arguments, weights, expected


@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize(
    "source, keep_params",
    [
        ("constant", False),
        ("constant", True),
        ("initializer", False),
        ("runtime", False),
        ("runtime", True),
        ("runtime_initializer", False),
        ("runtime_initializer", True),
    ],
)
def test_concat_int64_tensor_data(source, axis, keep_params):
    nodes = []
    initializers = []
    inputs = [helper.make_tensor_value_info("x", TensorProto.INT64, [2])]
    feeds = {"x": np.array([10, 20], dtype="int64")}
    for name, value in [("a", [1]), ("b", [2])]:
        tensor = numpy_helper.from_array(np.array(value, dtype="int64"), name)
        if source == "initializer" or (source == "runtime_initializer" and name == "b"):
            initializers.append(tensor)
        elif source in ["runtime", "runtime_initializer"] and name == "a":
            inputs.append(helper.make_tensor_value_info(name, TensorProto.INT64, [1]))
            feeds[name] = np.array(value, dtype="int64")
        else:
            nodes.append(helper.make_node("Constant", [], [name], value=tensor))
    nodes.extend(
        [
            helper.make_node("Concat", ["a", "b"], ["concatenated"], axis=axis),
            helper.make_node("Add", ["concatenated", "x"], ["output"], name="add_data"),
        ]
    )
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "concat_int64_data",
            inputs,
            [
                helper.make_tensor_value_info(name, TensorProto.INT64, [2])
                for name in ["concatenated", "output"]
            ],
            initializers,
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=8,
    )
    vm, arguments, weights, expected = verify_model(model, feeds, keep_params)
    if source == "runtime_initializer" and keep_params:
        assert len(weights) == 1
        # Initializers retained as inputs must remain replaceable at execution time.
        updated = [tvm_tirx.runtime.tensor(weight.numpy() + 4) for weight in weights]
        actual = vm["main"](*arguments, *updated)
        for result, reference in zip(actual, expected):
            np.testing.assert_array_equal(result.numpy(), reference + np.array([0, 4]))


@pytest.mark.parametrize("keep_params", [False, True])
@pytest.mark.parametrize("source", ["constant", "initializer"])
@pytest.mark.parametrize("symbolic", [False, True])
def test_concat_int64_reshape_shape(source, keep_params, symbolic):
    if symbolic:
        nodes = [helper.make_node("Shape", ["x"], ["shape"], start=0, end=1)]
    else:
        nodes = [
            helper.make_node(
                "Constant",
                [],
                ["shape"],
                value=numpy_helper.from_array(np.array([2], dtype="int64")),
            )
        ]
    twelve = numpy_helper.from_array(np.array([12], dtype="int64"), "twelve")
    initializers = []
    if source == "constant":
        nodes.append(helper.make_node("Constant", [], ["twelve"], value=twelve))
    else:
        initializers.append(twelve)
    nodes.extend(
        [
            helper.make_node("Concat", ["shape", "twelve"], ["new_shape"], axis=0),
            helper.make_node("Reshape", ["x", "new_shape"], ["output"]),
        ]
    )
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "concat_symbolic_shape",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 3, 4])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["N", 12])],
            initializers,
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=8,
    )
    data = np.arange(24, dtype="float32").reshape(2, 3, 4)
    verify_model(model, {"x": data}, keep_params)
