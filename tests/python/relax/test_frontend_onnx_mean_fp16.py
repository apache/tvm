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
"""Numerical regression tests for variadic ONNX Mean accumulation."""

import numpy as np
import pytest

pytest.importorskip("onnx")

import onnx
from onnx import TensorProto, helper, numpy_helper

import tvm
import tvm_tirx
from tvm import relax
from tvm.relax.frontend.onnx import from_onnx


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("input_kind", ["constant", "runtime", "mixed", "dynamic_slice"])
@pytest.mark.parametrize("broadcast", [False, True])
def test_onnx_mean_finite_output(dtype, input_kind, broadcast):
    vector = np.array([32752, 32768, -32752, -32768], dtype=dtype)
    values = [vector, vector]
    if broadcast:
        values.append(np.array([[32768], [-32768]], dtype=dtype))
    proto_dtype = TensorProto.FLOAT16 if dtype == "float16" else TensorProto.FLOAT
    nodes = []
    inputs = []
    feeds = {}
    mean_inputs = []
    for i, array in enumerate(values):
        name = f"x{i}"
        if input_kind == "constant" or (input_kind == "mixed" and i == 0):
            nodes.append(
                helper.make_node("Constant", [], [name], value=numpy_helper.from_array(array))
            )
        else:
            inputs.append(helper.make_tensor_value_info(name, proto_dtype, list(array.shape)))
            feeds[name] = array
        if input_kind == "dynamic_slice" and i == 0:
            # Runtime Slice bounds leave the result shape unknown to the importer.
            for bound, value in [("starts", 0), ("ends", array.size)]:
                inputs.append(helper.make_tensor_value_info(bound, TensorProto.INT64, [1]))
                feeds[bound] = np.array([value], dtype="int64")
            nodes.append(helper.make_node("Slice", [name, "starts", "ends"], ["slice"]))
            name = "slice"
        mean_inputs.append(name)

    # Reduce in float64 for a reference that cannot overflow on these inputs.
    expected = np.mean(np.stack(np.broadcast_arrays(*values)), axis=0, dtype="float64").astype(
        dtype
    )
    nodes.append(helper.make_node("Mean", mean_inputs, ["output"]))
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "mean_finite_output",
            inputs,
            [helper.make_tensor_value_info("output", proto_dtype, list(expected.shape))],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=8,
    )
    onnx.checker.check_model(model, full_check=True)

    mod = from_onnx(model, keep_params_in_input=False)
    if input_kind == "dynamic_slice":
        # The unknown-shape path uses pairwise addition instead of stack-and-reduce.
        arithmetic = []

        def collect(expr):
            if (
                isinstance(expr, relax.Call)
                and isinstance(expr.op, tvm_tirx.ir.Op)
                and expr.op.name in {"relax.add", "relax.divide"}
                and str(expr.ty.dtype) in {"float16", "float32"}
            ):
                arithmetic.append(expr)

        relax.analysis.post_order_visit(mod["main"].body, collect)
        assert [call.op.name for call in arithmetic] == ["relax.add"] * (len(values) - 1) + [
            "relax.divide"
        ]
        assert all(arg.ty.dtype == "float32" for call in arithmetic for arg in call.args)
        assert mod["main"].body.ty.dtype == dtype
        return

    mod = relax.transform.LegalizeOps()(mod)
    vm = relax.VirtualMachine(tvm.compile(mod, target="llvm"), tvm_tirx.cpu())
    arguments = [tvm_tirx.runtime.tensor(feeds[info.name]) for info in model.graph.input]
    actual = vm["main"](*arguments).numpy()
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0)
