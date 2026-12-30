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
"""Regression tests for target-dependent statistical operator legalization."""

import numpy as np
import pytest
import tvm_ffi

import tvm
import tvm_tirx
import tvm_tirx.testing
from tvm.relax import script as R
from tvm.testing import device_enabled
from tvm_tirx.script import ir as I
from tvm_tirx.support import nvcc


def _median_module(shape, dtype, axis, keepdims):
    @I.ir_module
    class Module:
        @R.function
        def main(x: R.Tensor(shape, dtype)):
            with R.dataflow():
                out = R.median(x, axis=axis, keepdims=keepdims)
                R.output(out)
            return out

    return Module


@pytest.mark.parametrize("axis", [None, -1])
def test_median_gpu_legalize(axis):
    """Check both result forms without requiring a GPU or CUDA toolkit."""
    target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_80"})
    mod = _median_module((2, 5), "float32", axis, False)
    mod = tvm.relax.transform.LegalizeOps(target=target)(mod)
    calls = []
    tvm_ffi.structural_walk(mod["median"].body, (tvm_tirx.ir.Call, calls.append))
    assert all(call.op != tvm_tirx.ir.Op.get("tirx.call_packed") for call in calls)


@pytest.mark.parametrize("shape, axis", [((8,), None), ((2, 5), -1)])
def test_median_nvptx_codegen(shape, axis):
    if (
        tvm_ffi.get_global_func("target.build.nvptx", allow_missing=True) is None
        or "nvptx64" not in tvm_tirx.codegen.llvm.get_targets()
    ):
        pytest.skip("NVPTX codegen is unavailable")
    try:
        nvcc.find_libdevice_path(80)
    except (OSError, RuntimeError):
        pytest.skip("NVPTX codegen requires CUDA libdevice")

    target = tvm_tirx.target.Target({"kind": "nvptx", "mcpu": "sm_80"})
    tvm.compile(_median_module(shape, "float32", axis, False), target=target)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "axis, keepdims, dtype, values",
    [
        (None, False, "float32", [7, 2, 4, 0, 5, 3, 1, 6]),
        (None, True, "float16", [[3, 1, 2], [6, 4, 8], [7, 9, 5]]),
        (0, True, "int32", [[1, 9], [5, 7], [4, 0], [2, 3]]),
        (-1, False, "float32", [[4, 1, 3, 1, 1], [np.nan] * 5, [3, -1, 7, 1, -2]]),
    ],
)
def test_median_cuda(axis, keepdims, dtype, values):
    if not device_enabled("cuda"):
        pytest.skip("CUDA is unavailable")

    data = np.array(values, dtype=dtype)
    mod = _median_module(data.shape, dtype, axis, keepdims)
    ex = tvm.compile(mod, target="cuda")

    def run_and_check():
        dev = tvm_tirx.cuda()
        vm = tvm.relax.VirtualMachine(ex, dev)
        result = vm["main"](tvm_tirx.runtime.tensor(data, dev))
        if axis is not None:
            result, indices = result
            order = np.argsort(data, axis=axis, kind="stable")
            mid = (data.shape[axis] - 1) // 2
            expected_indices = np.take(order, [mid] if keepdims else mid, axis=axis)
            assert indices.dtype == "int64"
            np.testing.assert_array_equal(indices.numpy(), expected_indices)

        expected = np.quantile(data, 0.5, axis=axis, method="lower", keepdims=keepdims)
        actual = result.numpy()
        assert actual.dtype == dtype
        assert actual.shape == expected.shape
        np.testing.assert_array_equal(actual, expected)

    tvm_tirx.testing.run_with_gpu_lock(run_and_check)


if __name__ == "__main__":
    tvm_tirx.testing.main()
