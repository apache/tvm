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

from __future__ import annotations

import numpy as np
import pytest

import tvm_tirx
import tvm_tirx.testing
from tvm import relax
from tvm.relax import script as R
from tvm.testing import device_enabled
from tvm_tirx.ir import assert_structural_equal
from tvm_tirx.ir.transform import Sequential
from tvm_tirx.script import ir as I
from tvm_tirx.script import tirx as T


@pytest.mark.parametrize("target", ["llvm", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_inline_symbolic_call_tir(target):
    """Each call must specialize the explicit call_tir output type independently."""
    if not device_enabled(target):
        pytest.skip(f"{target} not enabled")

    n = T.dynamic("n", "int64")
    m = T.dynamic("m", "int64")
    rows = T.dynamic("n", "int64")

    @I.ir_module
    class Before:
        @R.function(private=True)
        def double(x: R.Tensor((n, m), "float32")) -> R.Tensor((n, m), "float32"):
            return x + x

        @R.function
        def main(x: R.Tensor((4, 8), "float32"), y: R.Tensor((rows, 16), "float32")):
            a = Before.double(x)
            b = Before.double(y)
            return a, b

    # Legalize first so the callee's shape is explicit in call_tir's type arguments.
    before = relax.transform.LegalizeOps()(Before)
    after = relax.transform.InlinePrivateFunctions()(before)
    relax.analysis.check_well_formed(after)
    assert not relax.analysis.free_symbolic_vars(after["main"])
    assert "double" not in after
    assert_structural_equal(after, Sequential([relax.transform.InlinePrivateFunctions()])(before))

    def run_and_check():
        dev = tvm_tirx.device_from_target(target)
        inputs = [
            np.arange(32, dtype="float32").reshape(4, 8),
            np.arange(48, dtype="float32").reshape(3, 16),
        ]
        args = [tvm_tirx.runtime.tensor(x, dev) for x in inputs]
        for mod in (before, after):
            vm = relax.VirtualMachine(relax.build(mod, target=target), dev)
            a, b = vm["main"](*args)
            np.testing.assert_array_equal(a.numpy(), inputs[0] * 2)
            np.testing.assert_array_equal(b.numpy(), inputs[1] * 2)

    if target == "cuda":
        tvm_tirx.testing.run_with_gpu_lock(run_and_check)
    else:
        run_and_check()


def test_inline_nested_tuple_and_primitive():
    """Bind an explicit scalar and dimensions inferred from nested tensor and shape fields."""
    n = T.dynamic("n", "int64")
    m = T.dynamic("m", "int64")
    p = T.dynamic("p", "int64")

    @I.ir_module
    class Before:
        @R.function(private=True)
        def dims(k: T.int64, t: R.Tuple(R.Tensor((n, 4)), R.Tuple(R.Shape([m])))):
            return R.shape([k, n, m])

        @R.function
        def main(x: R.Tensor((p, 4))):
            return Before.dims(T.int64(7), (x, (R.shape([p + 1]),)))

    after = relax.transform.InlinePrivateFunctions()(Before)
    relax.analysis.check_well_formed(after)
    assert "dims" not in after
    main = after["main"]
    assert not relax.analysis.free_symbolic_vars(main)
    result = relax.analysis.get_var2val(main)[main.body.body]
    assert_structural_equal(result, relax.ShapeExpr([7, p, p + 1]))


def test_inline_dataflow_scalar():
    """A scalar from a dataflow block can constrain a separate tensor argument."""
    p = T.dynamic("p", "int64")

    @I.ir_module
    class Before:
        @R.function(private=True)
        def dims(k: T.int64, x: R.Tensor((k, 4), "float32")):  # noqa: F821
            return R.shape([k + 1])

        @R.function
        def main(t: R.Tuple(T.int64, R.Tensor((p, 4), "float32"))):
            with R.dataflow():
                k = t[0]
                x = t[1]
                out = Before.dims(k, x)
                R.output(out)
            return out

    after = relax.transform.InlinePrivateFunctions()(Before)
    relax.analysis.check_well_formed(after)
    assert not relax.analysis.free_symbolic_vars(after["main"])
    assert "dims" not in after
    if not device_enabled("llvm"):
        pytest.skip("LLVM not enabled")
    vm = relax.VirtualMachine(relax.build(after, target="llvm"), tvm_tirx.cpu())
    x = tvm_tirx.runtime.tensor(np.zeros((5, 4), dtype="float32"))
    assert tuple(vm["main"]((5, x))) == (6,)
    with pytest.raises(RuntimeError, match="match_cast"):
        vm["main"]((7, x))


def test_inline_runtime_shape():
    """A later argument can define dimensions needed by an earlier argument."""
    n = T.dynamic("n", "int64")
    m = T.dynamic("m", "int64")

    @I.ir_module
    class Before:
        @R.function(private=True)
        def add(x: R.Tensor((n * m,), "float32"), y: R.Tensor((n, m), "float32")):
            return R.reshape(x, (n, m)) + y

        @R.function
        def main(x: R.Tensor(ndim=1, dtype="float32"), y: R.Tensor(ndim=2, dtype="float32")):
            return Before.add(x, y)

    after = relax.transform.InlinePrivateFunctions()(Before)
    relax.analysis.check_well_formed(after)
    assert not relax.analysis.free_symbolic_vars(after["main"])
    assert "add" not in after

    if not device_enabled("llvm"):
        pytest.skip("LLVM not enabled")
    vm = relax.VirtualMachine(relax.build(after, target="llvm"), tvm_tirx.cpu())
    x = np.arange(12, dtype="float32")
    y = tvm_tirx.runtime.tensor(np.ones((3, 4), dtype="float32"))
    out = vm["main"](tvm_tirx.runtime.tensor(x), y)
    np.testing.assert_array_equal(out.numpy(), x.reshape(3, 4) + 1)
    with pytest.raises(RuntimeError, match="match_cast"):
        vm["main"](tvm_tirx.runtime.tensor(x[:-1]), y)


if __name__ == "__main__":
    tvm_tirx.testing.main()
