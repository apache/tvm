# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""SliceScatter operator"""

import tvm_tirx
from tvm import te, topi
from tvm_tirx.sym import Analyzer


def slice_scatter(input_tensor, src, start, end, step, axis):
    """Scatters a slice of src into input along the given axis (SSA form).

    Parameters
    ----------
    input_tensor : tvm.te.Tensor
        The input tensor to scatter into.

    src : tvm.te.Tensor
        The source tensor to scatter from.

    start : int or tvm_tirx.PrimExpr
        The starting index of the slice (inclusive).

    end : int or tvm_tirx.PrimExpr
        The ending index of the slice (exclusive).

    step : int or tvm_tirx.PrimExpr
        The step size of the slice (must be >= 1).

    axis : int
        The axis to scatter along.

    Returns
    -------
    output : tvm.te.Tensor
        The output tensor with the slice scattered.
    """
    ndim = len(input_tensor.shape)
    if len(src.shape) != ndim:
        raise ValueError(
            f"slice_scatter requires input_tensor and src to have the same rank, "
            f"but got {ndim} and {len(src.shape)}"
        )

    axis = int(axis)
    if axis < 0:
        axis += ndim
    if axis < 0 or axis >= ndim:
        raise ValueError(f"axis {axis} is out of bounds for tensor of rank {ndim}")

    dim_size = input_tensor.shape[axis]
    src_dim_size = src.shape[axis]
    analyzer = Analyzer()

    if analyzer.can_prove(step <= 0):
        raise ValueError(f"slice_scatter requires step >= 1, but got {step}")

    if analyzer.can_prove_equal(src_dim_size, 0) or analyzer.can_prove(end <= start):
        return topi.identity(input_tensor)

    if (
        analyzer.can_prove_equal(start, 0)
        and analyzer.can_prove_equal(end, dim_size)
        and analyzer.can_prove_equal(step, 1)
        and analyzer.can_prove_equal(src_dim_size, dim_size)
    ):
        return topi.identity(src)

    is_unit_step = analyzer.can_prove_equal(step, 1)
    expected_src_dim = tvm_tirx.tirx.floordiv(end - start + step - 1, step)
    needs_src_bound_check = not analyzer.can_prove(expected_src_dim <= src_dim_size)

    def _compute(*indices):
        idx = indices[axis]
        offset = idx - start
        in_range = tvm_tirx.tirx.all(idx >= start, idx < end)
        if is_unit_step:
            in_slice = in_range
            src_idx = offset
        else:
            in_slice = tvm_tirx.tirx.all(in_range, tvm_tirx.tirx.floormod(offset, step) == 0)
            src_idx = tvm_tirx.tirx.floordiv(offset, step)
        if needs_src_bound_check:
            in_slice = tvm_tirx.tirx.all(in_slice, src_idx < src_dim_size)
        src_indices = (*indices[:axis], src_idx, *indices[axis + 1 :])
        return tvm_tirx.tirx.if_then_else(in_slice, src[src_indices], input_tensor[indices])

    return te.compute(input_tensor.shape, _compute, name="T_slice_scatter", tag=topi.tag.INJECTIVE)
