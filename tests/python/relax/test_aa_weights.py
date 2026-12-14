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

import numpy as np
import pytest
import torch

import tvm_tirx
from tvm import relax
from tvm.relax.frontend.torch.exported_program_translator import (
    ExportedProgramImporter,
    _compute_aa_weights,
)


@pytest.mark.parametrize(
    "input_size, output_size",
    [
        (32, 16),
        (32, 8),
        (32, 32),
        (16, 32),
        (48, 12),
    ],
)
def test_aa_weights_indices_in_bounds(input_size, output_size):
    indices, weights, valid_taps = _compute_aa_weights(input_size, output_size)

    assert np.all(indices >= 0)
    assert np.all(indices < input_size)
    assert np.all(weights >= 0)
    assert np.all(np.isfinite(weights))
    assert np.all(indices[~valid_taps] == 0)
    assert np.all(weights[~valid_taps] == 0)

    np.testing.assert_allclose(
        weights.sum(axis=1),
        np.ones(output_size),
        rtol=1e-6,
        atol=1e-6,
    )


def test_aa_weights():
    # 32 -> 16: 2x downsampling
    indices, weights, _ = _compute_aa_weights(32, 16)

    np.testing.assert_allclose(
        weights[5],
        [0.125, 0.375, 0.375, 0.125, 0.0],
    )
    np.testing.assert_array_equal(
        indices[5],
        [9, 10, 11, 12, 0],
    )

    # The first output uses a truncated kernel at the input boundary.
    np.testing.assert_allclose(
        weights[0],
        [3.0 / 7.0, 3.0 / 7.0, 1.0 / 7.0, 0.0, 0.0],
    )
    np.testing.assert_array_equal(indices[0], [0, 1, 2, 0, 0])

    np.testing.assert_allclose(weights.sum(axis=1), np.ones(16))
    assert np.all((indices >= 0) & (indices < 32))
    assert np.all(weights >= 0)
    assert np.all(np.isfinite(weights))

    # 32 -> 8: 4x downsampling
    indices, weights, _ = _compute_aa_weights(32, 8)

    np.testing.assert_allclose(weights.sum(axis=1), np.ones(8))
    assert np.all((indices >= 0) & (indices < 32))
    assert np.all(weights >= 0)
    assert np.all(np.isfinite(weights))

    # Upsampling: 8 -> 16
    indices, weights, _ = _compute_aa_weights(8, 16)

    np.testing.assert_allclose(weights.sum(axis=1), np.ones(16))
    assert np.all((indices >= 0) & (indices < 8))
    assert np.all(weights >= 0)
    assert np.all(np.isfinite(weights))


class _AAWeightsTestImporter(ExportedProgramImporter):
    """Minimal importer wrapper for testing AA weight application."""

    def upsample_bilinear2d_aa(self, x, size):
        return self._upsample_bilinear2d_aa_impl(
            x,
            size=size,
            align_corners=False,
        )


def _run_apply_aa_weights(
    input_data,
    indices,
    weights,
    valid_taps,
    axis,
):
    importer = _AAWeightsTestImporter.__new__(_AAWeightsTestImporter)
    importer.block_builder = relax.BlockBuilder()
    x_type = relax.TensorType(list(input_data.shape), dtype="float32")
    x = relax.Var("x", x_type)

    with importer.block_builder.function("main", [x]):
        output = importer._apply_aa_weights(x, indices, weights, valid_taps, axis)
        importer.block_builder.emit_func_output(output)

    mod = importer.block_builder.get()

    ex = relax.build(mod, target="llvm")
    vm = relax.VirtualMachine(ex, tvm_tirx.cpu())
    tvm_input = tvm_tirx.runtime.tensor(input_data)
    output = vm["main"](tvm_input)

    return output.numpy()


def _run_upsample_bilinear2d_aa(input_data, size):
    importer = _AAWeightsTestImporter.__new__(_AAWeightsTestImporter)
    importer.block_builder = relax.BlockBuilder()

    x_type = relax.TensorType(list(input_data.shape), dtype="float32")
    x = relax.Var("x", x_type)

    with importer.block_builder.function("main", [x]):
        output = importer.upsample_bilinear2d_aa(x, size)
        importer.block_builder.emit_func_output(output)

    mod = importer.block_builder.get()
    ex = relax.build(mod, target="llvm")
    vm = relax.VirtualMachine(ex, tvm_tirx.cpu())

    tvm_input = tvm_tirx.runtime.tensor(input_data)
    output = vm["main"](tvm_input)

    return output.numpy()


def test_apply_aa_weights_horizontal():
    # Input: [1, 1, 1, 32]
    input_data = np.zeros((1, 1, 1, 32), dtype="float32")
    input_data[0, 0, 0, 12] = 1.0

    indices, weights, valid_taps = _compute_aa_weights(32, 16)

    output = _run_apply_aa_weights(
        input_data,
        indices,
        weights,
        valid_taps,
        axis=3,
    )

    assert output.shape == (1, 1, 1, 16)

    # Input index 12 contributes 0.125 to output index 5.
    np.testing.assert_allclose(
        output[0, 0, 0, 5],
        0.125,
        rtol=1e-5,
        atol=1e-6,
    )


def test_apply_aa_weights_vertical():
    # Input: [1, 1, 32, 1]
    input_data = np.zeros((1, 1, 32, 1), dtype="float32")
    input_data[0, 0, 12, 0] = 1.0

    indices, weights, valid_taps = _compute_aa_weights(32, 16)

    output = _run_apply_aa_weights(
        input_data,
        indices,
        weights,
        valid_taps,
        axis=2,
    )

    assert output.shape == (1, 1, 16, 1)

    # Input index 12 contributes 0.125 to output index 5.
    np.testing.assert_allclose(
        output[0, 0, 5, 0],
        0.125,
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "neg_inf"])
@pytest.mark.parametrize(
    "axis,input_size,output_size,position", [(3, 8, 4, 0), (2, 8, 4, 7), (3, 9, 3, 4)]
)
def test_apply_aa_weights_nonfinite(value, axis, input_size, output_size, position):
    shape = [1, 1, 1, 1]
    shape[axis] = input_size
    if axis == 2:
        shape[3] = 2
    data = np.ones(shape, dtype="float32")
    data[(0, 0, position, 0) if axis == 2 else (0, 0, 0, position)] = value
    size = shape[2:]
    size[axis - 2] = output_size

    indices, weights, valid_taps = _compute_aa_weights(input_size, output_size)
    if input_size == 9:
        # This tap is inside the kernel's iteration range even though its weight is zero.
        assert np.any((indices[0] == position) & (weights[0] == 0) & valid_taps[0])
    actual = _run_apply_aa_weights(data, indices, weights, valid_taps, axis)
    expected = torch.nn.functional.interpolate(
        torch.from_numpy(data), size=size, mode="bilinear", align_corners=False, antialias=True
    ).numpy()

    assert actual.shape == expected.shape
    for classify in (np.isnan, np.isposinf, np.isneginf, np.isfinite):
        np.testing.assert_array_equal(classify(actual), classify(expected))
    finite = np.isfinite(expected)
    assert finite.any() and not finite.all()
    np.testing.assert_allclose(actual[finite], expected[finite], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "input_shape, output_size",
    [
        # Downsample both H and W
        ((1, 1, 32, 32), (16, 16)),
        ((1, 1, 32, 32), (8, 8)),
        # Downsample only H
        ((1, 1, 32, 32), (16, 32)),
        # Downsample only W
        ((1, 1, 32, 32), (32, 16)),
        # Upsample both H and W
        ((1, 1, 16, 16), (32, 32)),
        # Non-uniform downsampling
        ((1, 1, 32, 48), (16, 12)),
        # Identity and smallest output
        ((1, 1, 8, 7), (8, 7)),
        ((1, 1, 8, 7), (1, 1)),
        # A singleton output width with unchanged height
        ((1, 1, 8, 7), (8, 1)),
        # A singleton input height, unchanged by upsampling the width
        ((1, 1, 1, 7), (1, 9)),
    ],
)
def test_upsample_bilinear2d_aa(input_shape, output_size):
    rng = np.random.default_rng(42)

    input_data = rng.normal(size=input_shape).astype("float32")

    # TVM implementation
    tvm_output = _run_upsample_bilinear2d_aa(input_data, output_size)

    # PyTorch reference
    torch_input = torch.from_numpy(input_data)

    torch_output = torch.nn.functional.interpolate(
        torch_input,
        size=output_size,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    ).numpy()

    # Shape check
    expected_shape = (
        input_shape[0],
        input_shape[1],
        output_size[0],
        output_size[1],
    )

    assert tvm_output.shape == expected_shape
    if input_shape[2:] == output_size:
        np.testing.assert_array_equal(tvm_output, input_data)

    # Numerical comparison
    np.testing.assert_allclose(
        tvm_output,
        torch_output,
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "input_shape, output_size",
    [
        ((1, 1, 31, 23), (11, 36)),  # H down, W up
        ((1, 1, 19, 37), (32, 13)),  # H up, W down
    ],
)
def test_upsample_bilinear2d_aa_mixed_scaling(input_shape, output_size):
    input_data = np.zeros(input_shape, dtype="float32")
    # An edge-adjacent impulse exercises both the boundary kernel and axis order.
    input_data[0, 0, 1, -2] = 1.0

    tvm_output = _run_upsample_bilinear2d_aa(input_data, output_size)
    torch_output = torch.nn.functional.interpolate(
        torch.from_numpy(input_data),
        size=output_size,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    ).numpy()

    np.testing.assert_allclose(tvm_output, torch_output, rtol=1e-5, atol=1e-6)
