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
"""Tests for the CUDA Thrust runtime."""

import ctypes
from pathlib import Path

import numpy as np
import pytest
import tvm_ffi
from tvm_ffi.libinfo import load_lib_ctypes

import tvm.libinfo
import tvm_tirx


def _load_thrust_runtime():
    """Load runtime extra so tvm.contrib.thrust.sort is registered."""
    try:
        ctypes.CDLL(tvm.libinfo.find_libtvm_runtime_extra(), mode=ctypes.RTLD_GLOBAL)
    except (OSError, RuntimeError):
        return False
    return True


def _load_cuda_runtime():
    """Load the CUDA runtime sidecar that registers device_api.cuda."""
    try:
        runtime_dir = Path(tvm_tirx.libinfo.find_libtvm_runtime()).resolve().parent
        load_lib_ctypes(
            package="tvm_tirx",
            target_name="tvm_runtime_cuda",
            extra_lib_paths=[runtime_dir],
            mode="RTLD_LOCAL",
        )
    except (OSError, FileNotFoundError, RuntimeError):
        return False
    return True


def _thrust_sort():
    if not _load_thrust_runtime():
        pytest.skip("thrust runtime is not available")
    cuda_ready = (
        _load_cuda_runtime() and tvm_tirx.runtime.enabled("cuda") and tvm_tirx.cuda(0).exist
    )
    if not cuda_ready:
        pytest.skip("cuda is not enabled")
    sort = tvm_ffi.get_global_func("tvm.contrib.thrust.sort", True)
    if sort is None:
        pytest.skip("thrust runtime is not available")
    return sort


def _cuda_runtime():
    loaded = None
    for name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12"):
        try:
            loaded = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if loaded is None:
        try:
            maps_file = open("/proc/self/maps", encoding="utf-8")
        except OSError:
            maps_file = None
        if maps_file is not None:
            with maps_file:
                for line in maps_file:
                    if "libcudart.so" not in line:
                        continue
                    loaded = ctypes.CDLL(line.split()[-1])
                    break
    if loaded is None:
        pytest.skip("libcudart is not available")
    cudart = loaded
    cudart.cudaStreamBeginCapture.argtypes = [ctypes.c_void_p, ctypes.c_int]
    cudart.cudaStreamBeginCapture.restype = ctypes.c_int
    cudart.cudaStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    cudart.cudaStreamEndCapture.restype = ctypes.c_int
    cudart.cudaGraphDestroy.argtypes = [ctypes.c_void_p]
    cudart.cudaGraphDestroy.restype = ctypes.c_int
    return cudart


def test_thrust_sort_segmented_values():
    """Segmented thrust sort matches numpy along the last axis."""
    sort = _thrust_sort()
    dev = tvm_tirx.cuda(0)
    np_data = np.array([[3.0, 1.0, 2.0], [9.0, 0.0, 4.0]], dtype="float32")
    data = tvm_tirx.runtime.tensor(np_data, dev)
    values = tvm_tirx.runtime.empty(np_data.shape, "float32", dev)
    indices = tvm_tirx.runtime.empty(np_data.shape, "int32", dev)
    sort(data, values, indices, True)
    dev.sync()
    np.testing.assert_allclose(values.numpy(), np.sort(np_data, axis=-1))
    np.testing.assert_array_equal(indices.numpy(), np.argsort(np_data, axis=-1).astype("int32"))


def test_thrust_segmented_sort_releases_gpu_memory():
    """Repeated segmented sorts without a workspace must reuse temporary GPU memory."""
    sort = _thrust_sort()
    dev = tvm_tirx.cuda(0)
    rows, cols = 2, 262144
    np_data = np.random.default_rng(0).random((rows, cols)).astype("float32")
    data = tvm_tirx.runtime.tensor(np_data, dev)
    values = tvm_tirx.runtime.empty(np_data.shape, "float32", dev)
    indices = tvm_tirx.runtime.empty(np_data.shape, "int32", dev)

    sort(data, values, indices, True)
    dev.sync()
    before = dev.available_global_memory
    repeats = 8
    for _ in range(repeats):
        sort(data, values, indices, True)
    dev.sync()
    leaked = before - dev.available_global_memory
    # Each call allocates 12 * rows * cols bytes (int64 order + int segment ids) and
    # must return them to the thrust pool. Eight unreclaimed calls are tens of MiB.
    assert leaked < 8 * 1024 * 1024


def test_thrust_sort_captures_on_tvm_stream():
    """thrust::sequence must run on TVM's stream so CUDA graph capture succeeds."""
    sort = _thrust_sort()
    dev = tvm_tirx.cuda(0)
    cudart = _cuda_runtime()
    workspace = tvm_tirx.runtime.empty((32 * 1024 * 1024,), "uint8", dev)

    def capture(shape):
        np_data = np.ones(shape, dtype="float32")
        data = tvm_tirx.runtime.tensor(np_data, dev)
        values = tvm_tirx.runtime.empty(shape, "float32", dev)
        indices = tvm_tirx.runtime.empty(shape, "int32", dev)
        stream = dev.create_raw_stream()
        dev.set_raw_stream(stream)
        handle = ctypes.c_void_p(int(stream))
        graph = ctypes.c_void_p()
        try:
            begin = cudart.cudaStreamBeginCapture(handle, 0)
            assert begin == 0, f"cudaStreamBeginCapture failed: {begin}"
            sort(data, values, indices, True, workspace)
            end = cudart.cudaStreamEndCapture(handle, ctypes.byref(graph))
            assert end == 0, f"cudaStreamEndCapture failed: {end}"
        finally:
            if graph.value:
                cudart.cudaGraphDestroy(graph)
            dev.set_raw_stream(0)
            dev.free_raw_stream(stream)

    capture((1024,))
    capture((2, 512))
