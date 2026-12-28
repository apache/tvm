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
"""Unit tests for tvm.contrib.cudnn."""

import pytest

import tvm_tirx.testing
from tvm.contrib import cudnn


@pytest.mark.parametrize(
    "algo_type,expected_names",
    [
        (
            "fwd",
            [
                "CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM",
                "CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM",
                "CUDNN_CONVOLUTION_FWD_ALGO_GEMM",
                "CUDNN_CONVOLUTION_FWD_ALGO_DIRECT",
                "CUDNN_CONVOLUTION_FWD_ALGO_FFT",
                "CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING",
                "CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD",
                "CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED",
                "CUDNN_CONVOLUTION_FWD_ALGO_COUNT",
            ],
        ),
        (
            "bwd_filter",
            [
                "CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0",
                "CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1",
                "CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT",
                "CUDNN_CONVOLUTION_BWD_FILTER_ALGO_3",
                "CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD",
                "CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED",
                "CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING",
                "CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT",
            ],
        ),
        (
            "bwd_data",
            [
                "CUDNN_CONVOLUTION_BWD_DATA_ALGO_0",
                "CUDNN_CONVOLUTION_BWD_DATA_ALGO_1",
                "CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT",
                "CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING",
                "CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD",
                "CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED",
                "CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT",
            ],
        ),
    ],
)
def test_algo_to_index_enum_order(algo_type, expected_names):
    for expected_idx, algo_name in enumerate(expected_names):
        assert cudnn.algo_to_index(algo_type, algo_name) == expected_idx


def test_algo_to_index_invalid_inputs():
    with pytest.raises(ValueError):
        cudnn.algo_to_index("bwd_filter", "CUDNN_CONVOLUTION_BWD_FILTER_ALGO_INVALID")
    with pytest.raises(AssertionError):
        cudnn.algo_to_index("invalid_type", "CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0")


if __name__ == "__main__":
    tvm_tirx.testing.main()
