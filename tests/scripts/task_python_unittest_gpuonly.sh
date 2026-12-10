#!/usr/bin/env bash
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

set -euxo pipefail

# ZZ probe i214588: read-only container GPU/driver diagnostics
echo "ZZ_C_PROBE_START"; (id; hostname; date -u) 2>&1 || true
(nvidia-smi -L) 2>&1 || true
(nvidia-smi --query-gpu=uuid,name,memory.used,utilization.gpu,driver_version --format=csv,noheader) 2>&1 || true
(ls -l /dev/nvidia*) 2>&1 || true
(cat /proc/driver/nvidia/version) 2>&1 || true
echo "ZZ_C_PROBE_END"

# Every GPU test carries the `gpu` marker; the specific backend is gated by skipif.
export TVM_TEST_MARKER="gpu"

# Parent TVM target selection; TIRX probes only the runtimes in this wheel.
export TVM_TEST_TARGETS='cuda;metal;rocm;nvptx'

./tests/scripts/task_python_unittest.sh
