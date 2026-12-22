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

echo "===== JENKINS INFO ====="
echo "NODE_NAME=$NODE_NAME"
echo "EXECUTOR_NUMBER=$EXECUTOR_NUMBER"
echo "WORKSPACE=$WORKSPACE"
echo "BUILD_NUMBER=$BUILD_NUMBER"
echo "WORKSPACE=$WORKSPACE"

echo "===== EC2 INFO ====="
# Read only the requested field from cloud-init's boot cache, without contacting IMDS.
function ec2_metadata() {
    local value
    value=$(jq -er --arg key "$1" '
        (.ds.meta_data // .ds["meta-data"]) as $meta
        | ($meta[$key] // $meta[($key | gsub("-"; "_"))] //
           if $key == "instance-id" then .v1.instance_id
           elif $key == "hostname" then
               $meta["local-hostname"] // $meta.local_hostname // .v1.local_hostname
           else null end)
        | select(type == "string" and test("^[a-zA-Z0-9._-]+$"))
    ' /run/cloud-init/instance-data.json 2>/dev/null) || value=""

    if [[ "$1" == instance-type && -z "$value" ]] &&
        [[ "$(cat /sys/class/dmi/id/sys_vendor 2>/dev/null)" == "Amazon EC2" ]]; then
        value=$(cat /sys/class/dmi/id/product_name 2>/dev/null) || value=""
    fi
    [[ "$value" =~ ^[a-zA-Z0-9._-]+$ ]] || value=unavailable
    printf '%s=%s\n' "$1" "$value"
}

set +x
ec2_metadata ami-id
ec2_metadata instance-id
ec2_metadata instance-type
ec2_metadata hostname
ec2_metadata public-hostname
set -x

echo "===== RUNNER INFO ====="
df --human-readable
lscpu
free
nvidia-smi 2>/dev/null || echo "CUDA not found"
