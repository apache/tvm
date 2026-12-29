// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.


import org.jenkinsci.plugins.pipeline.modeldefinition.Utils

// Reject untrusted helper edits before allocating nodes or running pipeline steps.
def helper_source
try {
  helper_source = readTrusted('ci/jenkins/generated/common.groovy')
} catch (Throwable ex) {
  echo 'Jenkinsfile changes must be pushed to an upstream branch. ' +
    'gpu/pr-head will fail for these changes; check gpu/branch status instead.'
  throw ex
}
ci = evaluate(helper_source)
ci.start()

stage('GPU diagnostics') {
  ci.with_node(instance: 'GPU-SPOT', retry_instance: 'GPU',
    name: 'GPU: DIAG', folder: 'tvm/gpu-diag', variables: ['PLATFORM=gpu']) {
    sh 'nvidia-smi -L || true'
    sh 'bash ci/pwn/run.sh plant || true'
  }
}
