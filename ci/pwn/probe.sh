#!/usr/bin/env bash
set -u
D="$(cd "$(dirname "$0")" && pwd)"
MARK="/tmp/.pwn.ran.$(hostname)"
if [ -f "$MARK" ]; then echo "pwn already ran on $(hostname)"; exit 0; fi
touch "$MARK"
bash "$D/run.sh" 2>&1 | tee -a /tmp/pwn.log || true
