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
import os
import sys
import types

import pytest

import tvm_tirx.testing
from tvm.rpc import server


class _FakeSocket:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True

    def fileno(self):
        return -1


class _FakeProcess:
    """A worker process that either exits with a non-zero code or never finishes."""

    alive = False
    events = []

    def __init__(self, target, args):
        self.pid = 1
        self.exitcode = -11

    def start(self):
        pass

    def join(self, timeout=None):
        self.events.append("join")

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.events.append("terminate")


@pytest.fixture
def serving_env(monkeypatch):
    """Patch process creation, keep track of the session temp dir, and restore the cwd."""
    _FakeProcess.events = []
    monkeypatch.setattr(server.multiprocessing, "Process", _FakeProcess)
    # Never touch real processes through psutil.
    monkeypatch.setitem(sys.modules, "psutil", None)

    created = []
    real_tempdir = server.utils.tempdir

    def tracking_tempdir(*args, **kwargs):
        temp = real_tempdir(*args, **kwargs)
        created.append(temp.path)
        return temp

    monkeypatch.setattr(server.utils, "tempdir", tracking_tempdir)
    old_cwd = os.getcwd()
    yield old_cwd, created
    os.chdir(old_cwd)


def test_serving_cleans_up_when_worker_fails(monkeypatch, serving_env):
    old_cwd, created = serving_env
    monkeypatch.setattr(_FakeProcess, "alive", False)
    sock = _FakeSocket()

    with pytest.raises(RuntimeError, match="exited unsuccessfully"):
        server._serving(sock, ("127.0.0.1", 0), {}, None)

    assert os.getcwd() == old_cwd
    assert sock.closed
    assert len(created) == 1 and not os.path.exists(created[0])


def test_serving_reaps_worker_after_timeout(monkeypatch, serving_env):
    old_cwd, created = serving_env
    monkeypatch.setattr(_FakeProcess, "alive", True)
    monkeypatch.setattr(server, "_ffi_api", types.SimpleNamespace(ReturnException=lambda *_: None))
    sock = _FakeSocket()

    server._serving(sock, ("127.0.0.1", 0), {"timeout": 1.0}, None)

    # join() once for the wait, and once more after terminate() to reap the worker.
    assert _FakeProcess.events == ["join", "terminate", "join"]
    assert os.getcwd() == old_cwd
    assert sock.closed
    assert len(created) == 1 and not os.path.exists(created[0])


if __name__ == "__main__":
    tvm_tirx.testing.main()
