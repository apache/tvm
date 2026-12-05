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
"""Tests for RPC tracker resource scheduling."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

pytest.importorskip("tornado")

from tvm.rpc.tracker import PriorityScheduler


def make_value(key):
    connection = SimpleNamespace(pending_matchkeys={key})
    return (connection, "127.0.0.1", 9090, key)


def test_remove_during_failed_callback():
    scheduler = PriorityScheduler("device")
    value = make_value("key")
    scheduler.put(value)
    entered = threading.Event()
    release = threading.Event()
    removing = threading.Event()
    removed = threading.Event()

    def callback(_):
        entered.set()
        assert release.wait(5)
        return False

    def remove():
        removing.set()
        scheduler.remove(value)
        removed.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        request = pool.submit(scheduler.request, "user", 0, callback)
        try:
            assert entered.wait(5)
            removal = pool.submit(remove)
            assert removing.wait(5)
            # Without serialization, remove completes while the value is reserved
            # by callback, which then incorrectly returns it to the free list.
            removed.wait(0.2)
        finally:
            release.set()
        request.result(timeout=5)
        removal.result(timeout=5)

    assert scheduler.summary() == {"free": 0, "pending": 0}


def test_scheduler_callback_reentry():
    scheduler = PriorityScheduler("device")
    first, second = make_value("first"), make_value("second")
    scheduler.put(first)
    scheduler.put(second)

    def callback(value):
        assert value == first[1:]
        assert scheduler.summary() == {"free": 1, "pending": 0}
        scheduler.remove(second)
        return True

    scheduler.request("user", 0, callback)

    assert scheduler.summary() == {"free": 0, "pending": 0}
    assert not first[0].pending_matchkeys


def test_scheduler_priority_and_fifo():
    scheduler = PriorityScheduler("device")
    received = []

    def callback(user):
        def accept(value):
            received.append((user, value[-1]))
            return True

        return accept

    for user, priority in [("low", 0), ("first", 1), ("second", 1)]:
        scheduler.request(user, priority, callback(user))
    assert scheduler.summary() == {"free": 0, "pending": 3}

    for key in ["a", "b", "c"]:
        scheduler.put(make_value(key))

    assert received == [("first", "a"), ("second", "b"), ("low", "c")]
    assert scheduler.summary() == {"free": 0, "pending": 0}


def test_scheduler_concurrent_put_and_request():
    scheduler = PriorityScheduler("device")
    values = [make_value(str(i)) for i in range(100)]
    received = []

    def accept(value):
        received.append(value[-1])
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = []
        for value in values:
            futures.append(pool.submit(scheduler.put, value))
            futures.append(pool.submit(scheduler.request, "user", 0, accept))
            futures.append(pool.submit(scheduler.summary))
        for future in futures:
            future.result(timeout=5)

    assert sorted(received) == sorted(value[-1] for value in values)
    assert all(not value[0].pending_matchkeys for value in values)
    assert scheduler.summary() == {"free": 0, "pending": 0}
