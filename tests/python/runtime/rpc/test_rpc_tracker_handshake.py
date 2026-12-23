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
"""Regression tests for RPC tracker handshakes."""

import struct
from unittest.mock import Mock

import pytest

pytest.importorskip("tornado")

from tvm.rpc.base import RPC_TRACKER_MAGIC
from tvm.rpc.tracker import TCPEventHandler


@pytest.mark.parametrize(
    "message", [b"", b"\x00", b"\x00" * 3, b"\x00" * 5, b"GET / HTTP/1.1", b"BAD!"]
)
def test_tracker_rejects_invalid_handshake(message):
    handler = Mock(spec=TCPEventHandler)
    handler._init_req_nbytes = 4

    TCPEventHandler._init_conn(handler, message)

    handler.close.assert_called_once_with()
    handler.write_message.assert_not_called()
    assert handler._init_req_nbytes == 4


def test_tracker_accepts_valid_handshake():
    handler = Mock(spec=TCPEventHandler)
    handler._init_req_nbytes = 4
    message = struct.pack("<i", RPC_TRACKER_MAGIC)

    TCPEventHandler._init_conn(handler, message)

    handler.close.assert_not_called()
    handler.write_message.assert_called_once_with(message, binary=True)
    assert handler._init_req_nbytes == 0
