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
"""Tests for cached download size checks."""

from unittest.mock import MagicMock

import pytest

from tvm.contrib.download import download


@pytest.mark.parametrize(
    "headers, expected",
    [({"Content-Length": "3"}, b"old"), ({"Content-Length": "5"}, b"fresh"), ({}, b"fresh")],
)
def test_size_compare(tmp_path, monkeypatch, headers, expected):
    path = tmp_path / "data"
    path.write_bytes(b"old")
    url = "https://example.org/data"
    response = MagicMock(headers=headers)
    response.__enter__.return_value = response

    def retrieve(_url, dest, reporthook):
        response.__exit__.assert_called_once()
        dest.write_bytes(b"fresh")

    monkeypatch.setattr("requests.get", lambda _url, stream: response)
    monkeypatch.setattr("requests.head", lambda _url: response)
    monkeypatch.setattr("urllib.request.urlopen", lambda _url: response)
    monkeypatch.setattr("urllib.request.urlretrieve", retrieve)
    download(url, path, size_compare=True)
    assert path.read_bytes() == expected
    response.__exit__.assert_called_once()
