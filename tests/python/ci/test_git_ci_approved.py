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
"""Jenkins PR authorization uses GitHub account logins."""

from pathlib import Path

import pytest


@pytest.fixture
def check_approval(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[3] / "ci/jenkins/scripts")
    import git_ci_approved as ci

    path = tmp_path / "APPROVERS"
    path.write_text("# Maintainers\n\nListed\n")

    def check(pr, *comment_pages):
        responses = {"repos/org/repo/pulls/42": pr}
        for page, comments in enumerate((*comment_pages, []), 1):
            responses[f"repos/org/repo/issues/42/comments?per_page=100&page={page}"] = comments
        monkeypatch.setattr(ci, "github_get", responses.__getitem__)
        return ci.ci_approver("repos/org/repo", "42", ci.read_approvers(path))

    return check


def test_listed_author(check_approval):
    assert check_approval({"user": {"login": "LISTED"}}) == "LISTED"


@pytest.mark.parametrize(
    "association", ["FIRST_TIMER", "CONTRIBUTOR", "MEMBER", "OWNER", "UNKNOWN"]
)
def test_unlisted_author_needs_approval(check_approval, association):
    pr = {"user": {"login": "other"}, "author_association": association}
    assert check_approval(pr) is None


def test_only_listed_comment_author_can_approve(check_approval):
    pr = {"user": {"login": "other"}, "head": {"user": {"login": "listed"}}}
    comments = [
        {"user": {"login": "other"}, "body": "approve ci"},
        {"user": {"login": "listed"}, "body": "do not approve ci"},
        {"user": None, "body": "approve ci"},
    ]
    assert check_approval(pr, comments) is None
    approval = {"user": {"login": "Listed"}, "body": " Approve CI\n"}
    assert check_approval(pr, comments, [approval]) == "Listed"


@pytest.mark.parametrize("pr", [{}, {"user": None}, {"user": {}}, {"user": {"login": None}}])
def test_missing_author_never_grants_approval(check_approval, pr):
    assert check_approval(pr) is None
