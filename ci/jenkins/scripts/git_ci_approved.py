#!/usr/bin/env python3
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
"""Exit 0 if a pull request from a fork is approved to run CI, 1 otherwise.

PRs from authors who have contributed to the repository before run directly.
PRs from new contributors run once an approver has commented "approve ci"; the
approval covers later pushes.
"""

import argparse
import json
import os
from pathlib import Path
from urllib import request

from git_skip_ci import git, parse_remote

APPROVE_COMMENT = "approve ci"
# GitHub author_association values for authors new to the repository.
NEW_AUTHOR = {"FIRST_TIMER", "FIRST_TIME_CONTRIBUTOR", "NONE"}


def github_get(url: str):
    req = request.Request(
        f"https://api.github.com/{url}",
        headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"},
    )
    with request.urlopen(req) as response:
        return json.loads(response.read())


def read_approvers(path: Path) -> set[str]:
    lines = (line.strip() for line in path.read_text().splitlines())
    return {line.lower() for line in lines if line and not line.startswith("#")}


def approval_author(repo_path: str, pr: str, approvers: set[str]) -> str | None:
    page = 1
    while comments := github_get(f"{repo_path}/issues/{pr}/comments?per_page=100&page={page}"):
        for comment in comments:
            login = comment["user"]["login"]
            if login.lower() in approvers and comment["body"].strip().lower() == APPROVE_COMMENT:
                return login
        page += 1
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approvers", required=True, type=Path)
    parser.add_argument("--remote", default="origin")
    args = parser.parse_args()

    user, repo = parse_remote(git(["config", "--get", f"remote.{args.remote}.url"]))
    repo_path = f"repos/{user}/{repo}"
    pr = os.environ["CHANGE_ID"]
    association = github_get(f"{repo_path}/pulls/{pr}")["author_association"]
    print(f"PR author association: {association}")
    if association not in NEW_AUTHOR:
        exit(0)
    approver = approval_author(repo_path, pr, read_approvers(args.approvers))
    if approver is not None:
        print(f"CI approved by {approver}")
        exit(0)
    exit(1)
