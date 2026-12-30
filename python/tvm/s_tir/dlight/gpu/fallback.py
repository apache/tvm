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
# pylint: disable=missing-docstring
"""A fallback schedule rule for GPU operators."""

from math import prod

import tvm_ffi

import tvm_tirx
from tvm import s_tir
from tvm_tirx import tirx
from tvm_tirx.ir import Range
from tvm_tirx.target import Target

from .. import base
from ..analysis import SBlockInfo, collect_block_iter_vars_used_in_access_region, normalize_function
from ..base import try_inline
from .base import GPUScheduleRule


def _has_internal_thread_env(stmt: tvm_tirx.ir.Stmt) -> bool:
    """Check whether a statement already launches GPU threads internally,
    e.g. via `T.launch_thread` regions or nested
    thread-bound loops. Such blocks manage their own thread environment
    and must not be wrapped in an additional thread binding."""
    found = False

    def visit_region(node: tvm_tirx.ir.RegionStmt):
        nonlocal found
        if node.op.name == "tirx.launch_thread":
            found = True

    def visit_for(node: tvm_tirx.ir.For):
        nonlocal found
        if node.annotations.get("thread_binding") is not None:
            found = True

    tvm_ffi.structural_walk(
        stmt,
        [(tvm_tirx.ir.RegionStmt, visit_region), (tvm_tirx.ir.For, visit_for)],
        order="post",
    )
    return found


def _has_zero_extent_loop(stmt: tvm_tirx.ir.Stmt) -> bool:
    """Check whether a statement contains a statically empty loop."""
    found = False

    def visit_for(node: tvm_tirx.ir.For):
        nonlocal found
        if (
            isinstance(Range.get_extent_from_begin_end(node.begin, node.end), tvm_tirx.ir.IntImm)
            and Range.get_extent_from_begin_end(node.begin, node.end).value == 0
        ):
            found = True

    tvm_ffi.structural_walk(stmt, (tvm_tirx.ir.For, visit_for), order="post")
    return found


def _is_expensive(block: s_tir.SBlock) -> bool:
    """Check the current scalar value after earlier blocks have been inlined."""
    if len(block.body) != 1 or not isinstance(block.body[0], tvm_tirx.ir.TensorStore):
        return False
    # Count arithmetic in the value only. Stop early on expensive intrinsics or
    # a chain longer than a multiply-add and one other simple operation.
    operations = 0

    def visit_arithmetic(expr):
        nonlocal operations
        operations += 1
        if operations >= 4:
            return tvm_ffi.VisitInterrupt(expr)
        return None

    def visit_call(call: tvm_tirx.ir.Call):
        if isinstance(call.op, tvm_tirx.ir.Op) and call.op.name in {
            "prim.exp",
            "prim.exp2",
            "prim.exp10",
            "prim.log",
            "prim.log2",
            "prim.log10",
            "prim.log1p",
            "prim.pow",
            "prim.sqrt",
            "prim.rsqrt",
            "prim.sin",
            "prim.cos",
            "prim.tan",
            "prim.sinh",
            "prim.cosh",
            "prim.tanh",
            "prim.sigmoid",
            "prim.erf",
        }:
            return tvm_ffi.VisitInterrupt(call)
        return None

    result = tvm_ffi.structural_walk(
        block.body[0].value,
        [
            (tvm_tirx.ir.TensorLoad, lambda _: tvm_ffi.WalkResult.SKIP),
            (tvm_tirx.ir.Call, visit_call),
            ((tirx.Add, tirx.Sub, tirx.Mul, tirx.Div, tirx.Min, tirx.Max), visit_arithmetic),
        ],
        order="pre",
    )
    return result is not None


def _large_broadcasts(
    sch: s_tir.Schedule, blocks: list[SBlockInfo], min_reuse: int
) -> dict[SBlockInfo, set[SBlockInfo]]:
    """Map producers to spatial consumers with at least a thread block of reuse."""
    sizes = {}
    for info in blocks:
        shape = info.dom()
        if info.is_injective() and all(isinstance(extent, int) for extent in shape):
            sizes[info] = prod(shape)

    # Avoid inspecting reads in the common case of a same-size elementwise chain.
    if len(sizes) < 2 or max(sizes.values()) < min_reuse * min(sizes.values()):
        return {}

    writers = {}
    result = {}
    for info, size in sizes.items():
        block = sch.get(info.block_rv)
        for read in block.reads:
            producer = writers.get(read.source)
            if producer is None or size < min_reuse * sizes[producer]:
                continue
            # Only point reads can be classified by the missing iteration variables.
            if not all(
                isinstance(r.extent, tvm_tirx.ir.IntImm) and r.extent.value == 1
                for r in read.region
            ):
                continue
            used = collect_block_iter_vars_used_in_access_region(block, read.region)
            if len(used) < len(info.iters):
                result.setdefault(producer, set()).add(info)
        for write in block.writes:
            writers[write.source] = info
    return result


class Fallback(GPUScheduleRule):
    """
    Inline blocks unless this would duplicate expensive work across a large broadcast,
    then map the remaining spatial loops to GPU blocks and threads.
    """

    def apply(  # pylint: disable=too-many-locals,missing-docstring
        self,
        func: tirx.Function,
        target: Target,
        _: bool,
    ) -> s_tir.Schedule:
        if not isinstance(func, tirx.Function) or not self.is_target_available(target):
            return None
        if _has_zero_extent_loop(func.body):
            return None
        max_threads_per_block = base.max_threads_per_block(target)

        sch = s_tir.Schedule(func)
        block_infos = normalize_function(sch)

        if block_infos is None:
            return None

        # Find broadcast edges before fusion, but estimate producer cost at each attempt.
        broadcasts = _large_broadcasts(sch, block_infos, max_threads_per_block)
        broadcast_consumers = set()

        def skip_compute_inline(info: SBlockInfo) -> bool:
            if info not in broadcasts or not _is_expensive(sch.get(info.block_rv)):
                return False
            broadcast_consumers.update(broadcasts[info])
            return True

        block_infos = try_inline(sch, block_infos, skip_compute_inline=skip_compute_inline)
        reduction_blocks: list[tuple[s_tir.schedule.SBlockRV, s_tir.schedule.LoopRV]] = []
        for block in block_infos:
            s_loops: list[s_tir.schedule.LoopRV] = []
            r_loops: list[s_tir.schedule.LoopRV] = []
            o_loops: list[s_tir.schedule.LoopRV] = []
            num_threads = max_threads_per_block
            if block in broadcast_consumers and target.kind.name == "cuda":
                # A full 1024-thread block can limit occupancy for the bandwidth-bound
                # consumer after its expensive producer is materialized.
                num_threads = min(num_threads, 256)
            dom_kind = block.dom_kind()
            block = block.block_rv

            if any(
                sch.get(loop_rv).annotations.get("thread_binding") is not None
                for loop_rv in sch.get_loops(block)
            ):
                continue

            if len(sch.get_loops(block)) == 0 and _has_internal_thread_env(sch.get(block).body):
                # The block (e.g. an opaque sort kernel) launches its own
                # threads; binding an outer loop would conflict with them.
                continue

            for loop, iter_type in zip(sch.get_loops(block), dom_kind):
                {"S": s_loops, "R": r_loops, "O": o_loops}[iter_type].append(loop)

            if not s_loops:
                s_loops.append(sch.add_unit_loop(block))
            sch.reorder(*s_loops, *r_loops, *o_loops)
            bx, tx = sch.split(  # pylint: disable=invalid-name
                sch.fuse(*s_loops),
                factors=[None, num_threads],
            )
            sch.bind(bx, "blockIdx.x")
            sch.bind(tx, "threadIdx.x")

            if len(r_loops) > 0:
                reduction_blocks.append((block, r_loops[0]))

        for block, r_loop in reduction_blocks:
            sch.decompose_reduction(block, r_loop)

        return sch
