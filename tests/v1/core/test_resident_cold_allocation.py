# SPDX-License-Identifier: Apache-2.0
"""Run the actual compact allocator with a small CPU block pool."""

import ast
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


def manager(dcp_size=1, *, ring=False, bundle_width=2):
    path = (
        Path(__file__).resolve().parents[3]
        / "vllm/v1/core/single_type_kv_cache_manager.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "DSALatentManager"
    )
    names = {
        "_blocks_per_bundle",
        "_round_up_to_bundle",
        "_round_down_to_bundle",
        "_initial_reserved_blocks",
        "_allocate_ring_prefix",
        "is_compact_external",
        "_compact_required_indices",
        "_get_num_missing_blocks",
        "get_num_blocks_to_allocate",
        "get_num_blocks_to_allocate_compact_external",
        "allocate_new_computed_blocks_compact_external",
        "_allocate_compact_request_blocks",
        "allocate_new_blocks",
        "allocate_new_blocks_compact_external",
        "remove_saved_decode_window_blocks",
        "free",
    }
    base = next(
        n for n in tree.body if getattr(n, "name", None) == "SingleTypeKVCacheManager"
    )
    base.bases = []
    base.body = [n for n in base.body if getattr(n, "name", None) == "free"]
    cls.bases = [ast.Name(id=base.name, ctx=ast.Load())]
    cls.body = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    module = ast.parse("from __future__ import annotations")
    module.body.extend((base, cls))
    ns = dict(
        cdiv=lambda a, b: (a + b - 1) // b,
        SERVING_PERF_DETAILED=False,
        logger=NS(info=lambda *a: None),
        _decode_window_save_window_size=lambda: 0,
        _mtp_dw_event=lambda *args, **kwargs: None,
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), ns)
    instance = ns[cls.name]()
    issued = []

    def allocate(count, *, contiguous=False):
        # DSASharedLogicalBlockPool returns all children of each allocated parent.
        count = (count + bundle_width - 1) // bundle_width * bundle_width
        blocks = [NS(block_id=len(issued) + i + 1, is_null=False) for i in range(count)]
        issued.extend(blocks)
        return blocks

    instance.block_pool = NS(
        blocks_per_bundle=bundle_width,
        get_new_blocks=allocate,
        get_num_free_blocks=lambda: 1000,
    )
    instance.kv_cache_spec = NS(dsa_dcp_size=dcp_size if dcp_size > 1 else None)
    instance.block_size = 128 * dcp_size
    instance.scratch_blocks = 64 if ring else 32
    instance.ring_scratch = ring
    instance.local_resident_prefix_blocks = 0
    instance.dcp_live_origin_blocks = instance.scratch_blocks if dcp_size > 1 else 0
    instance._null_block = NS(block_id=0, is_null=True)
    instance._compact_external_prefix_tokens = {}
    instance._compact_external_released_blocks = {}
    instance.num_cached_block = {}
    instance.req_to_blocks = defaultdict(list)
    instance._get_num_evictable_blocks = lambda blocks: 0
    return instance, issued


@pytest.mark.parametrize("length", [2, 127, 128, 129, 280, 1025, 4095, 4096, 4097])
@pytest.mark.parametrize("bundle_width", [1, 2])
def test_short_cold_admission_budget_matches_real_allocation(length, bundle_width):
    allocator, issued = manager(bundle_width=bundle_width)
    required = allocator.get_num_blocks_to_allocate_compact_external(
        "r", length, [], length - 1, length - 1
    )
    allocator.allocate_new_computed_blocks_compact_external("r", [], 0, length - 1)
    allocator.allocate_new_blocks_compact_external("r", length, length - 1)
    bundle_tokens = 128 * bundle_width
    parents = (length + bundle_tokens - 1) // bundle_tokens
    assert len(issued) == required == parents * bundle_width
    assert all(not block.is_null for block in allocator.req_to_blocks["r"])
    original = list(allocator.req_to_blocks["r"])
    # Growing beyond scratch retains every previously loaded slot.
    allocator.allocate_new_blocks_compact_external("r", 8193, 8192)
    assert allocator.req_to_blocks["r"][: len(original)] == original
    assert all(not block.is_null for block in allocator.req_to_blocks["r"])


def test_long_cold_admission_retains_sparse_scratch_and_null_middle():
    allocator, issued = manager()
    length = 131073
    required = allocator.get_num_blocks_to_allocate_compact_external(
        "r", length, [], length - 1, length - 1
    )
    allocator.allocate_new_computed_blocks_compact_external("r", [], 0, length - 1)
    allocator.allocate_new_blocks_compact_external("r", length, length - 1)
    assert len(issued) == required
    blocks = allocator.req_to_blocks["r"]
    assert all(not b.is_null for b in blocks[:32])
    assert any(b.is_null for b in blocks[32:-4])
    assert not blocks[1024].is_null


@pytest.mark.parametrize("dcp_size", [4, 8])
@pytest.mark.parametrize("fixed_pages", [0, 34])
def test_dcp_scratch_and_live_allocations_are_disjoint(dcp_size, fixed_pages):
    allocator, issued = manager(dcp_size)
    allocator.dcp_live_origin_blocks += fixed_pages
    origin = allocator.dcp_live_origin_blocks
    length = 8193
    required = allocator.get_num_blocks_to_allocate_compact_external(
        "r", length, [], length - 1, length - 1
    )
    assert not allocator.is_compact_external("r")
    allocator.allocate_new_computed_blocks_compact_external("r", [], 0, length - 1)
    assert allocator.is_compact_external("r")
    allocator.allocate_new_blocks_compact_external("r", length, length - 1)
    assert len(issued) == required == origin + 4
    blocks = allocator.req_to_blocks["r"]
    reserved = blocks[:origin]
    live_block_index = origin + (length - 1) // (128 * dcp_size)
    live_block = blocks[live_block_index]
    assert all(not block.is_null for block in reserved)
    assert blocks[origin].is_null and not live_block.is_null
    assert live_block not in reserved

    freed = []
    allocator.block_pool.free_blocks = freed.extend
    assert allocator.remove_saved_decode_window_blocks("r", length - 1) == 2
    assert blocks[:origin] == reserved and blocks[live_block_index] == live_block
    assert all(not block.is_null for block in freed)

    # Observe both scheduler passes as decode grows into the next live bundle.
    reads = []

    class TracedPageTable(list):
        def __getitem__(self, index):
            reads.append(index)
            return super().__getitem__(index)

    allocator.req_to_blocks["r"] = TracedPageTable(blocks)
    next_length = length + 2 * allocator.block_size
    required = allocator.get_num_blocks_to_allocate(
        "r", next_length, [], length, next_length
    )
    new_blocks = allocator.allocate_new_blocks("r", next_length, next_length)
    assert len(new_blocks) == required == 2
    assert set(range(allocator.scratch_blocks, origin)).isdisjoint(reads)


@pytest.mark.parametrize("length", [4097, 8191, 8192, 8193, 65537])
def test_local_fixed_prefix_keeps_live_positions_and_survives_release(length):
    allocator, issued = manager()
    allocator.local_resident_prefix_blocks = 64
    required = allocator.get_num_blocks_to_allocate_compact_external(
        "r", length, [], length - 1, length - 1
    )
    allocator.allocate_new_computed_blocks_compact_external("r", [], 0, length - 1)
    allocator.allocate_new_blocks_compact_external("r", length, length - 1)
    assert len(issued) == required
    blocks = allocator.req_to_blocks["r"]
    prefix = list(blocks[:64])
    assert all(not b.is_null for b in prefix)
    live_page = (length - 1) // allocator.block_size
    live = blocks[live_page]
    assert not live.is_null
    allocator.block_pool.free_blocks = lambda freed: None
    allocator.remove_saved_decode_window_blocks("r", live_page * allocator.block_size)
    allocator.allocate_new_blocks("r", length + 256, length + 256)
    assert blocks[:len(prefix)] == prefix
    assert blocks[live_page] is live
    if live_page > 64:
        assert blocks[64].is_null


@pytest.mark.parametrize("dcp_size", [1, 4])
def test_ring_and_fragmented_fixed_prompt_match_admission(dcp_size):
    a, issued = manager(dcp_size, ring=True)
    reserve = a.scratch_blocks + 12
    if dcp_size == 1:
        a.local_resident_prefix_blocks = reserve
    else:
        a.dcp_live_origin_blocks = reserve
    allocate = a.block_pool.get_new_blocks
    calls = []

    def fragmented(count, *, contiguous=False):
        calls.append((count, contiguous))
        blocks = allocate(count, contiguous=contiguous)
        if not contiguous:
            for block in blocks:
                block.block_id += 100 * block.block_id
        return blocks

    a.block_pool.get_new_blocks = fragmented
    prefix = 150 * a.block_size
    needed = a.get_num_blocks_to_allocate_compact_external("r", prefix + 1, [], prefix, prefix + 1)
    a.allocate_new_computed_blocks_compact_external("r", [], 0, prefix)
    assert calls == [(a.scratch_blocks, True), (12, False)]
    a.allocate_new_blocks_compact_external("r", prefix + 1, prefix + 1)
    assert len(issued) == needed
    fixed = a.req_to_blocks["r"][a.scratch_blocks:reserve]
    a.block_pool.free_blocks = lambda blocks: None
    a.remove_saved_decode_window_blocks("r", prefix)
    assert a.req_to_blocks["r"][a.scratch_blocks:reserve] == fixed
    assert all(not block.is_null for block in fixed)


def test_failed_fixed_allocation_returns_the_contiguous_ring():
    a, issued = manager(4, ring=True)
    a.dcp_live_origin_blocks += 12
    freed = []
    allocate = a.block_pool.get_new_blocks

    def allocate_once(count, *, contiguous=False):
        if contiguous:
            return allocate(count, contiguous=True)
        raise RuntimeError("pool exhausted")

    a.block_pool.get_new_blocks = allocate_once
    a.block_pool.free_blocks = freed.extend
    with pytest.raises(RuntimeError, match="pool exhausted"):
        a.allocate_new_computed_blocks_compact_external("r", [], 0, 100 * a.block_size)
    assert len(freed) == a.scratch_blocks and freed == issued
    assert "r" not in a.req_to_blocks and not a.is_compact_external("r")


@pytest.mark.parametrize("dcp_size", [1, 4])
@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_partial_saved_parent_can_recover_dense_prefix(dcp_size, width):
    a, _ = manager(dcp_size, ring=True, bundle_width=width)
    reserve = a._round_up_to_bundle(a.scratch_blocks) + 4 * width
    if dcp_size == 1:
        a.local_resident_prefix_blocks = reserve
    else:
        a.dcp_live_origin_blocks = reserve
    a.block_pool.free_blocks = lambda freed: None
    prefix = 96 * a.block_size
    a.allocate_new_computed_blocks_compact_external("r", [], 0, prefix)
    a.allocate_new_blocks_compact_external("r", prefix + 1, prefix + 1)
    reserved = a.req_to_blocks["r"][:reserve]
    a.remove_saved_decode_window_blocks("r", prefix - a.block_size)
    # An external-load fallback materializes the prompt, including the
    # boundary parent which straddled the preceding save checkpoint.
    budget = a.get_num_blocks_to_allocate("r", prefix, [], 0, prefix)
    recovered = a._allocate_compact_request_blocks("r", prefix, prefix)
    assert len(recovered) == budget
    assert a.req_to_blocks["r"][:reserve] == reserved
    assert all(not block.is_null for block in a.req_to_blocks["r"])


@pytest.mark.parametrize("dcp_size", [1, 4])
def test_committed_ring_checks_only_tail_in_decode_and_dense_fallback(dcp_size):
    a, issued = manager(dcp_size, ring=True)
    prefix = 96 * a.block_size

    def probe():
        return a.get_num_blocks_to_allocate_compact_external(
            "r", prefix + 1, [], prefix, prefix + 1
        )

    budget = probe()
    assert budget == probe() and not a.is_compact_external("r")
    a.allocate_new_computed_blocks_compact_external("r", [], 0, prefix)
    a.allocate_new_blocks_compact_external("r", prefix + 1, prefix + 1)
    assert budget == len(issued)
    scratch = a.req_to_blocks["r"][: a.scratch_blocks]
    assert [b.block_id for b in scratch] == list(range(1, a.scratch_blocks + 1))

    class TailOnly(list):
        def __getitem__(self, i):
            if isinstance(i, int):
                assert i >= a.scratch_blocks, "already owned ring was rescanned"
            return super().__getitem__(i)

    blocks = a.req_to_blocks["r"] = TailOnly(a.req_to_blocks["r"])
    assert probe() == 0
    assert a.get_num_blocks_to_allocate("r", prefix + 1, [], prefix, prefix + 1) == 0
    assert a._allocate_compact_request_blocks("r", prefix + 1, prefix + 1) == []
    grown = prefix + 4 * a.block_size
    needed = a.get_num_blocks_to_allocate("r", grown, [], prefix, grown)
    assert needed == 2
    assert len(a._allocate_compact_request_blocks("r", grown, grown)) == needed
    # A failed external load can resume dense prefill. It must fill every hole
    # in the requested prefix outside the ring, including with a DCP offset.
    required = a.get_num_blocks_to_allocate("r", prefix, [], 0, prefix)
    assert required > 0
    assert len(a._allocate_compact_request_blocks("r", prefix, prefix)) == required
    assert all(not block.is_null for block in blocks)
    assert blocks[: a.scratch_blocks] == scratch
    released = []
    a.block_pool.free_blocks = released.extend
    a.remove_saved_decode_window_blocks("r", prefix)
    assert released and blocks[: a.scratch_blocks] == scratch
    assert a.get_num_blocks_to_allocate("r", grown, [], prefix, grown) == 0
    a.free("r")
    assert not a.is_compact_external("r") and probe() == budget
    a.allocate_new_computed_blocks_compact_external("r", [], 0, prefix)
    assert [b.block_id for b in a.req_to_blocks["r"][: a.scratch_blocks]] != [
        b.block_id for b in scratch
    ]
