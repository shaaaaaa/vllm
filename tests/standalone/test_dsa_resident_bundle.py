# SPDX-License-Identifier: Apache-2.0
"""Decoder bundle geometry and physical byte isolation, entirely on the host."""

import ast
import importlib.util
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load():
    file = ROOT / "vllm/v1/core/dsa_shared_pool.py"
    spec = importlib.util.spec_from_file_location("resident_pool", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pool = _load()
LATENT = pool.DSASharedBlockOwner.LATENT
INDEXER = pool.DSASharedBlockOwner.INDEXER


def model(latent_count, indexers, c8, *, block=128, heads=1):
    fp16 = SimpleNamespace(itemsize=2)
    args = dict(block_size=block, num_kv_heads=heads, dtype=fp16)
    latent = SimpleNamespace(
        layer_names=[f"l{i}" for i in range(latent_count)],
        kv_cache_spec=SimpleNamespace(**args, sparse_head_dim=(512, 64)),
    )
    indexer = SimpleNamespace(
        layer_names=indexers,
        kv_cache_spec=SimpleNamespace(
            **args,
            sparse_head_dim=(128,),
            cache_sparse_c8=c8 is None or bool(c8),
            indexer_c8_layer_names=c8,
            c8_k_cache_dtype=SimpleNamespace(itemsize=1),
            c8_k_scale_cache_dtype=fp16,
        ),
    )
    return pool.DSAResidentBundle.from_groups(latent, indexer)


def test_model_shape_and_precision_determine_capacity():
    names = [f"i{i}" for i in range(22)]
    actual = model(79, names, tuple(names[:16]))
    assert actual.latent_block_bytes == 91008 * 128
    assert actual.indexer_block_bytes == 3616 * 128
    assert actual.bundle_bytes == 46_596_096
    assert actual.blocks_per_bundle(LATENT) == 4
    assert actual.blocks_per_bundle(INDEXER) == 63
    other = model(32, names[::4], None, block=64, heads=2)
    assert other.latent_block_bytes == 32 * 1152 * 64 * 2
    assert other.indexer_block_bytes == 6 * 130 * 64 * 2
    assert other.blocks_per_bundle(INDEXER) == 90
    assert model(32, names[::4], ()).indexer_block_bytes == 6 * 256 * 128


@pytest.mark.parametrize("usable_parents", [2, 3])
@pytest.mark.parametrize(
    "latent_count,layer_ids,c8,donors_per_band,bands",
    [
        (79, [0, 1, 2, *range(6, 79, 4)], slice(3, 19), 11, 7),
        (9, [0, 3, 8], slice(1, 3), 2, 4),
    ],
    ids=["glm53", "unpaired-last-layer"],
)
def test_indexer_layer_pairs_use_separate_halves(
    usable_parents, latent_count, layer_ids, c8, donors_per_band, bands
):
    names = [f"i{layer}" for layer in layer_ids]
    spec = model(latent_count, names, tuple(names[c8]))
    layout = pool.DSAResidentBlockLayout(spec, usable_parents)
    latent, indexer = layout.physical_planes
    assert layout.indexer_blocks_per_bundle == bands * 9
    lookup = layout.indexer_lookup
    assert lookup is layout.indexer_lookup and lookup.on_device("cpu") is lookup.host
    assert lookup.host.nbytes == (usable_parents + 1) * spec.indexer_map_bytes_per_bundle
    rows = lookup.host.split([len(sizes) for _, sizes in spec.indexer_pages])
    page_ids = [row.tolist() for row in rows]
    for parent in range(usable_parents + 1):  # Include the padding parent.
        for child in range(layout.indexer_blocks_per_bundle):
            logical = parent * layout.indexer_blocks_per_bundle + child
            band, slot = divmod(child, 9)
            donor_field = int(slot == 8)  # Eight children in K, one in PE.
            for j, (name, sizes) in enumerate(spec.indexer_pages):
                donor_name, donor_sizes = spec.latent_pages[
                    donors_per_band * band + j // 2
                ]
                page_size = donor_sizes[donor_field]
                first_page = 4 * parent + (0 if j % 2 == 0 else 2)
                half_start = (
                    latent[donor_name][donor_field].offset + first_page * page_size
                )
                half_end = half_start + 2 * page_size
                key_size = sizes[0]
                key_start = half_start + (slot if slot < 8 else 0) * key_size
                key = indexer[name][0]
                base, stride = key.addresses[child]
                assert key.offset + (base + parent * stride) * key_size == key_start
                assert key.offset + page_ids[j][0][logical] * key_size == key_start
                assert key_start + key_size <= half_end
                if len(sizes) == 2:
                    # Scale follows the full run of keys in the same donor.
                    scale_size = sizes[1]
                    count = 8 if slot < 8 else 1
                    scale_start = half_start + count * key_size
                    scale_start += (slot if slot < 8 else 0) * scale_size
                    scale = indexer[name][1]
                    base, stride = scale.addresses[child]
                    assert scale.offset + (base + parent * stride) * scale_size == (
                        scale_start
                    )
                    assert scale.offset + page_ids[j][1][logical] * scale_size == scale_start
                    assert scale_start + scale_size <= half_end


def test_dma_boundaries_match_one_legacy_nine_page_bank():
    legacy = pool.DSAPairedIndexerBlockLayout(
        147456, 32768, 14, paired_indexer_banks=True, indexer_scale_page_size_bytes=256
    )
    old_blocks = []
    for parent in range(1, legacy.capacity_bundles + 1):
        blocks = legacy.block_ids_for_bundle(INDEXER, parent)
        # The paired layout stores K for both banks, then PE for both banks.
        old_blocks.extend((*blocks[:8], blocks[16]))
    c8_map = pool.paired_bank_indexer_block_map(legacy.slot_count)
    names = [f"i{i}" for i in range(22)]
    layout = pool.DSAResidentBlockLayout(model(79, names, names[3:19]), 2)
    width = layout.indexer_blocks_per_bundle

    def consecutive(pages):
        return [b == a + 1 for a, b in zip(pages, pages[1:])]

    for fields in layout.physical_planes[1].values():
        expected = [c8_map[b] for b in old_blocks] if len(fields) == 2 else old_blocks
        for plane in fields:
            new_pages = [
                base + parent * stride
                for parent in (1, 2)
                for base, stride in plane.addresses
            ]
            assert len(new_pages) == 2 * width == len(expected)
            assert consecutive(new_pages) == consecutive(expected)


@pytest.mark.parametrize(
    "latent_count,indexers,c8",
    [
        (79, 22, 16),
        (32, 8, 0),
        (32, 8, 8),
        (6, 2, 1),
        (9, 3, 2),
    ],
)
def test_dense_views_isolate_owners_across_releases(latent_count, indexers, c8):
    names = [f"i{i}" for i in range(indexers)]
    model_spec = model(latent_count, names, names[:c8], block=4)
    layout = pool.DSAResidentBlockLayout(model_spec, 3)
    allocator = pool.DSASharedBundleAllocator(layout)
    memory = bytearray(model_spec.bundle_bytes * 4)

    def ranges(owner, parent):
        group = 0 if owner == LATENT else 1
        data = model_spec.latent_pages if owner == LATENT else model_spec.indexer_pages
        ranges = []
        for name, sizes in data:
            for plane, size in zip(
                layout.physical_planes[group][name], sizes, strict=True
            ):
                for child, block in enumerate(
                    layout.block_ids_for_bundle(owner, parent)
                ):
                    assert layout.bundle_id_for_block(owner, block) == parent
                    if plane.addresses:
                        base, stride = plane.addresses[child]
                        block = base + parent * stride
                    assert 0 <= block < plane.physical_blocks
                    start = plane.offset + block * size
                    assert start + size <= len(memory)
                    ranges.append((start, start + size))
        result = sorted(ranges)
        assert all(a[1] <= b[0] for a, b in zip(result, result[1:]))
        return result

    def fill(ranges, value):
        for a, b in ranges:
            memory[a:b] = bytes([value]) * (b - a)

    def verify(ranges, value):
        assert all(memory[a:b].count(value) == b - a for a, b in ranges)

    assert allocator.allocate(LATENT, 2) == (1, 2)
    assert allocator.allocate(INDEXER, 1) == (3,)
    fill(ranges(LATENT, 1), 11)
    fill(ranges(LATENT, 2), 22)
    fill(ranges(INDEXER, 3), 33)
    verify(ranges(LATENT, 1), 11)
    verify(ranges(LATENT, 2), 22)
    allocator.free(LATENT, [2])
    assert allocator.allocate(INDEXER, 1) == (2,)
    verify(ranges(INDEXER, 2), 22)
    fill(ranges(INDEXER, 2), 44)
    verify(ranges(INDEXER, 3), 33)
    verify(ranges(LATENT, 1), 11)
    allocator.free(INDEXER, [3])
    assert allocator.allocate(LATENT, 1) == (3,)
    fill(ranges(LATENT, 3), 55)
    verify(ranges(INDEXER, 2), 44)
    verify(ranges(LATENT, 1), 11)
    with pytest.raises(ValueError):
        layout.bundle_id_for_block(INDEXER, layout.indexer_blocks_per_bundle - 1)


def test_stale_owner_mask_is_rejected():
    with pytest.raises(ValueError, match="unregistered"):
        model(5, ["real"], ("ghost",))


def _read_classes(filename, names, symbols):
    source = ROOT / filename
    tree = ast.parse("from __future__ import annotations")
    tree.body.extend(
        node
        for node in ast.parse(source.read_text("utf-8")).body
        if isinstance(node, ast.ClassDef) and node.name in names
    )
    exec(compile(tree, str(source), "exec"), symbols)


def test_config_uses_backend_registered_specs_in_either_order():
    latent = SimpleNamespace(layer_names=["first", "consumer", "mtp"])
    indexer = SimpleNamespace(layer_names=["mtp.indexer", "first.indexer"])
    ns = dict(
        dataclass=dataclass,
        MLAAttentionSpec=SimpleNamespace,
        cached_property=cached_property,
        DSAResidentBundle=pool.DSAResidentBundle,
        DSAResidentBlockLayout=pool.DSAResidentBlockLayout,
    )
    _read_classes("vllm/v1/kv_cache_interface.py", {"KVCacheConfig"}, ns)
    dtype = SimpleNamespace(itemsize=2)
    latent.kv_cache_spec = SimpleNamespace(
        sparse_head_dim=(512, 64), block_size=128, num_kv_heads=1, dtype=dtype
    )
    indexer.kv_cache_spec = SimpleNamespace(
        sparse_head_dim=(128,),
        block_size=128,
        num_kv_heads=1,
        dtype=dtype,
        cache_sparse_c8=True,
        indexer_c8_layer_names=("first.indexer",),
        c8_k_cache_dtype=SimpleNamespace(itemsize=1),
        c8_k_scale_cache_dtype=dtype,
        dsa_model_resident_pool=True,
    )
    for groups in ([latent, indexer], [indexer, latent]):
        config = ns["KVCacheConfig"](4, [], groups)
        assert config.dsa_resident_layout.model is config.dsa_resident_bundle
        assert config.dsa_resident_bundle.indexer_pages == (
            ("mtp.indexer", (32768,)),
            ("first.indexer", (16384, 256)),
        )
    indexer.kv_cache_spec.dsa_model_resident_pool = False
    assert ns["KVCacheConfig"](4, [], [latent, indexer]).dsa_resident_layout is None


def test_scheduler_holds_parent_until_last_indexer_child_is_free():
    @dataclass
    class Block:
        block_id: int
        ref_cnt: int = 0
        is_null: bool = False

    ns = dict(vars(pool), KVCacheBlock=Block)
    _read_classes("vllm/v1/core/block_pool.py", {"DSASharedLogicalBlockPool"}, ns)
    actual = model(79, [f"i{i}" for i in range(22)], tuple(f"i{i}" for i in range(16)))
    allocator = pool.DSASharedBundleAllocator(pool.DSAResidentBlockLayout(actual, 1))
    indexer = ns["DSASharedLogicalBlockPool"](allocator, INDEXER)
    latent = ns["DSASharedLogicalBlockPool"](allocator, LATENT)
    pages = indexer.get_new_blocks(63)
    assert [p.block_id for p in pages] == list(range(63, 126))
    indexer.free_blocks(pages[:-1])
    assert latent.get_num_free_blocks() == 0
    indexer.free_blocks(pages[-1:])
    assert [p.block_id for p in latent.get_new_blocks(1)] == [4, 5, 6, 7]
    assert indexer.get_num_free_blocks() == 0
