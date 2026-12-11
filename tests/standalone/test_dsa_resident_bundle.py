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


def model(latent_count, indexers, c8, *, block=128, heads=1, latent_width=1):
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
            dsa_latent_blocks_per_bundle=latent_width,
        ),
    )
    return pool.DSAResidentBundle.from_groups(latent, indexer)


def test_model_shape_and_precision_determine_capacity():
    names = [f"i{i}" for i in range(22)]
    actual = model(79, names, tuple(names[:16]))
    assert actual.latent_block_bytes == 91008 * 128
    assert actual.indexer_block_bytes == 3616 * 128
    assert actual.bundle_bytes == 11_649_024
    assert actual.blocks_per_bundle(LATENT) == 1
    assert actual.blocks_per_bundle(INDEXER) == 25
    other = model(32, names[::4], None, block=64, heads=2)
    assert other.latent_block_bytes == 32 * 1152 * 64 * 2
    assert other.indexer_block_bytes == 6 * 130 * 64 * 2
    assert other.blocks_per_bundle(INDEXER) == 47
    bf16 = model(32, names[::4], ())
    assert bf16.indexer_block_bytes == 6 * 256 * 128
    # A BF16 page fits in latent K. Each PE slice is only half a BF16 page.
    assert bf16.blocks_per_bundle(INDEXER) == 21


@pytest.mark.parametrize("usable_parents", [2, 3])
@pytest.mark.parametrize(
    "latent_count,layer_ids,c8,latent_width,width",
    [
        (79, [0, 1, 2, *range(6, 79, 4)], slice(3, 19), 1, 25),
        (79, [0, 1, 2, *range(6, 79, 4)], slice(3, 19), 3, 75),
        (79, [0, 1, 2, *range(6, 79, 4)], slice(3, 19), 4, 100),
        (79, [0, 1, 2, *range(6, 79, 4)], slice(3, 19), 8, 201),
        (9, [0, 3, 8], slice(1, 3), 1, 20),
    ],
    ids=["glm53", "glm53-three", "glm53-four", "glm53-eight", "three-indexer-layers"],
)
def test_indexer_template_keeps_each_native_page_in_one_donor(
    usable_parents, latent_count, layer_ids, c8, latent_width, width
):
    names = [f"i{layer}" for layer in layer_ids]
    spec = model(latent_count, names, tuple(names[c8]), latent_width=latent_width)
    layout = pool.DSAResidentBlockLayout(spec, usable_parents)
    assert layout.indexer_blocks_per_bundle == width
    assert layout.latent_blocks_per_bundle == latent_width
    assert spec.bundle_bytes == latent_width * spec.latent_block_bytes
    assert "indexer_placement" not in spec.__dict__
    latent, indexer = layout.physical_planes
    lookup = layout.indexer_lookup
    assert lookup is layout.indexer_lookup and lookup.on_device("cpu") is lookup.host
    assert lookup.host.nbytes == spec.indexer_template_bytes
    assert tuple(lookup.host.shape) == (
        sum(len(sizes) for _, sizes in spec.indexer_pages),
        layout.indexer_blocks_per_bundle,
        2,
    )
    rows = lookup.host.split([len(sizes) for _, sizes in spec.indexer_pages])
    templates = [row.tolist() for row in rows]
    for j, (name, fields) in enumerate(spec.indexer_placement.items()):
        for p, (size, placements) in enumerate(fields):
            assert len(placements) == width
            assert list(placements) == sorted(placements)
            for (donor, pos), (following, next_pos) in zip(placements, placements[1:]):
                if following == donor:
                    assert next_pos == pos + size
            for child, (donor, pos) in enumerate(placements):
                lname, field, capacity = spec.donor_planes[donor]
                assert (
                    latent[lname][field].physical_blocks
                    == (usable_parents + 1) * latent_width
                )
                assert pos % size == 0 and 0 <= pos <= capacity - size
                native = indexer[name][p]
                base, stride = templates[j][p][child]
                for parent in range(usable_parents + 1):  # Include padding.
                    address = native.offset + (base + parent * stride) * size
                    assert (
                        address == latent[lname][field].offset + parent * capacity + pos
                    )
        if len(fields) == 2 and latent_width == 1:
            # These fixtures place every C8 key and its scale in distinct slices.
            assert all(
                key[0] != scale[0] for key, scale in zip(fields[0][1], fields[1][1])
            )


def test_glm53_borrows_pe_for_whole_c8_keys_and_scales():
    from collections import Counter

    names = [f"i{i}" for i in range(22)]
    spec = model(79, names, names[3:19])
    pages = Counter(
        (spec.donor_planes[donor][1], size)
        for fields in spec.indexer_placement.values()
        for size, locations in fields
        for donor, _ in locations
    )
    assert pages == {(0, 32768): 150, (0, 16384): 332, (1, 16384): 68, (1, 256): 400}


def test_one_latent_bundle_must_fit_one_complete_indexer():
    with pytest.raises(ValueError, match="cannot fit"):
        model(1, [f"i{i}" for i in range(5)], ()).blocks_per_bundle(INDEXER)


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
@pytest.mark.parametrize("latent_width", [1, 3])
def test_dense_views_isolate_owners_across_releases(
    latent_count, indexers, c8, latent_width
):
    names = [f"i{i}" for i in range(indexers)]
    model_spec = model(
        latent_count, names, names[:c8], block=4, latent_width=latent_width
    )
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


@pytest.mark.parametrize("latent_width,indexer_width", [(1, 25), (4, 100)])
def test_scheduler_holds_parent_until_last_indexer_child_is_free(
    latent_width, indexer_width
):
    @dataclass
    class Block:
        block_id: int
        ref_cnt: int = 0
        is_null: bool = False

    ns = dict(vars(pool), KVCacheBlock=Block)
    _read_classes("vllm/v1/core/block_pool.py", {"DSASharedLogicalBlockPool"}, ns)
    names = [f"i{i}" for i in range(22)]
    actual = model(79, names, names[:16], latent_width=latent_width)
    allocator = pool.DSASharedBundleAllocator(pool.DSAResidentBlockLayout(actual, 1))
    indexer = ns["DSASharedLogicalBlockPool"](allocator, INDEXER)
    latent = ns["DSASharedLogicalBlockPool"](allocator, LATENT)
    pages = indexer.get_new_blocks(indexer_width)
    assert [p.block_id for p in pages] == list(range(indexer_width, 2 * indexer_width))
    indexer.free_blocks(pages[:-1])
    assert latent.get_num_free_blocks() == 0
    indexer.free_blocks(pages[-1:])
    assert [p.block_id for p in latent.get_new_blocks(1)] == list(
        range(latent_width, 2 * latent_width)
    )
    assert indexer.get_num_free_blocks() == 0
