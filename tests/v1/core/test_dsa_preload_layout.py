# SPDX-License-Identifier: Apache-2.0
import pytest

from vllm.v1.core.dsa_shared_pool import (
    DSAPreloadLayout,
    dsa_preload_config,
    dsa_scratch_tokens,
)


def test_scratch_limits_and_preload_defaults(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_SFA_PREFETCH_TYPE", "3")
    for key in ("SCRATCH_TOKENS", "PRELOAD_TOKENS", "PRELOAD_MAX_DECODE", "PRELOAD"):
        monkeypatch.delenv("VLLM_ASCEND_SFA_" + key, raising=False)
    assert dsa_scratch_tokens(4096) == 8192
    assert dsa_preload_config() is None
    monkeypatch.setenv("VLLM_ASCEND_SFA_PRELOAD", "1")
    assert dsa_preload_config() == (8192, 256)
    for n in (4096, 4113, 6144, 8192, 10003, 32768):
        monkeypatch.setenv("VLLM_ASCEND_SFA_SCRATCH_TOKENS", str(n))
        assert dsa_scratch_tokens(4096) == n
    for n in (4095, 32769):
        monkeypatch.setenv("VLLM_ASCEND_SFA_SCRATCH_TOKENS", str(n))
        with pytest.raises(ValueError, match="SCRATCH_TOKENS"):
            dsa_scratch_tokens(4096)
    monkeypatch.setenv("VLLM_ASCEND_SFA_PREFETCH_TYPE", "0")
    assert dsa_scratch_tokens(4096) == 4096


@pytest.mark.parametrize("prefetch_type", ["0", "1", "2", None])
def test_non_ring_prefetch_ignores_preload(monkeypatch, prefetch_type):
    if prefetch_type is None:
        monkeypatch.delenv("VLLM_ASCEND_SFA_PREFETCH_TYPE", raising=False)
        monkeypatch.setenv("VLLM_ASCEND_SFA_PREFETCH_HOST_DMA", "1")
    else:
        monkeypatch.setenv("VLLM_ASCEND_SFA_PREFETCH_TYPE", prefetch_type)
    monkeypatch.setenv("VLLM_ASCEND_SFA_PRELOAD", "1")
    monkeypatch.setenv("VLLM_ASCEND_SFA_PRELOAD_TOKENS", "unused")
    monkeypatch.setenv("VLLM_ASCEND_SFA_PRELOAD_MAX_DECODE", "unused")
    assert dsa_preload_config() is None


@pytest.mark.parametrize("ring", [4096, 4113, 6144, 8192, 10003])
@pytest.mark.parametrize("prompt", [1, 127, 8192, 16000, 16384, 24576])
@pytest.mark.parametrize("world", [1, 4])
def test_cold_tail_and_decode_use_same_pages(ring, prompt, world):
    block, bundle = 128, 9
    pages = (ring + block - 1) // block
    origin = (pages + bundle - 1) // bundle * bundle if world > 1 else 0
    offset = max(0, prompt - 8192)
    span = block * world
    layout = DSAPreloadLayout.for_prompt(
        prompt, offset, 256, origin or pages, span, bundle, origin
    )
    assert layout.resident_blocks % bundle == 0
    table = [
        *range(1, layout.ring_blocks + 1),
        *([0] * (layout.tail_column - layout.ring_blocks)),
        *range(layout.ring_blocks + 1, 1 + layout.resident_blocks),
    ]
    bound = layout.planner_boundary
    assert (bound if bound >= 0 else ~bound & 32767) == offset
    shift = ~bound >> 15 if bound < 0 else 0
    for rank in range(world):
        for token in range(offset, prompt + 256):
            if token // block % world != rank:
                continue
            ix = token + shift
            dest = table[origin + ix // span] * block + ix % block
            first_resident = (layout.ring_blocks + 1) * block
            assert dest >= first_resident
            assert (
                dest
                == first_resident
                + (ix // span - (offset + shift) // span) * block
                + ix % block
            )
    assert layout.extra_blocks(prompt + 256, span, len(table), bundle) == 0
    assert (
        layout.extra_blocks((len(table) + bundle + 3) * span, span, len(table), bundle)
        >= bundle
    )
