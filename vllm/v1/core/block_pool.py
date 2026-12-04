# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable, Sequence
from typing import Any

from vllm.distributed.kv_events import (
    MEDIUM_GPU,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVCacheEvent,
)
from vllm.logger import init_logger
from vllm.v1.core.dsa_shared_pool import (
    DSABlockAllocationMode,
    DSASharedBlockOwner,
    DSASharedBundleAllocator,
    PrefillLayerBundlePool,
)
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashList,
    BlockHashListWithBlockSize,
    BlockHashWithGroupId,
    ExternalBlockHash,
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    generate_block_hash_extra_keys,
    get_block_hash,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
)
from vllm.v1.request import Request

logger = init_logger(__name__)


class DSASharedLogicalBlockPool:
    """BlockPool-compatible logical view over a DSA shared bundle allocator."""

    dsa_shared_pool = True

    def __init__(
        self,
        allocator: DSASharedBundleAllocator | PrefillLayerBundlePool,
        owner: DSASharedBlockOwner,
    ) -> None:
        self.allocator = allocator
        self.owner = owner
        self.layout = allocator.layout
        self.enable_caching = False
        self.hash_block_size = 0
        self.num_gpu_blocks = self.layout.row_count(owner)
        self.blocks_per_bundle = self.layout.blocks_per_bundle(owner)
        self.blocks: list[KVCacheBlock] = [
            KVCacheBlock(idx) for idx in range(self.num_gpu_blocks)
        ]
        allocation_mode = (
            DSABlockAllocationMode.PREFILL_CHILD
            if isinstance(allocator, PrefillLayerBundlePool)
            else DSABlockAllocationMode.FULL_PARENT
        )
        for block in self.blocks:
            block.allocation_mode = allocation_mode
        self.null_block = self.blocks[0]
        self.null_block.is_null = True
        if isinstance(allocator, PrefillLayerBundlePool):
            self.null_block.bank_block_ids = (0,) * allocator.bank_count
        self.kv_event_queue: list[KVCacheEvent] = []

    def has_contiguous_blocks(self, num_blocks: int) -> bool:
        return isinstance(self.allocator, DSASharedBundleAllocator) and (
            self.allocator.largest_free_range
            >= self.get_num_bundles_to_allocate(num_blocks)
        )

    def get_new_blocks(
        self, num_blocks: int, *, contiguous: bool = False
    ) -> list[KVCacheBlock]:
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")
        if isinstance(self.allocator, PrefillLayerBundlePool):
            if contiguous:
                raise ValueError("Contiguous scratch allocation requires a decode pool")
            logical_bundle_count = (
                self.allocator.logical_bundle_count_for_blocks(
                    self.owner, num_blocks
                )
            )
            bank_bundle_ids = self.allocator.allocate_banks(
                self.owner, logical_bundle_count
            )
            ret: list[KVCacheBlock] = []
            bank_bundle_blocks = tuple(
                tuple(
                    self.layout.block_ids_for_bundle(self.owner, bundle_id)
                    for bundle_id in bundle_ids
                )
                for bundle_ids in bank_bundle_ids
            )
            for bundle_idx in range(logical_bundle_count):
                for intra_idx in range(self.blocks_per_bundle):
                    bank_block_ids = tuple(
                        bank_bundle_blocks[bank][bundle_idx][intra_idx]
                        for bank in range(self.allocator.bank_count)
                    )
                    for block_id in bank_block_ids:
                        block = self.blocks[block_id]
                        assert block.ref_cnt == 0
                        block.ref_cnt = 1
                    primary = self.blocks[bank_block_ids[0]]
                    primary.bank_block_ids = bank_block_ids
                    ret.append(primary)
            return ret

        bundle_count = self.allocator.bundle_count_for_blocks(
            self.owner, num_blocks
        )
        bundle_ids = (
            self.allocator.allocate(self.owner, bundle_count, contiguous=True)
            if contiguous
            else self.allocator.allocate(self.owner, bundle_count)
        )
        block_ids: list[int] = []
        for bundle_id in bundle_ids:
            block_ids.extend(self.layout.block_ids_for_bundle(self.owner, bundle_id))
        ret = [self.blocks[block_id] for block_id in block_ids]
        for block in ret:
            assert block.ref_cnt == 0
            block.ref_cnt = 1
        return ret

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        if isinstance(self.allocator, PrefillLayerBundlePool):
            self._free_prefill_blocks(ordered_blocks)
            return
        blocks_list = [block for block in ordered_blocks if not block.is_null]
        if not blocks_list:
            return
        affected_bundle_ids: set[int] = set()
        for block in blocks_list:
            if block.ref_cnt <= 0:
                raise ValueError(
                    f"DSA {self.owner.value} block {block.block_id} is already free"
                )
            block.ref_cnt -= 1
            affected_bundle_ids.add(
                self.layout.bundle_id_for_block(self.owner, block.block_id)
            )

        # Logical blocks may become unused across several release calls. The
        # shared allocator owns physical bundles, so return a bundle only after
        # every logical block in it has reached ref_cnt == 0.
        bundle_ids: list[int] = []
        for bundle_id in affected_bundle_ids:
            bundle_blocks = (
                self.blocks[block_id]
                for block_id in self.layout.block_ids_for_bundle(
                    self.owner, bundle_id
                )
            )
            if all(block.ref_cnt == 0 for block in bundle_blocks):
                bundle_ids.append(bundle_id)
        self.allocator.free(self.owner, bundle_ids)

    def _free_prefill_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        blocks_list = [block for block in ordered_blocks if not block.is_null]
        if not blocks_list:
            return
        logical_block_ids = [block.block_id for block in blocks_list]
        if len(logical_block_ids) != len(set(logical_block_ids)):
            raise ValueError(
                f"duplicate DSA {self.owner.value} logical blocks in free: "
                f"{logical_block_ids}"
            )

        # Validate the whole release before mutating any refcount. Otherwise an
        # invalid entry late in the input can leave earlier blocks partially
        # freed even though the operation raises.
        physical_ids = [
            block_id
            for logical_block in blocks_list
            for block_id in (
                logical_block.bank_block_ids or (logical_block.block_id,)
            )
        ]
        if len(physical_ids) != len(set(physical_ids)):
            raise ValueError(
                f"duplicate DSA {self.owner.value} physical blocks in free: "
                f"{physical_ids}"
            )
        for block_id in physical_ids:
            block = self.blocks[block_id]
            if block.ref_cnt <= 0:
                raise ValueError(
                    f"DSA {self.owner.value} block {block.block_id} "
                    "is already free"
                )

        affected_bundle_ids: set[int] = set()
        for block_id in physical_ids:
            block = self.blocks[block_id]
            block.ref_cnt -= 1
            affected_bundle_ids.add(
                self.layout.bundle_id_for_block(
                    self.owner, block.block_id
                )
            )

        # Logical blocks may become unused across several release calls. The
        # shared allocator owns physical bundles, so return a bundle only after
        # every logical block in it has reached ref_cnt == 0.
        bundle_ids: list[int] = []
        for bundle_id in affected_bundle_ids:
            bundle_blocks = (
                self.blocks[block_id]
                for block_id in self.layout.block_ids_for_bundle(
                    self.owner, bundle_id
                )
            )
            if all(block.ref_cnt == 0 for block in bundle_blocks):
                bundle_ids.append(bundle_id)
        self.allocator.free(self.owner, bundle_ids)

    def get_num_bundles_to_allocate(self, num_blocks: int) -> int:
        return self.allocator.bundle_count_for_blocks(self.owner, num_blocks)

    def get_num_free_blocks(self) -> int:
        bundle_count = self.allocator.free_bundle_count
        if isinstance(self.allocator, PrefillLayerBundlePool):
            bundle_count //= self.allocator.bank_count
        return bundle_count * self.blocks_per_bundle

    def get_usage(self) -> float:
        total = self.layout.capacity_bundles
        if total == 0:
            return 0.0
        return 1.0 - (self.allocator.free_bundle_count / total)

    def cache_full_blocks(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("DSA shared pool does not support prefix caching")

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        raise NotImplementedError("DSA shared pool does not support prefix caching")

    def evict_blocks(self, block_ids: set[int]) -> None:
        raise NotImplementedError("DSA shared pool does not support prefix caching")

    def reset_prefix_cache(self) -> bool:
        return True

    def take_events(self) -> list[KVCacheEvent]:
        return []


class BlockHashToBlockMap:
    """
    Cache of blocks that are used for prefix caching. It caches blocks
    from hash directly to a block or multiple blocks
    (i.e. {block_hash: KVCacheBlocks})
    - Mostly block_hash maps to a single KVCacheBlock, and KVCacheBlocks
        would simply be a KVCacheBlock.
    - Otherwise, KVCacheBlocks is a dict from {block_id: KVCacheBlock}

    A cached block is a full block with a block hash that can be used
    for prefix caching.
    The cached block may be used by running requests or in the
    free_block_queue that could potentially be evicted.

    NOTE #1: We currently don't de-duplicate the blocks in the cache,
    meaning that if a block becomes full and is cached, we don't check
    if there is already an identical block in the cache. This is because
    we want to make sure the allocated block IDs won't change so that
    block tables are append-only.
    NOTE #2: The union type is introduced in order to reduce GC costs
    from the inner dict.
    """

    def __init__(self):
        self._cache: dict[
            BlockHashWithGroupId, KVCacheBlock | dict[int, KVCacheBlock]
        ] = {}

    def get_one_block(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
        """
        Gets any block with the given block hash key.
        """
        blocks = self._cache.get(key)
        if blocks is not None:
            if isinstance(blocks, KVCacheBlock):
                return blocks
            if isinstance(blocks, dict):
                return next(iter(blocks.values()))
            self._unexpected_blocks_type(blocks)
        return None

    def insert(self, key: BlockHashWithGroupId, block: KVCacheBlock) -> None:
        """
        Inserts the KVCacheBlock to the cache
        """
        blocks = self._cache.get(key)
        if blocks is None:
            # When key is not found, attach a single block to the key
            self._cache[key] = block
        elif isinstance(blocks, KVCacheBlock):
            # If there's a block with the same key, merge the original block
            # and the new block into a dict
            self._cache[key] = {blocks.block_id: blocks, block.block_id: block}
        elif isinstance(blocks, dict):
            # If it's already a dict, simply insert the block
            blocks[block.block_id] = block
        else:
            self._unexpected_blocks_type(blocks)

    def pop(self, key: BlockHashWithGroupId, block_id: int) -> KVCacheBlock | None:
        """
        Checks if block_hash exists and pop block_id from the cache
        """
        blocks = self._cache.pop(key, None)
        if blocks is None:
            # block_hash not found in the cache
            return None
        # TODO(Jialin): If key is found, block_id should always present
        # in blocks. We currently keep the original behaviour for safety.
        #
        # Will add block_id == blocks.block_id assertion and
        # use del blocks[block_id] instead as followup.
        if isinstance(blocks, KVCacheBlock):
            if blocks.block_id == block_id:
                return blocks
            # If the single block ID doesn't match, we should put the
            # block back (it should happen rarely)
            self._cache[key] = blocks
            return None
        if isinstance(blocks, dict):
            # Try to pop block_id from the block dict, and if dict still
            # contain blocks, put back to the cache.
            block = blocks.pop(block_id, None)
            if len(blocks) > 0:
                self._cache[key] = blocks
            return block
        self._unexpected_blocks_type(blocks)
        return None

    def __len__(self) -> int:
        return len(self._cache)

    def _unexpected_blocks_type(self, blocks: Any) -> None:
        raise AssertionError(f"Invalid KV cache block type {type(blocks)}")


class BlockPool:
    """BlockPool that manages KVCacheBlocks.
    It provides methods to allocate, free and cache the kv cache blocks. The
    free_block_queue stores the free blocks in eviction order to enable
    allocation, free, and cache eviction. The cached_block_hash_to_block
    maps between block hash and cached block to support finding cached blocks
    by their block hash.

    Args:
        num_gpu_blocks: The number of blocks in the pool.
        enable_caching: Whether to enable prefix caching.
        hash_block_size: The block size of which the block hashes are computed.
            The actual block size usually equals hash_block_size, but in cases
            where different KV cache groups have different block sizes, the
            actual block size can be a multiple of hash_block_size.
        enable_kv_cache_events: Whether to enable kv cache events.
        metrics_collector: Optional metrics collector for tracking block residency.
    """

    def __init__(
        self,
        num_gpu_blocks: int,
        enable_caching: bool,
        hash_block_size: int,
        enable_kv_cache_events: bool = False,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ):
        assert isinstance(num_gpu_blocks, int) and num_gpu_blocks > 0
        self.num_gpu_blocks = num_gpu_blocks
        self.enable_caching = enable_caching
        self.hash_block_size = hash_block_size
        # All kv-cache blocks.
        self.blocks: list[KVCacheBlock] = [
            KVCacheBlock(idx) for idx in range(num_gpu_blocks)
        ]
        # Free block queue that constructs and manipulates a doubly linked
        # list of free blocks (including eviction candidates when caching is
        # enabled).
        self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)

        # Cache for block lookup
        self.cached_block_hash_to_block: BlockHashToBlockMap = BlockHashToBlockMap()

        # To represent a placeholder block with block_id=0.
        # The ref_cnt of null_block is not maintained, needs special care to
        # avoid freeing it.
        self.null_block = self.free_block_queue.popleft()
        self.null_block.is_null = True

        self.enable_kv_cache_events = enable_kv_cache_events
        self.kv_event_queue: list[KVCacheEvent] = []

        self.metrics_collector = metrics_collector

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        """Get the cached block by the block hash for each group in
        `kv_cache_group_ids`, or None if cache miss for any group.
        If there are duplicated blocks, we return the first block in the cache.

        Args:
            block_hash: The hash value of the block.
            kv_cache_group_ids: The ids of the KV cache groups.

        Returns:
            The cached blocks if exists, or None.
        """
        cached_blocks = []
        for group_id in kv_cache_group_ids:
            block_hash_with_group_id = make_block_hash_with_group_id(
                block_hash, group_id
            )
            block = self.cached_block_hash_to_block.get_one_block(
                block_hash_with_group_id
            )
            if not block:
                return None
            cached_blocks.append(block)
        return cached_blocks

    def cache_full_blocks(
        self,
        request: Request,
        blocks: list[KVCacheBlock],
        num_cached_blocks: int,
        num_full_blocks: int,
        block_size: int,
        kv_cache_group_id: int,
    ) -> None:
        """Cache a list of full blocks for prefix caching.
        This function takes a list of blocks that will have their block hash
        metadata to be updated and cached. Given a request, it updates the
        metadata for each block and caching it in the
        `cached_block_hash_to_block`.
        The block hashes values are computed by the Request object immediately
        when it is created and when new tokens are appended.

        Args:
            request: The request to cache the blocks.
            blocks: All blocks in the request.
            num_cached_blocks: The number of blocks that are already cached.
            num_full_blocks: The number of blocks that are full and should
                be cached after this function.
            block_size: Number of tokens in each block.
            kv_cache_group_id: The id of the KV cache group.
        """
        if num_cached_blocks >= num_full_blocks:
            return
        new_full_blocks = blocks[num_cached_blocks:num_full_blocks]
        assert len(request.block_hashes) >= num_full_blocks
        if block_size == self.hash_block_size:
            # Common case.
            block_hashes: BlockHashList = request.block_hashes
        else:
            # block_size is a multiple of hash_block_size. This happens when
            # different KV cache groups have different block sizes.
            assert block_size % self.hash_block_size == 0
            # Recalculate block_hashes at the granularity of block_size, using
            # the original block_hashes (at the granularity of hash_block_size).
            block_hashes = BlockHashListWithBlockSize(
                request.block_hashes, self.hash_block_size, block_size
            )

        new_block_hashes = block_hashes[num_cached_blocks:]
        new_hashes: list[ExternalBlockHash] | None = (
            [] if self.enable_kv_cache_events else None
        )
        for i, blk in enumerate(new_full_blocks):
            # Some blocks may be null blocks when enabling sparse attention like
            # sliding window attention, or Mamba models with prefix-caching in
            # align mode. We skip null blocks here.
            if blk.is_null:
                continue
            assert blk.block_hash is None
            block_hash = new_block_hashes[i]

            # Update and added the full block to the cache.
            block_hash_with_group_id = make_block_hash_with_group_id(
                block_hash, kv_cache_group_id
            )
            blk.block_hash = block_hash_with_group_id
            self.cached_block_hash_to_block.insert(block_hash_with_group_id, blk)
            if new_hashes is not None:
                new_hashes.append(maybe_convert_block_hash(block_hash))

        if self.enable_kv_cache_events:
            if num_cached_blocks == 0:
                parent_block_hash: ExternalBlockHash | None = None
            else:
                parent_block_hash = maybe_convert_block_hash(
                    block_hashes[num_cached_blocks - 1]
                )

            # Calculate token range for the blocks being cached
            start_token_idx = num_cached_blocks * block_size
            end_token_idx = num_full_blocks * block_size

            # Generate extra keys for each block individually.
            # Each block may have different extra_keys (e.g., different MM
            # features, or cache_salt only for the first block).
            # Skip null blocks to match the length of new_hashes.
            extra_keys_list: list[tuple[Any, ...] | None] = []
            curr_mm_idx = 0
            for i in range(num_cached_blocks, num_full_blocks):
                if blocks[i].is_null:
                    continue
                block_start = i * block_size
                block_end = block_start + block_size
                extra_keys, curr_mm_idx = generate_block_hash_extra_keys(
                    request, block_start, block_end, curr_mm_idx
                )
                extra_keys_list.append(extra_keys)

            self.kv_event_queue.append(
                BlockStored(
                    block_hashes=new_hashes,
                    parent_block_hash=parent_block_hash,
                    token_ids=request.all_token_ids[start_token_idx:end_token_idx],
                    block_size=block_size,
                    lora_id=request.lora_request.adapter_id
                    if request.lora_request
                    else None,
                    medium=MEDIUM_GPU,
                    lora_name=request.lora_request.name
                    if request.lora_request
                    else None,
                    extra_keys=extra_keys_list if extra_keys_list else None,
                )
            )

    def _contiguous_start(self, num_blocks: int) -> int | None:
        length = 0
        for block in self.blocks:
            if block.prev_free_block is None or block.is_null:
                length = 0
                continue
            length += 1
            if length == num_blocks:
                return block.block_id + 1 - length
        return None

    def has_contiguous_blocks(self, num_blocks: int) -> bool:
        return num_blocks == 0 or self._contiguous_start(num_blocks) is not None

    def get_new_blocks(
        self, num_blocks: int, *, contiguous: bool = False
    ) -> list[KVCacheBlock]:
        """Get new blocks from the free block pool.

        Note that we do not check block cache in this function.

        Args:
            num_blocks: The number of blocks to allocate.

        Returns:
            A list of new block.
        """
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        if contiguous and num_blocks:
            base = self._contiguous_start(num_blocks)
            if base is None:
                raise ValueError(f"No contiguous range for {num_blocks} scratch blocks")
            ret = self.blocks[base : base + num_blocks]
            for block in ret:
                self.free_block_queue.remove(block)
        else:
            ret = self.free_block_queue.popleft_n(num_blocks)

        # In order to only iterate the list once, we duplicated code a bit
        if self.enable_caching:
            for block in ret:
                self._maybe_evict_cached_block(block)
                assert block.ref_cnt == 0
                block.ref_cnt += 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
        else:
            for block in ret:
                assert block.ref_cnt == 0
                block.ref_cnt += 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
        return ret

    def _maybe_evict_cached_block(self, block: KVCacheBlock) -> bool:
        """
        If a block is cached in `cached_block_hash_to_block`, we reset its hash
        metadata and evict it from the cache.

        Args:
            block: The block to evict.

        Returns:
            True if the block is evicted, False otherwise.
        """
        # Clean up metrics tracking first to prevent leaks
        if self.metrics_collector:
            self.metrics_collector.on_block_evicted(block)

        block_hash = block.block_hash
        if block_hash is None:
            # The block doesn't have hash, eviction is not needed
            return False

        if self.cached_block_hash_to_block.pop(block_hash, block.block_id) is None:
            # block not found in cached_block_hash_to_block,
            # eviction is not needed
            return False

        block.reset_hash()

        if self.enable_kv_cache_events:
            # FIXME (Chen): Not sure whether we should return `hash_value`
            # or `(hash_value, group_id)` here. But it's fine now because
            # we disable hybrid kv cache manager when kv cache event is
            # enabled, so there is only one group.
            self.kv_event_queue.append(
                BlockRemoved(
                    block_hashes=[maybe_convert_block_hash(get_block_hash(block_hash))],
                    medium=MEDIUM_GPU,
                )
            )
        return True

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        """Touch a block increases its reference count by 1, and may remove
        the block from the free queue. This is used when a block is hit by
        another request with the same prefix.

        Args:
            blocks: A list of blocks to touch.
        """
        for block in blocks:
            # ref_cnt=0 means this block is in the free list (i.e. eviction
            # candidate), so remove it.
            if block.ref_cnt == 0 and not block.is_null:
                self.free_block_queue.remove(block)
            block.ref_cnt += 1
            if self.metrics_collector:
                self.metrics_collector.on_block_accessed(block)

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        """Free a list of blocks. The blocks should be ordered by their
        eviction priority, where the first block will be evicted first.

        Args:
            ordered_blocks: A list of blocks to free ordered by their eviction
                priority.
        """
        # Materialize the iterable to allow multiple passes.
        blocks_list = list(ordered_blocks)
        for block in blocks_list:
            block.ref_cnt -= 1
        self.free_block_queue.append_n(
            [block for block in blocks_list if block.ref_cnt == 0 and not block.is_null]
        )

    def evict_blocks(self, block_ids: set[int]) -> None:
        """evict blocks from the prefix cache by their block IDs.

        only evicts blocks that are currently cached (have a hash). blocks
        with ref_cnt > 0 are not freed from the block pool, only evicted
        from the prefix cache hash table.

        Args:
            block_ids: Set of block IDs to evict from cache.
        """
        for block_id in block_ids:
            assert block_id < len(self.blocks), (
                f"Invalid block_id {block_id} >= {len(self.blocks)}. "
                f"This indicates a bug in the KV connector - workers should "
                f"only report block IDs that were allocated by the scheduler."
            )
            block = self.blocks[block_id]
            self._maybe_evict_cached_block(block)

    def reset_prefix_cache(self) -> bool:
        """Reset prefix cache. This function may be used in RLHF
        flows to invalid prefix caching after the weights are updated,
        or used for resetting prefix caching status for benchmarking.

        Returns:
            bool: True if the prefix cache is successfully reset,
            False otherwise.
        """
        num_used_blocks = self.num_gpu_blocks - self.get_num_free_blocks()
        if num_used_blocks != 1:  # The null block is always marked as used
            logger.warning(
                "Failed to reset prefix cache because some "
                "blocks (%d) are not freed yet",
                num_used_blocks - 1,
            )
            return False

        # Remove all hashes so that no new blocks will hit.
        self.cached_block_hash_to_block = BlockHashToBlockMap()

        # Remove all hashes from all blocks.
        for block in self.blocks:
            block.reset_hash()

        if self.metrics_collector:
            self.metrics_collector.reset()

        logger.info("Successfully reset prefix cache")

        if self.enable_kv_cache_events:
            self.kv_event_queue.append(AllBlocksCleared())

        return True

    def get_num_free_blocks(self) -> int:
        """Get the number of free blocks in the pool.

        Returns:
            The number of free blocks.
        """
        return self.free_block_queue.num_free_blocks

    def get_usage(self) -> float:
        """Get the KV cache usage.

        Returns:
            The KV cache usage (between 0.0 and 1.0).
        """

        # Subtract 1 to account for null block.
        total_gpu_blocks = self.num_gpu_blocks - 1
        if not total_gpu_blocks:
            return 0
        return 1.0 - (self.get_num_free_blocks() / total_gpu_blocks)

    def take_events(self) -> list[KVCacheEvent]:
        """Atomically takes all events and clears the queue.

        Returns:
            A list of KV cache events.
        """
        if not self.enable_kv_cache_events:
            return []
        events = self.kv_event_queue
        self.kv_event_queue = []
        return events
