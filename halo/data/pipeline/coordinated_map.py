"""Rank-coordinated dataset map, filter, whole-dataset transform and pack: the load rank runs each operation to a
deterministic cache file and the others load it back. Set ``HF_DATASETS_CACHE`` to a directory all ranks share."""

import collections
import contextlib
import functools
import hashlib
import inspect
import logging
import os
import queue
import shutil
import types
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import datasets
import multiprocess
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict, Features, load_from_disk
from datasets import fingerprint as hf_fingerprint
from datasets.arrow_writer import ArrowWriter
from datasets.formatting import get_formatter
from datasets.formatting.formatting import LazyBatch
from datasets.table import InMemoryTable
from multiprocess.reduction import ForkingPickler
from trl.data_utils import _pack_bfd, _pack_wrapped

from halo.data.bpe.encoder import ArrowEncodeBufferSlot, Encoder
from halo.data.pipeline.map_cache_key import (
    map_cache_file_name,
    packed_cache_file_name,
    stamp_cache_key,
    transform_cache_name,
)
from halo.data.pipeline.map_column_types import (
    build_pinned_map_fn,
    build_typed_map_fn,
    has_json_columns,
    has_json_leaves,
    merge_retyped_columns,
)
from halo.data.pipeline.rejected_rows import dataset_total_size, is_valid_example, report_rejected_rows
from halo.data.sources.dataset_cache import publish_cached_download
from halo.env import env_int
from halo.hardware import available_cpu_count
from halo.runtime.collectives import broadcast_from_rank0
from halo.runtime.consensus import store_join_recorded_failure
from halo.runtime.filesystem import fs_aware_makedirs, is_fs_load_rank
from halo.runtime.ranks import get_global_rank, get_local_world_size, is_local_main_process

logger = logging.getLogger(__name__)

# Where :func:`scratch_dataset_maps` redirects coordinated operations, for its block.
_scratch_cache_dir: str | None = None
# Map callables inherited across a forked ``datasets`` pool, keyed by ``cache_key``.
_fork_callables: dict[str, Callable] = {}

# The rows TRL's ``pack_dataset`` packs as one unit: its batched map leaves ``batch_size`` at the datasets default.
_PACK_BATCH_ROWS = inspect.signature(Dataset.map).parameters["batch_size"].default
# Rows encoded per native text block before streaming into the on-disk Arrow cache file.
_NATIVE_TEXT_BLOCK_ROWS = 512
# ``Dataset.map`` kwargs the byte-balanced driver handles; anything else falls through to ``Dataset.map``.
_BALANCED_MAP_KWARGS = frozenset(
    {"batched", "batch_size", "features", "remove_columns", "fn_kwargs", "writer_batch_size"}
)
_STRING_TYPES = (pa.types.is_string, pa.types.is_large_string)
_BYTE_LENGTH_TYPES = (*_STRING_TYPES, pa.types.is_binary, pa.types.is_large_binary)
FUSED_PACK_STRATEGIES = frozenset({"bfd", "bfd_split"})


def _pack_wrapped_with_document_lengths(examples: pa.Table, seq_length: int) -> pa.Table:
    """TRL's wrapped pack plus the ``seq_lengths`` its chunks lack: each row's pieces of the source documents, cut at
    document ends and at the chunk edge, summing to the row length."""
    packed = _pack_wrapped(examples, seq_length)
    document_ends = np.cumsum(pc.list_value_length(examples["input_ids"]).to_numpy(zero_copy_only=False))
    total = int(document_ends[-1]) if len(document_ends) else 0
    chunk_starts = np.arange(0, total, seq_length)
    # Unique drops the empty documents' repeated ends.
    cuts = np.unique(np.concatenate(([0], document_ends, chunk_starts, [total])))
    pieces = np.diff(cuts).astype(np.int32)
    row_of_piece = cuts[:-1] // seq_length
    offsets = np.concatenate(([0], np.cumsum(np.bincount(row_of_piece, minlength=len(chunk_starts))))).astype(np.int32)
    lengths = pa.ListArray.from_arrays(offsets, pa.array(pieces, type=pa.int32()))
    return packed.append_column("seq_lengths", lengths)


_TRL_PACKERS = {
    "bfd": functools.partial(_pack_bfd, on_seq_length_overflow="truncate"),
    "bfd_split": functools.partial(_pack_bfd, on_seq_length_overflow="split"),
    "wrapped": _pack_wrapped_with_document_lengths,
}


def dataset_num_proc_override() -> int | None:
    """``None`` while unset; below 1 raises."""
    name = "HALO_DATASET_NUM_PROC"
    override = env_int(name, None)
    if override is not None and override < 1:
        raise ValueError(
            f"{name}={override} is invalid: the num_proc override must be >= 1 "
            f"(use 1 to disable dataset-map multiprocessing)."
        )
    return override


def _resolve_dataset_num_proc() -> int:
    """Three quarters of the CPUs this process may use, at most 64. The load rank runs a coordinated operation while
    its node's other ranks wait and read its cache files back; those ranks compute only on a per-rank key (a
    pre-sharded load), sharing the count then."""
    override = dataset_num_proc_override()
    if override is not None:
        return override
    # max(1, ...): datasets reads 0 as "no multiprocessing" on some paths and rejects it on others.
    return max(1, min(available_cpu_count() * 3 // 4, 64))


DATASET_NUM_PROC = _resolve_dataset_num_proc()


def resolve_map_num_proc(configured: int | None) -> int:
    """Unset means the toolkit default, not 1 worker."""
    return configured or DATASET_NUM_PROC


def _maps_in_workers(num_proc: int | None) -> bool:
    """At 1 or below ``datasets`` gets ``None`` and maps in process."""
    return num_proc is not None and num_proc > 1


def datasets_cache_dir() -> str:
    return os.environ.get("HF_DATASETS_CACHE") or str(datasets.config.HF_DATASETS_CACHE)


def ensure_cache_dir() -> str:
    """COLLECTIVE: :func:`datasets_cache_dir` (inside :func:`scratch_dataset_maps`, its staging dir), so a read-only or
    full volume raises on every rank."""
    cache_dir = _scratch_cache_dir or datasets_cache_dir()
    fs_aware_makedirs(cache_dir, writer_rank=is_local_main_process)
    return cache_dir


def reject_self_capturing_fn(func: Callable, num_proc: int | None, operation: str) -> None:
    """Refuse a bound method as a multi-worker map callable: at ``num_proc > 1`` dill pickles its whole ``self``
    graph to every worker, the model and under EP the unpicklable process groups included."""
    if not _maps_in_workers(num_proc):
        return
    target = func.func if isinstance(func, functools.partial) else func
    if inspect.ismethod(target):
        owner = type(getattr(target, "__self__", None)).__name__
        raise TypeError(
            f"{operation} got the bound method {owner}.{target.__name__} with num_proc={num_proc}. "
            f"Every worker would pickle its `self` — including the model and, under EP, the DeepEP/"
            f"NCCL process groups. Use a module-level function and pass its state via fn_kwargs."
        )


def _uses_fork_start_method() -> bool:
    """Whether ``datasets``'s ``multiprocess.Pool`` forks workers from this process."""
    return multiprocess.get_start_method() == "fork"


def _load_map_callable(payload: bytes | None, cache_key: str) -> Callable:
    """Resolve a :class:`_PickledOnceCallable` in a worker from ``payload`` or ``_fork_callables[cache_key]``."""
    if payload is not None:
        return ForkingPickler.loads(payload)
    inherited = _fork_callables.get(cache_key)
    if inherited is None:
        raise RuntimeError(
            f"Fork-inherited map callable {cache_key!r} is missing from _fork_callables "
            f"(start method={multiprocess.get_start_method(allow_none=True)!r}): the worker did not inherit the "
            f"parent's _worker_map_callable registration. Keep the multiprocess start method consistent across "
            f"_worker_map_callable and pool creation, or construct _PickledOnceCallable with use_fork=False."
        )
    return inherited


class _PickledOnceCallable:
    """A multi-worker map callable that avoids per-task pickling: under ``fork`` workers inherit it from
    ``_fork_callables`` by ``cache_key`` with no payload, and under other start methods it pickles once for every
    worker task. ``cache_key`` rides along so the fingerprint ``datasets`` takes of the reduced tuple changes with the
    cache name."""

    def __init__(self, fn: Callable, fn_kwargs: dict | None, cache_key: str, use_fork: bool = False):
        self._fn = functools.partial(fn, **fn_kwargs) if fn_kwargs else fn
        self._cache_key = cache_key
        self._use_fork = use_fork
        self._payload: bytes | None = None

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)

    def __reduce__(self):
        if self._use_fork:
            return _load_map_callable, (None, self._cache_key)
        if self._payload is None:
            # The pickler the pool's task queue uses, so a worker rebuilds what a per-task pickle would carry.
            self._payload = bytes(ForkingPickler.dumps(self._fn))
        return _load_map_callable, (self._payload, self._cache_key)


@contextlib.contextmanager
def _worker_map_callable(fn: Callable, fn_kwargs: dict | None, cache_key: str):
    """Wrap ``fn`` in :class:`_PickledOnceCallable`, holding ``_fork_callables[cache_key]`` for the block."""
    use_fork = _uses_fork_start_method()
    wrapped = _PickledOnceCallable(fn, fn_kwargs, cache_key, use_fork=use_fork)
    if not use_fork:
        yield wrapped
        return
    previous = _fork_callables.get(cache_key)
    _fork_callables[cache_key] = wrapped._fn
    try:
        yield wrapped
    finally:
        if previous is not None:
            _fork_callables[cache_key] = previous
        else:
            _fork_callables.pop(cache_key, None)


def _remove_columns_by_split(
    dataset: DatasetDict, remove_columns: str | list[str] | None
) -> dict[str, list[str]] | None:
    """Each split's own list where a split lacks a column another split holds, a source's schemas not matching; None
    where the one list fits every split. A column no split holds stays listed, for ``datasets`` to refuse the typo."""
    if not remove_columns:
        return None
    listed = [remove_columns] if isinstance(remove_columns, str) else remove_columns
    held = set().union(*(split.column_names for split in dataset.values()))
    by_split = {
        name: [column for column in listed if column in split.column_names or column not in held]
        for name, split in dataset.items()
    }
    return None if all(len(columns) == len(listed) for columns in by_split.values()) else by_split


def _split_map_work(
    dataset: DatasetDict,
    fns: dict[str, Callable],
    remove_columns: dict[str, str | list[str] | None],
    desc: str | None,
    op_kwargs: dict,
) -> Callable[..., DatasetDict]:
    """``DatasetDict.map`` per split, each with its own function and columns to remove, as
    :func:`coordinated_dataset_operation` work. Not ``Dataset.map``, whose ``on_mixed_types`` default turns a mixed-type
    column into JSON where ``DatasetDict.map`` raises."""
    map_kwargs = {key: value for key, value in op_kwargs.items() if key != "remove_columns"}
    return lambda cache_file_names, **kwargs: DatasetDict(
        {
            name: DatasetDict({name: split}).map(
                fns[name],
                remove_columns=remove_columns[name],
                cache_file_names={name: cache_file_names[name]},
                desc=desc,
                **map_kwargs,
                **kwargs,
            )[name]
            for name, split in dataset.items()
        }
    )


def _operation_work(
    operation: str, dataset: Dataset | DatasetDict, fn: Callable, desc: str | None, op_kwargs: dict
) -> Callable[..., Dataset | DatasetDict]:
    """``datasets``' own map or filter of ``fn`` as :func:`coordinated_dataset_operation` work. A ``DatasetDict`` whose
    splits differ in the columns ``remove_columns`` lists maps per split."""
    if operation == "map" and isinstance(dataset, DatasetDict):
        by_split = _remove_columns_by_split(dataset, op_kwargs.get("remove_columns"))
        if by_split is not None:
            return _split_map_work(dataset, dict.fromkeys(dataset, fn), by_split, desc, op_kwargs)
    run_operation = getattr(dataset, operation)
    return lambda **kwargs: run_operation(fn, desc=desc, **op_kwargs, **kwargs)


def _typed_map_work(
    dataset: Dataset | DatasetDict, fn: Callable, desc: str | None, op_kwargs: dict, operation_name: str
) -> Callable[..., Dataset | DatasetDict]:
    """The map as :func:`coordinated_dataset_operation` work over a dataset with a ``Json``-bearing column: each split
    maps ``fn`` typed by its own such columns (:func:`build_typed_map_fn`), then :func:`merge_retyped_columns`."""
    remove_columns = op_kwargs.get("remove_columns")
    typed = functools.partial(
        build_typed_map_fn,
        fn,
        batched=op_kwargs.get("batched", False),
        writer_batch_size=op_kwargs.get("writer_batch_size"),
        operation=operation_name,
    )
    if isinstance(dataset, Dataset):
        run = _operation_work("map", dataset, typed(dataset.features, remove_columns), desc, op_kwargs)
    else:
        by_split = _remove_columns_by_split(dataset, remove_columns) or dict.fromkeys(dataset, remove_columns)
        fns = {name: typed(split.features, by_split[name]) for name, split in dataset.items()}
        run = _split_map_work(dataset, fns, by_split, desc, op_kwargs)
    return lambda **kwargs: merge_retyped_columns(run(**kwargs), operation_name)


def _column_byte_lengths(dataset: Dataset, column: str) -> np.ndarray:
    lengths = pc.fill_null(pc.binary_length(dataset.data.column(column)), 0).to_numpy(zero_copy_only=False)
    if dataset._indices is not None:
        lengths = lengths[dataset._indices.column("indices").to_numpy(zero_copy_only=False)]
    return lengths


def _cut_prefix_balanced(prefix: np.ndarray, num_shards: int) -> list[int]:
    count = len(prefix) - 1
    total = int(prefix[-1])
    if total == 0:
        cuts = np.linspace(0, count, num_shards + 1, dtype=np.int64)[1:-1]
    else:
        targets = total * np.arange(1, num_shards) / num_shards
        hi = np.minimum(np.searchsorted(prefix, targets, side="right"), count)
        lo = np.maximum(hi - 1, 0)
        cuts = np.where((targets - prefix[lo]) < (prefix[hi] - targets), lo, hi)
    return [0, *cuts.tolist(), count]


def _resolve_balanced_ranges(dataset: Dataset, column: str, num_proc: int) -> list[tuple[int, int]]:
    """Contiguous ``[start, end)`` slices partitioning ``dataset`` into at most ``num_proc`` byte-balanced shards."""
    n, num_shards = len(dataset), min(num_proc, len(dataset))
    if num_shards <= 1:
        return [(0, n)] if n else []
    prefix = np.concatenate(([0], np.cumsum(_column_byte_lengths(dataset, column), dtype=np.int64)))
    bounds = _cut_prefix_balanced(prefix, num_shards)
    return [(s, e) for s, e in zip(bounds, bounds[1:], strict=False) if s < e]


def _resolve_kept_block_bounds(
    dataset: Dataset, column: str, num_proc: int, block_size: int = _PACK_BATCH_ROWS
) -> tuple[np.ndarray, list[tuple[int, int]], int]:
    """``(block_raw_bounds, shard_block_ranges, kept_total)`` partitioning ``dataset`` into byte-balanced block ranges
    cut on multiples of ``block_size`` non-null, non-empty rows."""
    n = len(dataset)
    lengths = _column_byte_lengths(dataset, column)
    kept_positions = np.flatnonzero(lengths > 0)
    kept_total = len(kept_positions)
    if kept_total == 0:
        return np.empty(0, dtype=np.int64), [], 0
    num_blocks = (kept_total + block_size - 1) // block_size
    block_raw_bounds = np.empty(num_blocks + 1, dtype=np.int64)
    block_raw_bounds[0] = 0
    block_raw_bounds[1:num_blocks] = kept_positions[block_size::block_size]
    block_raw_bounds[num_blocks] = n
    num_shards = min(num_proc, num_blocks)
    if num_shards <= 1:
        return block_raw_bounds, [(0, num_blocks)], kept_total
    prefix = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
    block_bounds = _cut_prefix_balanced(prefix[block_raw_bounds], num_shards)
    shard_block_ranges = [
        (b_start, b_end) for b_start, b_end in zip(block_bounds, block_bounds[1:], strict=False) if b_start < b_end
    ]
    return block_raw_bounds, shard_block_ranges, kept_total


def _resolve_kept_block_ranges(
    dataset: Dataset, column: str, num_proc: int, block_size: int = _PACK_BATCH_ROWS
) -> tuple[list[tuple[int, int, int]], int]:
    """``(shards, kept_total)`` partitioning ``dataset`` into byte-balanced ``(start, end, expected_kept)`` slices
    cut on multiples of ``block_size`` non-null, non-empty rows."""
    block_raw_bounds, shard_block_ranges, kept_total = _resolve_kept_block_bounds(
        dataset, column, num_proc, block_size
    )
    shards = [
        (
            int(block_raw_bounds[b_start]),
            int(block_raw_bounds[b_end]),
            min(b_end * block_size, kept_total) - b_start * block_size,
        )
        for b_start, b_end in shard_block_ranges
    ]
    return shards, kept_total


def _extract_text_block(text_col: pa.ChunkedArray, indices: pa.ChunkedArray | None, start: int, end: int) -> pa.Array:
    """Slice ``[start, end)`` of ``text_col`` (respecting ``indices``), drop nulls, and return one contiguous array."""
    block = (
        pc.take(text_col, indices.slice(start, end - start))
        if indices is not None
        else text_col.slice(start, end - start)
    )
    if block.null_count > 0:
        block = pc.drop_null(block)
    if isinstance(block, pa.ChunkedArray):
        return block.chunk(0) if block.num_chunks == 1 else block.combine_chunks()
    return block


def _with_source_format(result: Dataset, source: Dataset) -> Dataset:
    source_format = source.format
    return result.with_format(
        source_format["type"],
        columns=list(result.column_names),
        output_all_columns=source_format["output_all_columns"],
        **source_format["format_kwargs"],
    )


def _write_native_text_cache(
    dataset: Dataset,
    text_column: str,
    encoder: Encoder,
    cache_path: str,
    *,
    features: Features,
    truncate: bool,
    cap: int,
    add_eos: bool,
    eos_id: int | None,
    include_attention_mask: bool,
    num_proc: int,
    block_size: int = _NATIVE_TEXT_BLOCK_ROWS,
) -> None:
    """Encode ``text_column`` in-process on threads and stream batches to ``cache_path`` atomically."""
    n = len(dataset)
    blocks = [(start, min(start + block_size, n)) for start in range(0, n, block_size)]
    text_col = dataset.data.column(text_column)
    indices = dataset._indices.column("indices") if dataset._indices is not None else None
    num_workers = max(1, min(num_proc, len(blocks)))
    tmp_path = f"{cache_path}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    writer = ArrowWriter(path=tmp_path, features=features, writer_batch_size=block_size)
    finalized = False
    try:
        if num_workers == 1:
            slot = ArrowEncodeBufferSlot()
            for start, end in blocks:
                arr = _extract_text_block(text_col, indices, start, end)
                if len(arr) == 0:
                    continue
                table = encoder.encode_arrow_batch(
                    arr,
                    truncate=truncate,
                    cap=cap,
                    add_eos=add_eos,
                    eos_id=eos_id,
                    include_attention_mask=include_attention_mask,
                    buffer_slot=slot,
                )
                if table.num_rows > 0:
                    writer.write_table(table)
                del table
        else:
            max_in_flight = num_workers + 4
            states: queue.LifoQueue[int] = queue.LifoQueue(maxsize=num_workers)
            buffer_pool: queue.LifoQueue[ArrowEncodeBufferSlot] = queue.LifoQueue(maxsize=max_in_flight)
            for _ in range(max_in_flight):
                buffer_pool.put(ArrowEncodeBufferSlot())
            with contextlib.ExitStack() as stack:
                for _ in range(num_workers):
                    states.put(stack.enter_context(encoder.worker_state()))

                def _encode_block(start: int, end: int) -> tuple[pa.Table | None, ArrowEncodeBufferSlot | None]:
                    state = states.get()
                    slot: ArrowEncodeBufferSlot | None = None
                    try:
                        arr = _extract_text_block(text_col, indices, start, end)
                        if len(arr) == 0:
                            return None, None
                        slot = buffer_pool.get()
                        table = encoder.encode_arrow_batch(
                            arr,
                            truncate=truncate,
                            cap=cap,
                            add_eos=add_eos,
                            eos_id=eos_id,
                            include_attention_mask=include_attention_mask,
                            state_handle=state,
                            buffer_slot=slot,
                        )
                        if table.num_rows == 0:
                            del table
                            buffer_pool.put(slot)
                            slot = None
                            return None, None
                        out_slot = slot
                        slot = None
                        return table, out_slot
                    except BaseException:
                        if slot is not None:
                            buffer_pool.put(slot)
                        raise
                    finally:
                        states.put(state)

                with ThreadPoolExecutor(max_workers=num_workers) as pool:
                    pending: collections.deque[Future[tuple[pa.Table | None, ArrowEncodeBufferSlot | None]]] = (
                        collections.deque()
                    )
                    block_iter = iter(blocks)
                    for _ in range(min(max_in_flight, len(blocks))):
                        pending.append(pool.submit(_encode_block, *next(block_iter)))
                    while pending:
                        table, slot = pending.popleft().result()
                        try:
                            next_block = next(block_iter, None)
                            if next_block is not None:
                                pending.append(pool.submit(_encode_block, *next_block))
                            if table is not None:
                                writer.write_table(table)
                                del table
                        finally:
                            if slot is not None:
                                buffer_pool.put(slot)
        writer.finalize()
        finalized = True
        os.replace(tmp_path, cache_path)
    except BaseException:
        if not finalized:
            with contextlib.suppress(Exception):
                writer.close()
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


def _pack_native_shard(
    encoder: Encoder,
    text_col: pa.ChunkedArray,
    indices: pa.ChunkedArray | None,
    block_raw_bounds: np.ndarray,
    b_start: int,
    b_end: int,
    kept_total: int,
    *,
    eos_id: int,
    seq_length: int,
    strategy: str,
) -> pa.Table:
    """Encode and pack ``[b_start, b_end)`` blocks on one thread's cloned native state."""
    tables: list[pa.Table] = []
    slot = ArrowEncodeBufferSlot()
    with encoder.worker_state() as state:
        for b in range(b_start, b_end):
            start = int(block_raw_bounds[b])
            end = int(block_raw_bounds[b + 1])
            expected_kept = min((b + 1) * _PACK_BATCH_ROWS, kept_total) - b * _PACK_BATCH_ROWS
            arr = _extract_text_block(text_col, indices, start, end)
            tables.append(
                encoder.encode_and_pack_arrow_block(
                    arr,
                    eos_id=eos_id,
                    seq_length=seq_length,
                    strategy=strategy,
                    expected_kept=expected_kept,
                    state_handle=state,
                    buffer_slot=slot,
                )
            )
    return tables[0] if len(tables) == 1 else pa.concat_tables(tables)


def _map_balanced_slices(
    slices: dict[str, list[int]],
    rows: Dataset,
    map_fn: Callable,
    batch_size: int | None,
    schema: pa.Schema | None,
    pack_seq_length: int | None = None,
    pack_strategy: str | None = None,
) -> pa.Table:
    """Map each ``[start, end)`` slice of ``rows`` in ``batch_size``-row batches and return one Arrow table,
    packing kept rows in ``_PACK_BATCH_ROWS``-row blocks when ``pack_strategy`` is set."""
    formatter = get_formatter("python", features=rows.features)
    packer = _TRL_PACKERS[pack_strategy] if pack_strategy is not None else None
    expected_counts = slices["expected_kept"] if packer is not None else (None,) * len(slices["start"])
    results: list[pa.Table] = []
    for start, end, expected_kept in zip(slices["start"], slices["end"], expected_counts, strict=True):
        tables: list[pa.Table] = []
        step = batch_size or max(1, end - start)
        for pos in range(start, end, step):
            out = map_fn(LazyBatch(rows[pos : min(pos + step, end)], formatter))
            tbl = out if isinstance(out, pa.Table) else pa.Table.from_pydict(dict(out), schema=schema)
            tables.append(tbl.cast(schema) if schema is not None and tbl.schema != schema else tbl)
        non_empty = [t for t in tables if t.num_rows > 0]
        if non_empty:
            shard = non_empty[0] if len(non_empty) == 1 else pa.concat_tables(non_empty)
        else:
            shard = schema.empty_table() if schema is not None else (tables[0] if tables else pa.table({}))
        if packer is not None:
            if shard.num_rows != expected_kept:
                raise RuntimeError(
                    f"Fused tokenize+pack shard [{start}:{end}] kept {shard.num_rows} rows, expected "
                    f"{expected_kept} from the parent's kept-row mask: pack batch boundaries would diverge."
                )
            if "attention_mask" in shard.column_names:
                shard = shard.drop_columns("attention_mask")
            results.extend(
                packer(shard.slice(offset, _PACK_BATCH_ROWS), pack_seq_length)
                for offset in range(0, shard.num_rows, _PACK_BATCH_ROWS)
            )
        elif shard.num_rows > 0 or not results:
            results.append(shard)
    non_empty = [t for t in results if t.num_rows > 0]
    if non_empty:
        return non_empty[0] if len(non_empty) == 1 else pa.concat_tables(non_empty)
    return results[0] if results else (schema.empty_table() if schema is not None else pa.table({}))


def _find_balanced_map_runner(
    dataset: Dataset | DatasetDict,
    fn: Callable,
    num_proc: int,
    balance_column: str | None,
    op_kwargs: dict,
    fused_pack: tuple[int, str, list[tuple[int, int, int]]] | None = None,
) -> tuple[Dataset, Callable, dict, int] | None:
    """``(driver, worker, driver_kwargs, workers)`` for a byte-balanced map, or ``None`` for ``Dataset.map``."""
    if not (
        balance_column
        and isinstance(dataset, Dataset)
        and _maps_in_workers(num_proc)
        and dataset.cache_files
        and len(dataset)
        and op_kwargs.get("batched")
        and not inspect.iscoroutinefunction(fn)
        and set(op_kwargs).issubset(_BALANCED_MAP_KWARGS)
        and balance_column in dataset.column_names
    ):
        return None
    remove = op_kwargs.get("remove_columns")
    removed = {remove} if isinstance(remove, str) else set(remove or ())
    col_type = dataset.data.column(balance_column).type
    allowed_types = _STRING_TYPES if fused_pack is not None else _BYTE_LENGTH_TYPES
    if removed != set(dataset.column_names) or not any(check(col_type) for check in allowed_types):
        return None
    features, fn_kwargs = op_kwargs.get("features"), op_kwargs.get("fn_kwargs")
    worker_kwargs: dict[str, Any] = {
        "rows": dataset.with_format("arrow"),
        "map_fn": functools.partial(fn, **fn_kwargs) if fn_kwargs else fn,
        "batch_size": op_kwargs.get("batch_size", _PACK_BATCH_ROWS),
        "schema": features.arrow_schema if features is not None else None,
    }
    if fused_pack is not None:
        seq_length, strategy, shards = fused_pack
        if strategy not in FUSED_PACK_STRATEGIES or not shards:
            return None
        driver = Dataset.from_dict(
            {
                "start": [s for s, _, _ in shards],
                "end": [e for _, e, _ in shards],
                "expected_kept": [k for _, _, k in shards],
            }
        )
        worker = functools.partial(
            _map_balanced_slices, **worker_kwargs, pack_seq_length=seq_length, pack_strategy=strategy
        )
        driver_kwargs: dict[str, Any] = {
            "batched": True,
            "batch_size": 1,
            "remove_columns": ["start", "end", "expected_kept"],
        }
        if op_kwargs.get("writer_batch_size") is not None:
            driver_kwargs["writer_batch_size"] = op_kwargs["writer_batch_size"]
        return driver, worker, driver_kwargs, max(1, min(num_proc, len(shards)))

    ranges = _resolve_balanced_ranges(dataset, balance_column, num_proc)
    driver = Dataset.from_dict({"start": [s for s, _ in ranges], "end": [e for _, e in ranges]})
    worker = functools.partial(_map_balanced_slices, **worker_kwargs)
    driver_kwargs = {"batched": True, "batch_size": 1, "remove_columns": ["start", "end"]}
    driver_kwargs.update({k: op_kwargs[k] for k in ("features", "writer_batch_size") if op_kwargs.get(k) is not None})
    return driver, worker, driver_kwargs, max(1, min(num_proc, len(ranges)))


def _cached_map_or_filter(
    operation: str,
    dataset: Dataset | DatasetDict,
    fn: Callable,
    desc: str | None,
    num_proc: int,
    op_kwargs: dict,
    cache_key_extras: dict | None = None,
    balance_column: str | None = None,
    fused_pack: tuple[int, str, list[tuple[int, int, int]]] | None = None,
) -> Dataset | DatasetDict:
    """Shared body of the map and filter seams, so they cannot drift on which kwargs they refuse, which callables they
    reject or what enters the cache name."""
    operation_name = f"{operation} operation ({desc})" if desc else f"{operation} operation"
    # Execution knobs coordinated_dataset_operation sets itself: the on-disk cache is the cross-rank transport.
    owned = sorted(set(op_kwargs) & {"keep_in_memory", "load_from_cache_file"})
    if owned:
        raise TypeError(
            f"{operation_name} does not accept {owned}: coordinated dataset operations own these "
            f"execution knobs, so the value would be ignored. Drop them; the worker count is the "
            f"op's own num_proc parameter."
        )
    reject_self_capturing_fn(fn, num_proc, operation_name)
    # A map given ``features`` types every column by them.
    pinned = op_kwargs.get("features") if operation == "map" else None
    json_typed = operation == "map" and pinned is None and has_json_columns(dataset)
    json_pinned = pinned is not None and has_json_leaves(pinned)
    cache_file_name = map_cache_file_name(
        operation,
        fn,
        dataset,
        desc,
        op_kwargs,
        cache_key_extras=cache_key_extras,
        json_typed=json_typed or json_pinned,
    )

    target = dataset
    if operation == "map" and not json_typed and not json_pinned:
        balanced = _find_balanced_map_runner(dataset, fn, num_proc, balance_column, op_kwargs, fused_pack=fused_pack)
        if balanced is not None:
            target, fn, op_kwargs, num_proc = balanced
    if fused_pack is not None and target is dataset:
        raise ValueError(
            f"Fused tokenize+pack was requested for {operation_name}, but the dataset or map arguments "
            "do not satisfy the balanced runner's preconditions."
        )

    # Wrapped after the naming, which reads the bare callable's source and closure. A coroutine function stays bare:
    # datasets' map and filter pick their async path off the callable they are handed.
    if _maps_in_workers(num_proc) and not inspect.iscoroutinefunction(fn):
        callable_scope = _worker_map_callable(fn, op_kwargs.pop("fn_kwargs", None), cache_file_name)
    else:
        callable_scope = contextlib.nullcontext(fn)

    with callable_scope as map_fn:
        if json_typed:
            work = _typed_map_work(target, map_fn, desc, op_kwargs, operation_name)
        else:
            if json_pinned:
                map_fn = build_pinned_map_fn(map_fn, pinned, batched=op_kwargs.get("batched", False))
            work = _operation_work(operation, target, map_fn, desc, op_kwargs)

        return coordinated_dataset_operation(
            work,
            dataset=dataset,
            operation_name=operation_name,
            num_proc=num_proc,
            cache_file_name=cache_file_name,
        )


def supports_native_text_map(dataset: Dataset | DatasetDict, column: str) -> bool:
    """Whether ``dataset`` qualifies for in-process threaded native raw-text tokenization on ``column``."""
    if not (isinstance(dataset, Dataset) and len(dataset) and column in dataset.column_names):
        return False
    return any(check(dataset.data.column(column).type) for check in _STRING_TYPES)


def supports_native_fused_text_pack(dataset: Dataset | DatasetDict, column: str, strategy: str) -> bool:
    """Whether ``dataset`` qualifies for in-process native fused raw-text encoding and ``strategy`` packing."""
    return strategy in FUSED_PACK_STRATEGIES and supports_native_text_map(dataset, column)


def supports_fused_text_pack(dataset: Dataset | DatasetDict, column: str, num_proc: int, strategy: str) -> bool:
    """Whether ``dataset`` qualifies for single-pool fused batched map and ``strategy`` packing on ``column``."""
    return (
        _maps_in_workers(num_proc)
        and bool(getattr(dataset, "cache_files", None))
        and supports_native_fused_text_pack(dataset, column, strategy)
    )


def coordinated_map(
    dataset: Dataset | DatasetDict,
    map_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    cache_key_extras: dict | None = None,
    *,
    balance_column: str | None = None,
    **map_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a deterministically-cached ``dataset.map``; ``cache_key_extras`` keys the output-affecting tunables
    the function's source and closure do not show. ``balance_column`` shards a disk-backed batched map by its bytes."""
    return _cached_map_or_filter(
        "map", dataset, map_fn, desc, num_proc, map_kwargs, cache_key_extras, balance_column=balance_column
    )


def coordinated_native_text_map(
    dataset: Dataset,
    map_fn: Callable,
    *,
    text_column: str,
    native_encoder: Encoder,
    features: Features,
    truncate: bool,
    cap: int,
    add_eos: bool,
    eos_id: int | None,
    include_attention_mask: bool,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    cache_key_extras: dict | None = None,
) -> Dataset:
    """COLLECTIVE: encode ``text_column`` in-process on threads into one deterministically-cached Arrow file under the
    datasets cache, matching :func:`coordinated_map`'s cache reuse, multi-rank, format and schema contracts."""
    operation_name = f"map operation ({desc})" if desc else "map operation"
    cache_dir = ensure_cache_dir()
    native_extras = {
        **(cache_key_extras or {}),
        "native_text_map": True,
        "text_column": text_column,
        "truncate": truncate,
        "cap": cap,
        "add_eos": add_eos,
        "eos_id": eos_id,
        "include_attention_mask": include_attention_mask,
    }
    cache_file_name = map_cache_file_name(
        "map", map_fn, dataset, desc, {"features": features}, cache_key_extras=native_extras
    )
    cache_path = os.path.join(cache_dir, cache_file_name)
    # Followers run concurrently across local ranks, so each takes its share of threads as in the forked path.
    effective_proc = max(1, num_proc // get_local_world_size()) if not is_fs_load_rank() else num_proc

    def _run_native() -> Dataset:
        if not os.path.exists(cache_path):
            _write_native_text_cache(
                dataset,
                text_column,
                native_encoder,
                cache_path,
                features=features,
                truncate=truncate,
                cap=cap,
                add_eos=add_eos,
                eos_id=eos_id,
                include_attention_mask=include_attention_mask,
                num_proc=effective_proc,
            )
        return Dataset.from_file(cache_path)

    result = run_load_rank_first(_run_native, operation_name)
    result = _with_source_format(result, dataset)
    stamp_cache_key(result, cache_file_name)
    return result


def coordinated_map_and_pack(
    dataset: Dataset,
    map_fn: Callable,
    *,
    balance_column: str,
    seq_length: int,
    strategy: str,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    cache_key_extras: dict | None = None,
    native_encoder: Encoder | None = None,
    eos_id: int | None = None,
    **map_kwargs,
) -> tuple[Dataset | None, int]:
    """COLLECTIVE: fuse a byte-balanced batched map with ``strategy`` packing in one worker pool or in-process
    threads when ``native_encoder`` is given. Returns ``(packed, kept_total)`` with ``packed=None`` when every
    source row is null or empty."""
    if strategy not in FUSED_PACK_STRATEGIES:
        raise ValueError(f"Fused tokenize+pack supports only {sorted(FUSED_PACK_STRATEGIES)}, got {strategy!r}.")
    fused_extras = {
        **(cache_key_extras or {}),
        "pack_sequences": True,
        "packing_strategy": strategy,
        "max_length": seq_length,
        "fused_pack": True,
    }
    if native_encoder is not None:
        if eos_id is None:
            raise ValueError("eos_id must be provided for native fused tokenize+pack.")
        # Followers run concurrently across local ranks, so each takes its share of threads as in the forked path.
        effective_proc = max(1, num_proc // get_local_world_size()) if not is_fs_load_rank() else num_proc
        block_raw_bounds, shard_block_ranges, kept_total = _resolve_kept_block_bounds(
            dataset, balance_column, effective_proc
        )
        if kept_total == 0:
            return None, 0
        operation_name = f"map operation ({desc})" if desc else "map operation"
        cache_key = map_cache_file_name("map", map_fn, dataset, desc, map_kwargs, cache_key_extras=fused_extras)
        fingerprint = hashlib.md5(cache_key.encode()).hexdigest()[:16]

        def _run_native() -> Dataset:
            text_col = dataset.data.column(balance_column)
            indices = dataset._indices.column("indices") if dataset._indices is not None else None
            num_workers = max(1, min(effective_proc, len(shard_block_ranges)))
            if num_workers == 1:
                b_start, b_end = shard_block_ranges[0]
                table = _pack_native_shard(
                    native_encoder,
                    text_col,
                    indices,
                    block_raw_bounds,
                    b_start,
                    b_end,
                    kept_total,
                    eos_id=eos_id,
                    seq_length=seq_length,
                    strategy=strategy,
                )
            else:
                with ThreadPoolExecutor(max_workers=num_workers) as pool:
                    futures = [
                        pool.submit(
                            _pack_native_shard,
                            native_encoder,
                            text_col,
                            indices,
                            block_raw_bounds,
                            b_start,
                            b_end,
                            kept_total,
                            eos_id=eos_id,
                            seq_length=seq_length,
                            strategy=strategy,
                        )
                        for b_start, b_end in shard_block_ranges
                    ]
                    shard_tables = [future.result() for future in futures]
                table = shard_tables[0] if len(shard_tables) == 1 else pa.concat_tables(shard_tables)
            # Supplying the deterministic fingerprint avoids hashing the full in-memory Arrow table in Python.
            return Dataset(InMemoryTable(table), fingerprint=fingerprint)

        packed = run_load_rank_first(_run_native, operation_name)
        packed = _with_source_format(packed, dataset)
        stamp_cache_key(packed, cache_key)
        return packed, kept_total

    shards, kept_total = _resolve_kept_block_ranges(dataset, balance_column, num_proc)
    if kept_total == 0:
        return None, 0
    packed = _cached_map_or_filter(
        "map",
        dataset,
        map_fn,
        desc,
        num_proc,
        map_kwargs,
        fused_extras,
        balance_column=balance_column,
        fused_pack=(seq_length, strategy, shards),
    )
    return _with_source_format(packed, dataset), kept_total


def coordinated_filter(
    dataset: Dataset | DatasetDict,
    filter_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    **filter_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a deterministically-cached ``dataset.filter``."""
    return _cached_map_or_filter("filter", dataset, filter_fn, desc, num_proc, filter_kwargs)


def _run_or_record(work: Callable[[], Any], label: str) -> tuple[Any, BaseException | None]:
    """``(result, failure)``, any ``BaseException`` recorded: a rank-local raise would strand the peers in the join
    that follows, which raises it on every rank."""
    logger.info(f"{label}...")
    try:
        result = work()
    except BaseException as e:
        return None, e
    logger.info(f"{label} completed")
    return result, None


def _reject_operation_failure(failure: BaseException | None, operation_name: str) -> None:
    """COLLECTIVE (store join): the failing rank re-raises its own exception, whose type callers rely on, the peers a
    ``RuntimeError`` with the cause. The store carries the join, since peers wait out the writer's whole map."""
    store_join_recorded_failure("dataset_op", failure, f"Dataset operation {operation_name!r}")


def run_load_rank_first(work: Callable[[], Any], operation_name: str) -> Any:
    """COLLECTIVE (two store joins): run ``work`` on the load rank first, then every other rank, for work whose first
    run fills a cache. A failure in either phase raises on every rank. Never call it inside a main-first block, which
    would hold the peers outside both joins."""
    global_rank = get_global_rank()
    is_main = is_fs_load_rank()
    result, failure = None, None
    if is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Main (rank {global_rank})")
    _reject_operation_failure(failure, operation_name)
    if not is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Rank {global_rank} from the main rank's output")
    _reject_operation_failure(failure, operation_name)
    return result


def coordinated_dataset_operation(
    operation_fn: Callable,
    dataset: Dataset | DatasetDict,
    operation_name: str,
    num_proc: int | None,
    cache_file_name: str,
) -> Dataset | DatasetDict:
    """COLLECTIVE: run a dataset op under :func:`run_load_rank_first` into ``cache_file_name``, which other ranks load.
    In a main-first block ``ensure_cache_dir``'s barrier would run on the main rank alone, skewing the store joins."""
    cache_dir = ensure_cache_dir()

    # A follower computes only on a per-rank key, when all the node's followers map at once, so each takes its share.
    if _maps_in_workers(num_proc) and not is_fs_load_rank():
        num_proc = max(1, num_proc // get_local_world_size())
    # None, not 1: HF still spawns a subprocess at num_proc=1.
    effective_num_proc = num_proc if _maps_in_workers(num_proc) else None
    operation_kwargs = {"num_proc": effective_num_proc, "load_from_cache_file": True}

    if isinstance(dataset, DatasetDict):
        split_cache_names = {split: cache_file_name.replace(".arrow", f"_{split}.arrow") for split in dataset}
        operation_kwargs["cache_file_names"] = {
            split: os.path.join(cache_dir, name) for split, name in split_cache_names.items()
        }
    else:
        operation_kwargs["cache_file_name"] = os.path.join(cache_dir, cache_file_name)

    result = run_load_rank_first(functools.partial(operation_fn, **operation_kwargs), operation_name)

    # HF's _fingerprint/cache_files diverge between writer and loader ranks, so stamp a rank-stable key.
    if isinstance(dataset, DatasetDict):
        for split, split_ds in result.items():
            stamp_cache_key(split_ds, split_cache_names[split])
    else:
        stamp_cache_key(result, cache_file_name)

    return result


@contextlib.contextmanager
def scratch_dataset_maps(staging_dir: str):
    """Every map inside the block writes under ``staging_dir``, removed on exit, including maps that would otherwise
    sit in the process-lifetime ``$TMPDIR/hf_datasets-*`` (``datasets`` has no setting, so its module-level holder is
    swapped). For work no later run re-reads, done by one process: other ranks would key elsewhere."""
    global _scratch_cache_dir
    caching = datasets.is_caching_enabled()
    held_temp_dir, held_cache_dir = hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES, _scratch_cache_dir
    os.makedirs(staging_dir)
    hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = types.SimpleNamespace(name=staging_dir)
    _scratch_cache_dir = staging_dir
    datasets.disable_caching()
    try:
        yield
    finally:
        if caching:
            datasets.enable_caching()
        hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = held_temp_dir
        _scratch_cache_dir = held_cache_dir
        try:
            shutil.rmtree(staging_dir)
        except OSError as exc:  # never in place of the block's own error
            logger.warning(f"Could not remove the dataset-preparation staging directory {staging_dir}: {exc}")


def coordinated_dataset_transform(
    dataset: Dataset,
    transform: Callable[[], Dataset],
    operation_name: str,
    cache_key_extras: dict,
) -> Dataset:
    """COLLECTIVE: run a transform that cannot take a cache file (TRL's ``_prepare_dataset``, whose maps key random
    fingerprints) once per filesystem scope, publishing it for other ranks and later runs. ``transform`` runs on the
    load rank alone, so it issues no collective."""
    run_token = broadcast_from_rank0(uuid.uuid4().hex)
    target = os.path.join(
        ensure_cache_dir(), transform_cache_name(operation_name, dataset, cache_key_extras, run_token)
    )

    def prepare_into(tmp_path: str) -> None:
        # Named like the publish's own temp dirs, so its stale-publish reaper collects one a crash left.
        with scratch_dataset_maps(f"{target}.tmp-{uuid.uuid4().hex}"):
            transform().save_to_disk(tmp_path)

    def publish_and_load() -> Dataset:
        publish_cached_download(
            target,
            f"{target}.lock",
            operation_name,
            prepare_into,
            live_fingerprint=None,
            fresh_fingerprint=lambda: None,
        )
        return load_from_disk(target)

    result = run_load_rank_first(publish_and_load, operation_name)
    stamp_cache_key(result, os.path.basename(target))
    return result


def coordinated_map_and_filter(
    dataset: Dataset | DatasetDict,
    process_fn: Callable,
    filter_field: str = "input_ids",
    num_proc: int = DATASET_NUM_PROC,
    remove_columns: list[str] | None = None,
    desc: str | None = None,
    cache_key_extras: dict | None = None,
    **map_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: :func:`coordinated_map`, given ``map_kwargs`` too, then a filter dropping the rejection rows."""
    original_size = dataset_total_size(dataset)

    processed = coordinated_map(
        dataset,
        process_fn,
        desc=desc,
        num_proc=num_proc,
        remove_columns=remove_columns,
        cache_key_extras=cache_key_extras,
        **map_kwargs,
    )

    filtered = coordinated_filter(
        processed,
        functools.partial(is_valid_example, filter_field=filter_field),
        desc=f"filtering rejected {filter_field}",
        num_proc=num_proc,
    )

    report_rejected_rows(original_size, dataset_total_size(filtered), f"processing (checked via {filter_field})")
    return filtered


def _pack_batches(batch_starts: pa.Table, rows: Dataset, seq_length: int, strategy: str) -> pa.Table:
    """Packed rows of each ``_PACK_BATCH_ROWS``-row batch from a ``batch_start``, packed alone as in TRL's map."""
    packer = _TRL_PACKERS[strategy]
    starts = batch_starts.column("batch_start").to_pylist()
    return pa.concat_tables([packer(rows[start : start + _PACK_BATCH_ROWS], seq_length) for start in starts])


def coordinated_pack(
    dataset: Dataset,
    seq_length: int,
    strategy: str = "bfd",
    split: str = "train",
    num_proc: int = DATASET_NUM_PROC,
) -> Dataset:
    """COLLECTIVE: TRL's ``pack_dataset`` into a deterministic cache file the other ranks reuse. Workers pack whole
    batches, so rows match TRL's single-process pack at any worker count. The packed rows carry no ``attention_mask``:
    the packing collator builds its own and drops it."""
    if strategy not in _TRL_PACKERS:
        raise ValueError(f"Invalid packing strategy {strategy!r}: TRL packs with one of {sorted(_TRL_PACKERS)}.")
    operation_name = f"packing the {split} split"
    documents = dataset.remove_columns("attention_mask") if "attention_mask" in dataset.column_names else dataset
    # Wrapped rows once packed without ``seq_lengths``: a distinct name never serves those.
    cache_strategy = "wrapped_documents" if strategy == "wrapped" else strategy
    cache_file_name = packed_cache_file_name(documents, cache_strategy, seq_length, split)
    # Workers split the map's input contiguously at any boundary, so its rows are the batches, never the documents.
    batch_starts = Dataset.from_dict({"batch_start": list(range(0, len(dataset), _PACK_BATCH_ROWS))})
    num_proc = max(1, min(num_proc, len(batch_starts)))  # no idle worker, and no datasets warning about one
    pack = functools.partial(
        _pack_batches, rows=documents.with_format("arrow"), seq_length=seq_length, strategy=strategy
    )
    pack_scope = (
        _worker_map_callable(pack, None, cache_file_name)
        if _maps_in_workers(num_proc)
        else contextlib.nullcontext(pack)
    )
    with pack_scope as pack_fn:

        def pack_rows(**operation_kwargs) -> Dataset:
            if not len(dataset):  # inside the work, so a rank's empty shard raises on every rank
                raise ValueError(f"Cannot pack the {split} split: it has no rows.")
            return batch_starts.with_format("arrow").map(
                pack_fn,
                batched=True,
                batch_size=1,
                remove_columns=["batch_start"],
                desc=operation_name,
                **operation_kwargs,
            )

        packed = coordinated_dataset_operation(
            pack_rows,
            dataset=dataset,
            operation_name=operation_name,
            num_proc=num_proc,
            cache_file_name=cache_file_name,
        )
    # TRL's own restore: the input's format, its format columns joined by the ones the packer added.
    source_format = documents.format
    added = [name for name in packed.column_names if name not in documents.column_names]
    return packed.with_format(
        source_format["type"],
        columns=source_format["columns"] + added,
        output_all_columns=source_format["output_all_columns"],
        **source_format["format_kwargs"],
    )
