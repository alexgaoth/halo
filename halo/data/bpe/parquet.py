"""Page-parallel native C++ Parquet reader for single-row-group flat string files, compiled into its own .so."""

from __future__ import annotations

import ctypes
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Features, Value

from halo.data.bpe.encoder import NativeBuildError, load_parquet_library, warm_native_bpe_build
from halo.hardware import available_cpu_count
from halo.log import warn_once

logger = logging.getLogger(__name__)

_SUPPORTED_CODECS: dict[str, int] = {"UNCOMPRESSED": 0, "SNAPPY": 1}
_SUPPORTED_ENCODINGS = frozenset({"PLAIN", "RLE", "RLE_DICTIONARY", "PLAIN_DICTIONARY"})
_STRING_OFFSET_LIMIT = 1 << 31


class _PageDesc(ctypes.Structure):
    _fields_ = [
        ("payload_offset", ctypes.c_uint64),
        ("compressed_size", ctypes.c_uint32),
        ("uncompressed_size", ctypes.c_uint32),
        ("num_values", ctypes.c_uint32),
        ("def_levels_len", ctypes.c_uint32),
        ("page_version", ctypes.c_uint8),
        ("encoding", ctypes.c_uint8),
        ("is_compressed", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
    ]


class _NativeBufOwner:
    """Owns one malloc-allocated buffer freed via ``halo_parquet_free`` when PyArrow releases its foreign buffer."""

    def __init__(self, free_fn, ptr: int) -> None:
        self._free = free_fn
        self._ptr = ptr

    def __del__(self) -> None:
        if self._ptr:
            self._free(self._ptr)
            self._ptr = 0


def _partition_pages(descs: ctypes.Array, num_pages: int, num_workers: int) -> list[tuple[int, int]]:
    if num_pages <= 1 or num_workers <= 1:
        return [(0, num_pages)] if num_pages > 0 else []
    n_batches = min(num_pages, num_workers)
    prefix = np.empty(num_pages + 1, dtype=np.int64)
    prefix[0] = 0
    for i in range(num_pages):
        prefix[i + 1] = prefix[i] + descs[i].uncompressed_size
    total = int(prefix[num_pages])
    if total == 0:
        cuts = np.linspace(0, num_pages, n_batches + 1, dtype=np.int64)[1:-1]
    else:
        targets = total * np.arange(1, n_batches) / n_batches
        hi = np.minimum(np.searchsorted(prefix, targets, side="right"), num_pages)
        lo = np.maximum(hi - 1, 0)
        cuts = np.where((targets - prefix[lo]) < (prefix[hi] - targets), lo, hi)
    bounds = [0, *cuts.tolist(), num_pages]
    return [(s, e) for s, e in zip(bounds, bounds[1:], strict=False) if s < e]


def is_native_parquet_eligible(meta: pq.FileMetaData, schema: pa.Schema) -> bool:
    """Whether ``meta`` and ``schema`` describe a single-row-group, null-free flat string Parquet file supported by
    the native reader."""
    if (
        meta.num_row_groups != 1
        or meta.num_rows <= 0
        or meta.num_rows >= _STRING_OFFSET_LIMIT
        or meta.num_columns <= 0
    ):
        return False
    if len(schema) != meta.num_columns:
        return False
    rg = meta.row_group(0)
    for i in range(meta.num_columns):
        if schema.field(i).type != pa.string():
            return False
        pq_col = meta.schema.column(i)
        if pq_col.physical_type != "BYTE_ARRAY" or pq_col.max_repetition_level != 0 or pq_col.max_definition_level > 1:
            return False
        cc = rg.column(i)
        if cc.compression not in _SUPPORTED_CODECS:
            return False
        if not set(cc.encodings).issubset(_SUPPORTED_ENCODINGS):
            return False
        if pq_col.max_definition_level > 0:
            stats = cc.statistics
            if stats is None or not stats.has_null_count or stats.null_count != 0:
                return False
    features = Features.from_arrow_schema(schema)
    return all(isinstance(feat, Value) and feat.dtype == "string" for feat in features.values())


def _decode_column(
    lib: ctypes.CDLL,
    file_addr: int,
    file_size: int,
    col_meta: pq.ColumnChunkMetaData,
    max_def: int,
    num_rows: int,
    pool: ThreadPoolExecutor | None,
    num_workers: int,
) -> pa.ChunkedArray | None:
    codec = _SUPPORTED_CODECS[col_meta.compression]
    has_dict = 1 if col_meta.has_dictionary_page else 0
    dict_off = col_meta.dictionary_page_offset if has_dict else 0
    data_off = col_meta.data_page_offset
    chunk_start = min(dict_off, data_off) if has_dict else data_off
    chunk_end = chunk_start + col_meta.total_compressed_size

    pages_ptr = ctypes.c_void_p(0)
    num_pages = ctypes.c_uint32(0)
    dict_data = ctypes.c_void_p(0)
    dict_offs = ctypes.c_void_p(0)
    dict_count = ctypes.c_uint32(0)

    rc = lib.halo_parquet_scan_column(
        file_addr,
        file_size,
        chunk_start,
        chunk_end,
        dict_off,
        has_dict,
        data_off,
        num_rows,
        codec,
        max_def,
        ctypes.byref(pages_ptr),
        ctypes.byref(num_pages),
        ctypes.byref(dict_data),
        ctypes.byref(dict_offs),
        ctypes.byref(dict_count),
    )
    if rc != 0:
        return None

    try:
        n_pages = num_pages.value
        descs = (_PageDesc * n_pages).from_address(pages_ptr.value)
        batches = _partition_pages(descs, n_pages, num_workers)

        def _decode_batch(bounds: tuple[int, int]) -> tuple[pa.Array, int] | None:
            start_page, end_page = bounds
            out_offs = ctypes.c_void_p(0)
            out_data = ctypes.c_void_p(0)
            out_rows = ctypes.c_uint32(0)
            out_bytes = ctypes.c_uint64(0)
            brc = lib.halo_parquet_decode_batch(
                file_addr,
                file_size,
                pages_ptr,
                start_page,
                end_page,
                codec,
                max_def,
                dict_data,
                dict_offs,
                dict_count.value,
                ctypes.byref(out_offs),
                ctypes.byref(out_data),
                ctypes.byref(out_rows),
                ctypes.byref(out_bytes),
            )
            if brc != 0:
                return None
            off_owner = _NativeBufOwner(lib.halo_parquet_free, out_offs.value or 0)
            data_owner = _NativeBufOwner(lib.halo_parquet_free, out_data.value or 0)
            rows = out_rows.value
            nbytes = out_bytes.value
            off_buf = pa.foreign_buffer(out_offs.value, (rows + 1) * 4, base=off_owner)
            data_buf = pa.foreign_buffer(out_data.value, nbytes, base=data_owner) if nbytes > 0 else pa.py_buffer(b"")
            return pa.Array.from_buffers(pa.string(), rows, [None, off_buf, data_buf]), nbytes

        if pool is None or len(batches) <= 1:
            decoded = [_decode_batch(b) for b in batches]
        else:
            decoded = list(pool.map(_decode_batch, batches))
        if any(item is None for item in decoded):
            return None
        total_bytes = sum(item[1] for item in decoded if item is not None)
        if total_bytes >= _STRING_OFFSET_LIMIT:
            return None
        return pa.chunked_array([item[0] for item in decoded if item is not None], type=pa.string())
    finally:
        if pages_ptr.value:
            lib.halo_parquet_free(pages_ptr)
        if dict_data.value:
            lib.halo_parquet_free(dict_data)
        if dict_offs.value:
            lib.halo_parquet_free(dict_offs)


def load_native_parquet_table(
    path: str,
    *,
    num_threads: int | None = None,
    cache_dir: Path | None = None,
) -> pa.Table | None:
    """Decode an eligible local Parquet file into a PyArrow table in parallel, overlapping the native build with
    reading the file. Returns ``None`` when the file is ineligible or falls outside the native decoder's bounds."""
    if shutil.which("g++") is None:
        return None
    try:
        pf = pq.ParquetFile(path)
        meta = pf.metadata
        schema = pf.schema_arrow
    except (OSError, pa.ArrowInvalid):
        return None
    if not is_native_parquet_eligible(meta, schema):
        return None

    with warm_native_bpe_build(cache_dir=cache_dir, include_parquet=True, keep_after_parquet=True):
        raw_bytes = Path(path).read_bytes()
        try:
            lib = load_parquet_library(cache_dir=cache_dir)
        except NativeBuildError as exc:
            warn_once(logger, f"Native Parquet reader unavailable ({exc}); falling back to datasets Parquet loader.")
            return None

    raw_np = np.frombuffer(raw_bytes, dtype=np.uint8)
    file_addr = int(raw_np.ctypes.data)
    file_size = len(raw_bytes)
    rg = meta.row_group(0)
    workers = max(1, num_threads if num_threads is not None else available_cpu_count())

    columns: list[pa.ChunkedArray] = []
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for i in range(meta.num_columns):
            col = _decode_column(
                lib,
                file_addr,
                file_size,
                rg.column(i),
                meta.schema.column(i).max_definition_level,
                meta.num_rows,
                pool,
                workers,
            )
            if col is None:
                return None
            columns.append(col)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    del raw_np, raw_bytes
    return pa.Table.from_arrays(columns, schema=schema)
