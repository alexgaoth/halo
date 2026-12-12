"""Tests for the page-parallel native C++ Parquet reader and its load_input_dataset integration."""

from __future__ import annotations

import gc
import hashlib
import multiprocessing
import os
import shutil
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, Features, Value
from datasets.table import InMemoryTable
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.bpe import encoder as bpe_encoder
from halo.data.bpe import parquet as bpe_parquet
from halo.data.pipeline.coordinated_map import scratch_dataset_maps
from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset


def _make_non_native_tokenizer() -> PreTrainedTokenizerFast:
    """WordLevel fast tokenizer not on the native BPE allowlist, exercising forked coordinated_map."""
    vocab = {"<unk>": 0, "<eos>": 1, "alpha": 2, "beta": 3, "gamma": 4, "delta": 5, "row": 6}
    tok_backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tok_backend, eos_token="<eos>", pad_token="<eos>")


def _make_native_qwen2_tokenizer() -> PreTrainedTokenizerFast:
    """Minimal byte-level BPE tokenizer matching Halo's native Qwen2 encoder allowlist."""
    byte_alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {ch: idx for idx, ch in enumerate(byte_alphabet)}
    vocab["<|endoftext|>"] = len(vocab)
    tok_backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok_backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(bpe_encoder.QWEN2_PATTERN, behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False),
        ]
    )
    tok_backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=tok_backend, eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    tok.add_special_tokens({"eos_token": "<|endoftext|>"})
    return tok


def _sample_strings() -> tuple[list[str], list[str]]:
    # Mix empty strings, repeated runs (RLE), high-cardinality strings (bit-packed), UTF-8, and Snappy overlap runs.
    ids = [f"doc-{i:04d}" for i in range(64)]
    texts = (
        ["same-repeated-value"] * 12
        + [""] * 4
        + ["a" * 120, "ab" * 80, "abc" * 60, "abcd" * 50, "abcde" * 40, "abcdefghi" * 30, "0123456789abcdef" * 20]
        + [f"unique row {i} unicode café 日本語 🚀 " + ("xyz" * (i % 9)) for i in range(41)]
    )
    assert len(ids) == len(texts) == 64
    return ids, texts


@pytest.mark.parametrize("page_version", ["1.0", "2.0"])
@pytest.mark.parametrize("compression", ["SNAPPY", "NONE"])
@pytest.mark.parametrize("use_dictionary", [False, True])
@pytest.mark.parametrize("nullable", [True, False])
@pytest.mark.parametrize("num_threads", [1, 4])
def test_native_parquet_decodes_all_supported_formats(
    tmp_path: Path,
    page_version: str,
    compression: str,
    use_dictionary: bool,
    nullable: bool,
    num_threads: int,
):
    """Native reader matches PyArrow across DataPage v1/v2, SNAPPY/UNCOMPRESSED, PLAIN/RLE_DICTIONARY, and threads."""
    ids, texts = _sample_strings()
    # Add a third single-value dictionary column (bit_width == 0) plus a low-cardinality RLE/bit-packed column.
    const_col = ["constant"] * len(ids)
    low_card = ["tag_a", "tag_a", "tag_a", "tag_b", "tag_c", "tag_a", "tag_d", "tag_b"] * (len(ids) // 8)
    schema = pa.schema(
        [
            pa.field("id", pa.string(), nullable=nullable),
            pa.field("text", pa.string(), nullable=nullable),
            pa.field("const", pa.string(), nullable=nullable),
            pa.field("tag", pa.string(), nullable=nullable),
        ]
    )
    expected = pa.table({"id": ids, "text": texts, "const": const_col, "tag": low_card}, schema=schema)
    path = tmp_path / "sample.parquet"
    pq.write_table(
        expected,
        path,
        compression=compression,
        use_dictionary=use_dictionary,
        data_page_version=page_version,
        data_page_size=256,
        write_statistics=True,
    )

    got = bpe_parquet.load_native_parquet_table(str(path), num_threads=num_threads)
    assert got is not None
    assert got.schema == expected.schema
    assert got.column_names == ["id", "text", "const", "tag"]
    assert got.equals(expected)


def test_native_parquet_bit_packed_and_rle_dictionary_runs(tmp_path: Path):
    """Explicitly exercise both RLE runs (repeated >= 8) and bit-packed runs (alternating values) across pages."""
    # Alternating distinct values force bit-packed runs; blocks of 20 identical values force RLE runs.
    distinct = [f"entry-{i:03d}" for i in range(40)]
    values = []
    for rep in range(5):
        values.extend(distinct)
        values.extend([distinct[rep]] * 20)
    values.extend([""] * 16)
    expected = pa.table({"text": pa.array(values, type=pa.string())})
    path = tmp_path / "dict_mix.parquet"
    for page_version in ("1.0", "2.0"):
        pq.write_table(
            expected,
            path,
            compression="SNAPPY",
            use_dictionary=True,
            data_page_version=page_version,
            data_page_size=128,
            write_statistics=True,
        )
        got = bpe_parquet.load_native_parquet_table(str(path), num_threads=4)
        assert got is not None
        assert got.equals(expected)


def test_load_input_dataset_preserves_schema_features_and_fingerprint(tmp_path: Path):
    """load_input_dataset returns exact schema, features, rows, and deterministic path/size/mtime fingerprint."""
    ids, texts = _sample_strings()
    table = pa.table({"id": pa.array(ids, type=pa.string()), "text": pa.array(texts, type=pa.string())})
    path = tmp_path / "fineweb_mini.parquet"
    pq.write_table(table, path, compression="SNAPPY", use_dictionary=True, data_page_size=512)

    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(path), output=str(tmp_path / "out"))
    ds_dict = prepare_dataset_tool.load_input_dataset(args)
    ref = Dataset.from_parquet(str(path))

    train = ds_dict["train"]
    assert isinstance(train.data, InMemoryTable)
    assert train.column_names == ref.column_names == ["id", "text"]
    assert train.features == ref.features == Features({"id": Value("string"), "text": Value("string")})
    assert train["id"] == ref["id"]
    assert train["text"] == ref["text"]

    stat = os.stat(path)
    expected_fp = hashlib.md5(f"{os.path.abspath(path)}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:16]
    assert train._fingerprint == expected_fp

    # Changing mtime changes the deterministic fingerprint.
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    ds_dict_after = prepare_dataset_tool.load_input_dataset(args)
    assert ds_dict_after["train"]._fingerprint != expected_fp


@pytest.mark.parametrize(
    "case",
    [
        "nulls",
        "multi_rg",
        "gzip",
        "zstd",
        "delta_byte_array",
        "non_string_int",
        "large_string",
        "nested_list",
        "nested_struct",
    ],
)
def test_ineligible_parquet_falls_back_without_spawning_compiler(tmp_path: Path, monkeypatch, case: str):
    """Ineligible Parquet files never spawn g++ and fall back to Dataset.from_parquet with identical rows."""
    path = tmp_path / f"{case}.parquet"
    if case == "nulls":
        tbl = pa.table({"id": ["a", "b", "c"], "text": ["hello", None, "world"]})
        pq.write_table(tbl, path, compression="SNAPPY")
    elif case == "multi_rg":
        tbl = pa.table({"id": [str(i) for i in range(20)], "text": [f"row {i}" for i in range(20)]})
        pq.write_table(tbl, path, compression="SNAPPY", row_group_size=5)
    elif case == "gzip":
        tbl = pa.table({"text": ["hello", "world"]})
        pq.write_table(tbl, path, compression="GZIP")
    elif case == "zstd":
        tbl = pa.table({"text": ["hello", "world"]})
        pq.write_table(tbl, path, compression="ZSTD")
    elif case == "delta_byte_array":
        tbl = pa.table({"text": [f"prefix-{i}" for i in range(16)]})
        pq.write_table(tbl, path, compression="SNAPPY", use_dictionary=False, column_encoding="DELTA_BYTE_ARRAY")
    elif case == "non_string_int":
        tbl = pa.table({"id": pa.array([1, 2, 3], type=pa.int64()), "text": ["a", "b", "c"]})
        pq.write_table(tbl, path, compression="SNAPPY")
    elif case == "large_string":
        tbl = pa.table({"text": pa.array(["a", "b", "c"], type=pa.large_string())})
        pq.write_table(tbl, path, compression="SNAPPY")
    elif case == "nested_list":
        tbl = pa.table({"tags": [["a", "b"], ["c"]]})
        pq.write_table(tbl, path, compression="SNAPPY")
    elif case == "nested_struct":
        tbl = pa.table({"meta": [{"k": "v1"}, {"k": "v2"}]})
        pq.write_table(tbl, path, compression="SNAPPY")
    else:
        raise AssertionError(case)

    monkeypatch.setattr(
        bpe_parquet,
        "warm_native_bpe_build",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("warm_native_bpe_build must not run for ineligible file")
        ),
    )
    assert bpe_parquet.load_native_parquet_table(str(path)) is None

    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(path), output=str(tmp_path / "out"))
    ds = prepare_dataset_tool.load_input_dataset(args)["train"]
    assert ds.cache_files, "fallback must return disk-backed Dataset.from_parquet"
    assert len(ds) == pq.ParquetFile(path).metadata.num_rows


def test_missing_gxx_and_test_size_skip_native_reader_without_building(tmp_path: Path, monkeypatch):
    """Missing g++ or non-None test_size skips the native reader without starting any build."""
    path = tmp_path / "eligible.parquet"
    pq.write_table(pa.table({"text": [f"doc {i}" for i in range(20)]}), path, compression="SNAPPY")

    monkeypatch.setattr(
        bpe_parquet,
        "warm_native_bpe_build",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("compiler must not start")),
    )

    # 1. test_size set -> bypasses native reader
    args_split = prepare_dataset_tool.PrepareDatasetArguments(
        input=str(path), output=str(tmp_path / "out_split"), test_size=0.2
    )
    split_ds = prepare_dataset_tool.load_input_dataset(args_split)
    assert set(split_ds) == {"train", "test"}
    assert len(split_ds["train"]) + len(split_ds["test"]) == 20

    # 2. Missing g++ -> bypasses native reader
    real_which = shutil.which
    monkeypatch.setattr(
        bpe_parquet.shutil, "which", lambda name, *a, **k: None if name == "g++" else real_which(name, *a, **k)
    )
    args_plain = prepare_dataset_tool.PrepareDatasetArguments(input=str(path), output=str(tmp_path / "out_plain"))
    plain_ds = prepare_dataset_tool.load_input_dataset(args_plain)["train"]
    assert plain_ds.cache_files
    assert plain_ds["text"] == [f"doc {i}" for i in range(20)]


def test_string_offset_limit_triggers_clean_fallback(tmp_path: Path, monkeypatch):
    """Columns exceeding the 32-bit string byte limit fall back to Dataset.from_parquet."""
    path = tmp_path / "big.parquet"
    pq.write_table(pa.table({"text": ["x" * 100, "y" * 100]}), path, compression="SNAPPY")
    monkeypatch.setattr(bpe_parquet, "_STRING_OFFSET_LIMIT", 150)

    assert bpe_parquet.load_native_parquet_table(str(path)) is None
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(path), output=str(tmp_path / "out"))
    ds = prepare_dataset_tool.load_input_dataset(args)["train"]
    assert ds.cache_files
    assert ds["text"] == ["x" * 100, "y" * 100]


def test_injected_io_error_reaps_compiler_and_staging_dir(tmp_path: Path, monkeypatch):
    """An I/O error while reading the Parquet file aborts the warm build with no orphan processes or staging dirs."""
    path = tmp_path / "io_err.parquet"
    pq.write_table(pa.table({"text": ["hello world"] * 16}), path, compression="SNAPPY")
    cache_dir = tmp_path / "isolated_cache"

    captured_pgids: list[int] = []
    real_read_bytes = Path.read_bytes

    def _failing_read_bytes(self: Path) -> bytes:
        if self == path:
            pending = bpe_encoder._warm_build
            assert pending is not None and pending._pgid is not None
            captured_pgids.append(pending._pgid)
            time.sleep(0.02)
            raise OSError("injected disk read failure")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _failing_read_bytes)
    with pytest.raises(OSError, match="injected disk read failure"):
        bpe_parquet.load_native_parquet_table(str(path), cache_dir=cache_dir)

    assert bpe_encoder._warm_build is None
    assert len(captured_pgids) == 1
    with pytest.raises(ProcessLookupError):
        os.killpg(captured_pgids[0], 0)
    leftover_staging = list(cache_dir.glob(".bpe_build_*")) if cache_dir.exists() else []
    assert leftover_staging == []


def test_single_cold_build_reused_by_tokenize_dataset_and_parity(tmp_path: Path, monkeypatch):
    """load_input_dataset builds the native library once and tokenize_dataset reuses it with exact parity."""
    ids, texts = _sample_strings()
    path = tmp_path / "reuse.parquet"
    pq.write_table(pa.table({"id": ids, "text": texts}), path, compression="SNAPPY", data_page_size=256)

    xdg = tmp_path / "cold_xdg"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    monkeypatch.setattr(bpe_encoder, "_loaded_libs", {})
    monkeypatch.setattr(bpe_encoder, "_encoder_cache", {})

    starts = 0
    real_start = bpe_encoder._PendingBuild.start

    def _count_start(self):
        nonlocal starts
        starts += 1
        return real_start(self)

    monkeypatch.setattr(bpe_encoder._PendingBuild, "start", _count_start)

    tok = _make_native_qwen2_tokenizer()
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(path), output=str(tmp_path / "out"))
    cfg = PreprocessingConfig(model_name_or_path="dummy", mode="text", max_length=64, pack_sequences=True, num_proc=2)

    ds_native = prepare_dataset_tool.load_input_dataset(args)["train"]
    assert isinstance(ds_native.data, InMemoryTable)
    assert starts == 1

    with scratch_dataset_maps(str(tmp_path / "maps_native")):
        tok_native = tokenize_dataset(ds_native, tok, cfg, "train")
    assert starts == 1, "tokenize_dataset must reuse the library built during load_input_dataset"

    ds_ref = Dataset.from_parquet(str(path))
    with scratch_dataset_maps(str(tmp_path / "maps_ref")):
        tok_ref = tokenize_dataset(ds_ref, tok, cfg, "train")
    assert tok_native["input_ids"] == tok_ref["input_ids"]


def test_send_input_dataset_stays_disk_backed_and_non_native_in_memory_parity(tmp_path: Path):
    """Forked _send_input_dataset keeps Parquet loads disk-backed; non-native tokenize_dataset matches on InMemoryTable."""
    path = tmp_path / "fork_check.parquet"
    texts = [f"alpha beta gamma delta row {i}" for i in range(32)]
    pq.write_table(pa.table({"id": [str(i) for i in range(32)], "text": texts}), path, compression="SNAPPY")
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(path), output=str(tmp_path / "out"))

    ctx = multiprocessing.get_context("fork")
    recv_conn, send_conn = ctx.Pipe(duplex=False)
    child = ctx.Process(target=prepare_dataset_tool._send_input_dataset, args=(args, recv_conn, send_conn))
    child.start()
    send_conn.close()
    try:
        received = recv_conn.recv()
    finally:
        recv_conn.close()
        child.join()
    assert child.exitcode == 0
    assert not isinstance(received["train"].data, InMemoryTable)
    assert received["train"].cache_files

    # Non-native tokenizer on InMemoryTable input via forked coordinated_map matches Dataset.from_parquet exactly.
    ds_mem = prepare_dataset_tool.load_input_dataset(args)["train"]
    assert isinstance(ds_mem.data, InMemoryTable)
    non_native_tok = _make_non_native_tokenizer()
    cfg = PreprocessingConfig(model_name_or_path="dummy", mode="text", max_length=64, pack_sequences=True, num_proc=2)
    with scratch_dataset_maps(str(tmp_path / "maps_mem")):
        out_mem = tokenize_dataset(ds_mem, non_native_tok, cfg, "train")
    with scratch_dataset_maps(str(tmp_path / "maps_disk")):
        out_disk = tokenize_dataset(received["train"], non_native_tok, cfg, "train")
    assert out_mem["input_ids"] == out_disk["input_ids"]


def test_malformed_bit_packed_def_level_run_is_rejected(tmp_path: Path):
    """A bit-packed def-level run with an extra trailing group must be rejected rather than decoded."""
    orig_values = ["aaa0", "aaa1", "aaa2", "aaa3", "aaa4", "aaa5", "aaa6", "aaa7x"]
    patched_values = ["aaa0", "aaa1", "aaa2", "aaa3", "aaa4", "aaa5", "aaa6", "aaa7"]
    path = tmp_path / "malformed_def.parquet"
    pq.write_table(
        pa.table({"text": pa.array(orig_values, type=pa.string())}),
        path,
        compression="NONE",
        use_dictionary=False,
        data_page_version="1.0",
        write_statistics=True,
    )

    pf = pq.ParquetFile(path)
    assert bpe_parquet.is_native_parquet_eligible(pf.metadata, pf.schema_arrow)
    data_off = pf.metadata.row_group(0).column(0).data_page_offset

    raw = bytearray(path.read_bytes())
    orig_plain = b"".join(len(s).to_bytes(4, "little") + s.encode("ascii") for s in orig_values)
    val_pos = raw.find(orig_plain, data_off)
    assert val_pos > data_off
    orig_def_len = int.from_bytes(raw[val_pos - 6 : val_pos - 2], "little")
    assert orig_def_len == 2

    # 8 values require at most 1 bit-packed group; header=0x05 encodes 2 groups with a trailing 0x00 group.
    malformed_def = b"\x05\xff\x00"
    patched_plain = b"".join(len(s).to_bytes(4, "little") + s.encode("ascii") for s in patched_values)
    replacement = len(malformed_def).to_bytes(4, "little") + malformed_def + patched_plain
    assert len(replacement) == (val_pos + len(orig_plain)) - (val_pos - 6)
    raw[val_pos - 6 : val_pos + len(orig_plain)] = replacement
    path.write_bytes(bytes(raw))

    pf_patched = pq.ParquetFile(path)
    assert bpe_parquet.is_native_parquet_eligible(pf_patched.metadata, pf_patched.schema_arrow)
    assert bpe_parquet.load_native_parquet_table(str(path), num_threads=1) is None


def test_row_count_at_or_above_offset_limit_is_ineligible(tmp_path: Path, monkeypatch):
    """Parquet files with num_rows >= _STRING_OFFSET_LIMIT are refused before compilation."""
    path = tmp_path / "empty_rows.parquet"
    pq.write_table(pa.table({"text": ["", "", "", ""]}), path, compression="SNAPPY", write_statistics=True)
    pf = pq.ParquetFile(path)
    meta = pf.metadata
    schema = pf.schema_arrow
    assert bpe_parquet.is_native_parquet_eligible(meta, schema)

    class _MetaWithRows:
        def __init__(self, inner, num_rows: int) -> None:
            self._inner = inner
            self.num_rows = num_rows

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    assert not bpe_parquet.is_native_parquet_eligible(_MetaWithRows(meta, 1 << 31), schema)
    assert not bpe_parquet.is_native_parquet_eligible(_MetaWithRows(meta, 1 << 32), schema)

    monkeypatch.setattr(bpe_parquet, "_STRING_OFFSET_LIMIT", 5)
    assert bpe_parquet.is_native_parquet_eligible(meta, schema)

    monkeypatch.setattr(bpe_parquet, "_STRING_OFFSET_LIMIT", 4)
    monkeypatch.setattr(
        bpe_parquet,
        "warm_native_bpe_build",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("compiler must not start")),
    )
    assert not bpe_parquet.is_native_parquet_eligible(meta, schema)
    assert bpe_parquet.load_native_parquet_table(str(path)) is None


def test_decode_batch_frees_data_buffer_when_foreign_buffer_raises(tmp_path: Path, monkeypatch):
    """If the first pa.foreign_buffer call raises, both out_offs and out_data are still freed."""
    path = tmp_path / "leak_check.parquet"
    pq.write_table(pa.table({"text": ["hello", "world", "native", "parquet"]}), path, compression="SNAPPY")

    freed_ptrs: list[int] = []
    real_owner_cls = bpe_parquet._NativeBufOwner

    class _TrackingOwner(real_owner_cls):
        def __del__(self) -> None:
            if self._ptr:
                freed_ptrs.append(self._ptr)
            super().__del__()

    monkeypatch.setattr(bpe_parquet, "_NativeBufOwner", _TrackingOwner)
    monkeypatch.setattr(
        bpe_parquet.pa,
        "foreign_buffer",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("injected foreign_buffer failure")),
    )
    with pytest.raises(RuntimeError, match="injected foreign_buffer failure"):
        bpe_parquet.load_native_parquet_table(str(path), num_threads=1)
    gc.collect()
    assert len(freed_ptrs) == 2
    assert len(set(freed_ptrs)) == 2


def test_cached_fineweb_100k_load_input_dataset_parity(tmp_path: Path):
    """When the 100k FineWeb-Edu sample is cached locally, load_input_dataset matches exact text_sha256 and schema."""
    sample = Path("/root/.cache/huggingface/halo_fineweb_100k.parquet")
    if not sample.is_file():
        pytest.skip("100k FineWeb-Edu sample not cached locally")
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(sample), output=str(tmp_path / "out"))
    ds = prepare_dataset_tool.load_input_dataset(args)["train"]
    assert isinstance(ds.data, InMemoryTable)
    assert len(ds) == 100_000
    assert ds.column_names == ["id", "text"]
    assert ds.features == Features({"id": Value("string"), "text": Value("string")})

    sha = hashlib.sha256()
    for chunk in ds.data.table.column("text").chunks:
        _, obuf, vbuf = chunk.buffers()
        offs = memoryview(obuf).cast("i")
        vmem = memoryview(vbuf)
        for j in range(len(chunk)):
            s, e = offs[j], offs[j + 1]
            sha.update((e - s).to_bytes(8, "little"))
            sha.update(vmem[s:e])
    assert sha.hexdigest() == "387c4828c71b4461d730216b73216f3bd748445a3dada02bd49e5a1d554933c5"


def test_parquet_build_failure_raises_immediately_without_hanging(tmp_path: Path, monkeypatch):
    """A failing Parquet compile raises NativeBuildError promptly in both standalone and overlapped warm builds."""
    src_name, flags = bpe_encoder._PARQUET_TRANSLATION_UNIT
    monkeypatch.setattr(bpe_encoder, "_PARQUET_TRANSLATION_UNIT", (src_name, (*flags, "-fhalo-bad-parquet-flag")))

    # Standalone build_parquet_library fails loudly and cleans up staging dirs.
    t0 = time.monotonic()
    with pytest.raises(bpe_encoder.NativeBuildError, match="fhalo-bad-parquet-flag"):
        bpe_encoder.build_parquet_library(cache_dir=tmp_path / "solo")
    assert time.monotonic() - t0 < 10.0
    assert not list((tmp_path / "solo").glob(".bpe_build_*"))

    # Overlapped warm build (Parquet + BPE) fails wait_parquet immediately without hanging for BPE or forever.
    overlap_dir = tmp_path / "overlap"
    t1 = time.monotonic()
    with pytest.raises(bpe_encoder.NativeBuildError, match="fhalo-bad-parquet-flag"):
        with bpe_encoder.warm_native_bpe_build(cache_dir=overlap_dir, include_parquet=True):
            bpe_encoder.build_parquet_library(cache_dir=overlap_dir)
    assert time.monotonic() - t1 < 10.0
    assert bpe_encoder._warm_build is None
    assert not list(overlap_dir.glob(".bpe_build_*"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
