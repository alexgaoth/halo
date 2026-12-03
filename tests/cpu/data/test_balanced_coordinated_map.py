#!/usr/bin/env python
"""Byte-balanced contiguous worker shards for ``coordinated_map``: parity with the unbalanced path, shard balance
on skewed and indexed datasets, fallback cases, small/empty edge cases, and cache reuse."""

from pathlib import Path

import pyarrow as pa
import pytest
from datasets import Dataset, DatasetDict, Features, List, Value
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

import halo.data.pipeline.coordinated_map as coordinated_map_mod
from halo.data.pipeline.coordinated_map import _resolve_balanced_ranges, coordinated_map
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR, map_cache_file_name
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset

_PINNED_FEATURES = Features({"lengths": List(Value("int32"))})


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_cache"))


def _save_and_load(dataset: Dataset, path: Path) -> Dataset:
    dataset.save_to_disk(str(path))
    reloaded = Dataset.load_from_disk(str(path))
    assert reloaded.cache_files, "test setup: reloaded dataset must be disk-backed"
    return reloaded


def _skewed_texts() -> list[str | None]:
    """Long multi-byte documents clustered at the start, short docs, empty strings and None at the end."""
    heavy = [f"doc-{i} " + ("αβγδε " * 320) for i in range(36)]
    mixed: list[str | None] = ["", None, "short", "tiny", ""]
    light = [f"small-{i}" for i in range(180)]
    return heavy + mixed + light


def _encode_lengths(batch: dict[str, list]) -> dict[str, list[list[int]]]:
    """Batched map that drops empty/None texts and emits per-word UTF-8 byte lengths."""
    out: list[list[int]] = []
    for text in batch["text"]:
        if isinstance(text, str) and text:
            out.append([len(part.encode("utf-8")) for part in text.split()])
    return {"lengths": out}


def _add_byte_count(batch: dict[str, list]) -> dict[str, list[int]]:
    """Batched map keeping source columns and adding a column."""
    return {"byte_len": [len(t.encode("utf-8")) if isinstance(t, str) else 0 for t in batch["text"]]}


def _record_and_encode(batch: dict[str, list], marker_file: str) -> dict[str, list[list[int]]]:
    Path(marker_file).write_text("ran")
    return _encode_lengths(batch)


def _byte_len(value: object) -> int:
    return len(value.encode("utf-8")) if isinstance(value, str) else 0


def _assert_valid_ranges(ranges: list[tuple[int, int]], n: int, max_shards: int) -> None:
    assert 0 < len(ranges) <= max_shards
    assert ranges[0][0] == 0
    assert ranges[-1][1] == n
    covered: list[int] = []
    for i, (start, end) in enumerate(ranges):
        assert start < end
        if i > 0:
            assert start == ranges[i - 1][1]
        covered.extend(range(start, end))
    assert covered == list(range(n))


@pytest.mark.parametrize("num_proc", [2, 3, 4])
def test_balanced_ranges_are_contiguous_complete_and_byte_balanced(tmp_path, num_proc):
    texts = _skewed_texts()
    ds = _save_and_load(Dataset.from_dict({"text": texts}), tmp_path / "skewed")

    ranges = _resolve_balanced_ranges(ds, "text", num_proc)
    _assert_valid_ranges(ranges, len(ds), num_proc)

    row_bytes = [_byte_len(t) for t in texts]
    balanced_bytes = [sum(row_bytes[s:e]) for s, e in ranges]
    mean_bytes = sum(row_bytes) / len(ranges)
    balanced_ratio = max(balanced_bytes) / mean_bytes

    # Control: equal-row contiguous shards are heavily skewed on this dataset.
    n = len(texts)
    equal_bytes = [sum(row_bytes[(i * n) // num_proc : ((i + 1) * n) // num_proc]) for i in range(num_proc)]
    equal_ratio = max(equal_bytes) / (sum(row_bytes) / num_proc)
    assert equal_ratio > 1.8, f"control failed: equal-row ratio {equal_ratio:.2f}"
    assert balanced_ratio < 1.15, (
        f"expected byte-balanced shards, got max/mean={balanced_ratio:.2f} ({balanced_bytes})"
    )


def test_balanced_ranges_respect_dataset_indices_and_all_empty_texts(tmp_path):
    texts = _skewed_texts()
    ds = _save_and_load(Dataset.from_dict({"text": texts}), tmp_path / "skewed")
    # Reversed slice creates an `_indices` mapping where row order differs from `ds.data`.
    indexed = ds.select(list(range(len(ds) - 1, -1, -1)))
    assert indexed._indices is not None

    ranges = _resolve_balanced_ranges(indexed, "text", 3)
    _assert_valid_ranges(ranges, len(indexed), 3)
    indexed_bytes = [_byte_len(t) for t in indexed["text"]]
    shard_bytes = [sum(indexed_bytes[s:e]) for s, e in ranges]
    assert max(shard_bytes) / (sum(indexed_bytes) / len(ranges)) < 1.15

    all_empty = _save_and_load(Dataset.from_dict({"text": ["", None, "", ""]}), tmp_path / "empty_strings")
    empty_ranges = _resolve_balanced_ranges(all_empty, "text", 2)
    _assert_valid_ranges(empty_ranges, len(all_empty), 2)


@pytest.mark.parametrize("num_proc", [2, 3])
def test_balanced_map_matches_unbalanced_rows_order_and_features(tmp_path, monkeypatch, num_proc):
    texts = _skewed_texts()
    ds = _save_and_load(
        Dataset.from_dict({"text": texts, "row_id": list(range(len(texts)))}),
        tmp_path / f"skewed-{num_proc}",
    )

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"cache-unbalanced-{num_proc}"))
    unbalanced = coordinated_map(
        ds,
        _encode_lengths,
        desc="encode",
        num_proc=num_proc,
        batched=True,
        batch_size=13,
        remove_columns=list(ds.column_names),
        features=_PINNED_FEATURES,
    )

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"cache-balanced-{num_proc}"))
    balanced = coordinated_map(
        ds,
        _encode_lengths,
        desc="encode",
        num_proc=num_proc,
        batched=True,
        batch_size=13,
        remove_columns=list(ds.column_names),
        features=_PINNED_FEATURES,
        balance_column="text",
    )

    assert balanced.column_names == unbalanced.column_names
    assert balanced.features == unbalanced.features
    assert balanced.format["type"] == unbalanced.format["type"]
    assert balanced.data.schema == unbalanced.data.schema
    assert balanced[:] == unbalanced[:]
    assert balanced.data.schema.field("lengths").type.value_type == pa.int32()

    # Keeping source columns (none or only some removed) falls back cleanly to Dataset.map.
    calls: list[tuple[str, int]] = []
    real_resolve = coordinated_map_mod._resolve_balanced_ranges
    monkeypatch.setattr(
        coordinated_map_mod,
        "_resolve_balanced_ranges",
        lambda dataset, column, n: (calls.append((column, n)), real_resolve(dataset, column, n))[1],
    )
    for label, remove in (("keep-all", None), ("keep-partial", ["text"])):
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"cache-{label}-unbalanced-{num_proc}"))
        keep_unbalanced = coordinated_map(
            ds, _add_byte_count, desc=label, num_proc=num_proc, batched=True, batch_size=17, remove_columns=remove
        )
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"cache-{label}-balanced-{num_proc}"))
        keep_balanced = coordinated_map(
            ds,
            _add_byte_count,
            desc=label,
            num_proc=num_proc,
            batched=True,
            batch_size=17,
            remove_columns=remove,
            balance_column="text",
        )
        assert calls == [], f"{label} must fall back to Dataset.map"
        assert keep_balanced.column_names == keep_unbalanced.column_names
        assert keep_balanced.features == keep_unbalanced.features
        assert keep_balanced[:] == keep_unbalanced[:]


@pytest.mark.parametrize("pack_sequences", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize("num_proc", [2, 3])
def test_tokenize_dataset_text_mode_matches_single_proc_on_disk_backed_skewed_data(
    tmp_path, monkeypatch, pack_sequences, num_proc
):
    corpus = ["The quick brown fox jumps over the lazy dog.", "Alpha beta gamma delta."]
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=256, special_tokens=["<|eos|>", "<|pad|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    backend.train_from_iterator(corpus, trainer)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|eos|>", pad_token="<|pad|>")

    texts = ["The quick brown fox " * 80] * 12 + ["", None] + ["Alpha beta."] * 60
    ds = _save_and_load(Dataset.from_dict({"text": texts, "extra": list(range(len(texts)))}), tmp_path / "tok_src")

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "tok_cache_1"))
    ref = tokenize_dataset(
        ds,
        tokenizer,
        PreprocessingConfig(
            model_name_or_path="fake/bpe", mode="text", max_length=64, pack_sequences=pack_sequences, num_proc=1
        ),
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"tok_cache_{num_proc}"))
    out = tokenize_dataset(
        ds,
        tokenizer,
        PreprocessingConfig(
            model_name_or_path="fake/bpe", mode="text", max_length=64, pack_sequences=pack_sequences, num_proc=num_proc
        ),
    )

    assert out.column_names == ref.column_names
    assert out.features == ref.features
    assert out[:] == ref[:]


def test_fallback_for_in_memory_single_proc_and_dataset_dict(tmp_path, monkeypatch):
    calls: list[tuple[str, int]] = []
    real_resolve = coordinated_map_mod._resolve_balanced_ranges

    def _spy(dataset: Dataset, column: str, num_proc: int):
        calls.append((column, num_proc))
        return real_resolve(dataset, column, num_proc)

    monkeypatch.setattr(coordinated_map_mod, "_resolve_balanced_ranges", _spy)

    in_memory = Dataset.from_dict({"text": ["hello world", "foo", "bar baz"]})
    assert not in_memory.cache_files
    out_mem = coordinated_map(
        in_memory,
        _encode_lengths,
        desc="mem",
        num_proc=2,
        batched=True,
        remove_columns=["text"],
        features=_PINNED_FEATURES,
        balance_column="text",
    )
    assert calls == [], "in-memory dataset must take the fallback path"
    assert out_mem["lengths"] == [[5, 5], [3], [3, 3]]

    disk_ds = _save_and_load(in_memory, tmp_path / "disk")
    for single in (1, 0):
        out_single = coordinated_map(
            disk_ds,
            _encode_lengths,
            desc=f"single-{single}",
            num_proc=single,
            batched=True,
            remove_columns=["text"],
            features=_PINNED_FEATURES,
            balance_column="text",
        )
        assert out_single["lengths"] == [[5, 5], [3], [3, 3]]
    assert calls == [], "num_proc <= 1 must take the fallback path"

    test_disk = _save_and_load(in_memory.select(range(2)), tmp_path / "disk_test")
    splits = DatasetDict({"train": disk_ds, "test": test_disk})
    out_dict = coordinated_map(
        splits,
        _encode_lengths,
        desc="dict",
        num_proc=2,
        batched=True,
        remove_columns=["text"],
        features=_PINNED_FEATURES,
        balance_column="text",
    )
    assert calls == [], "DatasetDict must take the fallback path"
    assert out_dict["train"]["lengths"] == [[5, 5], [3], [3, 3]]
    assert out_dict["test"]["lengths"] == [[5, 5], [3]]

    # Control: a disk-backed Dataset with num_proc > 1 takes the balanced path.
    out_disk = coordinated_map(
        disk_ds,
        _encode_lengths,
        desc="disk-balanced",
        num_proc=2,
        batched=True,
        remove_columns=["text"],
        features=_PINNED_FEATURES,
        balance_column="text",
    )
    assert calls == [("text", 2)]
    assert out_disk["lengths"] == [[5, 5], [3], [3, 3]]


def test_empty_dataset_and_fewer_rows_than_workers(tmp_path):
    disk_empty = _save_and_load(Dataset.from_dict({"text": ["seed"]}), tmp_path / "empty_src").select([])
    mem_empty = Dataset.from_dict({"text": pa.array([], type=pa.string())})
    for label, empty in (("disk-empty", disk_empty), ("mem-empty", mem_empty)):
        ref_empty = coordinated_map(
            empty,
            _encode_lengths,
            desc=f"ref-{label}",
            num_proc=3,
            batched=True,
            remove_columns=["text"],
            features=_PINNED_FEATURES,
        )
        out_empty = coordinated_map(
            empty,
            _encode_lengths,
            desc=label,
            num_proc=3,
            batched=True,
            remove_columns=["text"],
            features=_PINNED_FEATURES,
            balance_column="text",
        )
        assert len(out_empty) == 0
        assert out_empty.features == ref_empty.features

    for n_rows in (1, 2):
        small = _save_and_load(
            Dataset.from_dict({"text": [f"word-{i} extra" for i in range(n_rows)]}),
            tmp_path / f"small-{n_rows}",
        )
        out_small = coordinated_map(
            small,
            _encode_lengths,
            desc=f"small-{n_rows}",
            num_proc=4,
            batched=True,
            remove_columns=["text"],
            features=_PINNED_FEATURES,
            balance_column="text",
        )
        assert out_small["lengths"] == [[6, 5]] * n_rows


def test_second_run_hits_cache_and_shares_name_with_unbalanced(tmp_path):
    ds = _save_and_load(Dataset.from_dict({"text": _skewed_texts()}), tmp_path / "cached_src")
    marker = tmp_path / "map_ran.marker"
    kw = {
        "desc": "cached-encode",
        "batched": True,
        "remove_columns": ["text"],
        "features": _PINNED_FEATURES,
        "fn_kwargs": {"marker_file": str(marker)},
    }

    first = coordinated_map(ds, _record_and_encode, num_proc=2, balance_column="text", **kw)
    assert marker.exists(), "control: first run must execute the map"
    expected_name = map_cache_file_name(
        "map",
        _record_and_encode,
        ds,
        "cached-encode",
        {
            "batched": True,
            "remove_columns": ["text"],
            "features": _PINNED_FEATURES,
            "fn_kwargs": {"marker_file": str(marker)},
        },
    )
    assert getattr(first, CACHE_KEY_ATTR) == expected_name

    # Second run at the same worker count hits the cache without running map_fn.
    marker.unlink()
    second = coordinated_map(ds, _record_and_encode, num_proc=2, balance_column="text", **kw)
    assert not marker.exists(), "second balanced run re-executed map_fn instead of hitting the cache"
    assert second[:] == first[:]

    # Single-process fallback run shares the exact same cache file and hits it without recomputing.
    third = coordinated_map(ds, _record_and_encode, num_proc=1, balance_column="text", **kw)
    assert not marker.exists(), "single-process fallback missed the balanced run's cache"
    assert third[:] == first[:]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
