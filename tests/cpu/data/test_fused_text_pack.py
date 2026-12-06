#!/usr/bin/env python
"""Fused single-pool raw-text tokenization and packing: bit-identical parity with two-step tokenize + coordinated_pack
across dropped-row boundaries, non-multiple-of-1000 counts, fewer blocks than workers, single worker, bfd/bfd_split
overflow handling, cache isolation, format/stamp/drop-reporting preservation, and fail-loud guards."""

from __future__ import annotations

import copy
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

import halo.data.pipeline.coordinated_map as coordinated_map_mod
import halo.data.preprocessed.tokenization as tokenization_mod
from halo.data.bpe.encoder import QWEN2_PATTERN, resolve_cached_encoder, resolve_cached_encoder_key
from halo.data.pipeline import map_cache_key
from halo.data.pipeline.coordinated_map import (
    _PACK_BATCH_ROWS,
    _resolve_kept_block_ranges,
    coordinated_map_and_pack,
    coordinated_pack,
)
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset, uses_fused_text_pack

_EOS = "<|im_end|>"
_CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "Alpha beta gamma delta epsilon zeta eta theta.",
    "One two three four five six seven eight nine ten.",
    "Ünïcodé — em—dash… quotes and emoji 🚀🔥 日本語",
]
_OPERATION_LOG_RE = re.compile(r"^\[(?P<operation>.+)\] Main \(rank \d+\)(?P<end>\.\.\.| completed)$")


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_cache"))


@pytest.fixture(scope="module")
def bpe_tokenizer() -> PreTrainedTokenizerFast:
    """In-memory byte-level BPE tokenizer (HF path, outside native allowlist)."""
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=512,
        special_tokens=[_EOS, "<|pad|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(_CORPUS, trainer)
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=_EOS, pad_token="<|pad|>")


@pytest.fixture(scope="module")
def qwen2_tokenizer() -> PreTrainedTokenizerFast:
    """In-memory Qwen2-regex byte-level BPE tokenizer exercising the native C++ Arrow fast path."""
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(QWEN2_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=512,
        special_tokens=[_EOS, "<|pad|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(_CORPUS, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=_EOS, pad_token="<|pad|>")
    assert resolve_cached_encoder_key(tok) is not None, "test setup: qwen2_tokenizer must hit native BPE"
    return tok


def _save_and_load(dataset: Dataset, path: Path) -> Dataset:
    dataset.save_to_disk(str(path))
    reloaded = Dataset.load_from_disk(str(path))
    assert reloaded.cache_files, "test setup: reloaded dataset must be disk-backed"
    return reloaded


def _two_step_reference(
    dataset: Dataset, tokenizer: PreTrainedTokenizerFast, config: PreprocessingConfig, tmp_path: Path, monkeypatch
) -> Dataset:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "ref_two_step_cache"))
    tokenized = tokenize_dataset(dataset, tokenizer, config, "train")
    return coordinated_pack(
        tokenized,
        seq_length=config.max_length,
        strategy=config.packing_strategy,
        split="train",
        num_proc=1,
    )


def _assert_datasets_identical(actual: Dataset, expected: Dataset) -> None:
    assert actual.column_names == expected.column_names
    assert actual.features == expected.features
    assert actual.data.schema == expected.data.schema
    assert actual.format == expected.format
    assert actual.with_format(None)[:] == expected.with_format(None)[:]


def _varied_texts(count: int, seed: int = 0) -> list[str]:
    """Documents with wide token-length spread, including >64-token docs that overflow max_length=64."""
    rng = np.random.default_rng(seed)
    words = ["alpha", "beta", "gamma", "delta", "fox", "quick", "brown", "lazy", "dog", "theta"]
    out: list[str] = []
    for i in range(count):
        # Every 19th doc exceeds max_length=64 to force truncation (bfd) and splitting (bfd_split).
        n_words = int(rng.integers(75, 130)) if i % 19 == 0 else int(rng.integers(2, 22))
        picks = rng.choice(words, size=n_words)
        out.append(f"d{i} " + " ".join(picks.tolist()))
    return out


def _mixed_with_drops(kept_count: int, seed: int = 1) -> list[str | None]:
    """``kept_count`` non-empty texts with nulls and empty strings at start, block edges, inside blocks, and end."""
    docs = _varied_texts(kept_count, seed=seed)
    rows: list[str | None] = ["", None]
    for i, doc in enumerate(docs):
        if i in (_PACK_BATCH_ROWS - 1, _PACK_BATCH_ROWS, 2 * _PACK_BATCH_ROWS - 1, 2 * _PACK_BATCH_ROWS):
            rows.extend(["", None])
        elif i % 37 == 0:
            rows.append(None if (i // 37) % 2 == 0 else "")
        rows.append(doc)
    rows.extend([None, ""])
    return rows


def test_mixed_block_1050_raw_rows_with_50_drops_slices_by_kept_rows(bpe_tokenizer, tmp_path, monkeypatch):
    """1,050 raw rows with 50 nulls/empties scattered across 0..1049 yield exactly 1,000 kept rows: packing must
    treat all 1,000 kept rows as one block rather than slicing at raw row 1,000."""
    docs = _varied_texts(1_000, seed=42)
    raw_rows: list[str | None] = []
    drop_positions = set(range(10, 1_010, 20))
    assert len(drop_positions) == 50
    doc_iter = iter(docs)
    for raw_idx in range(1_050):
        if raw_idx in drop_positions:
            raw_rows.append(None if raw_idx % 40 == 10 else "")
        else:
            raw_rows.append(next(doc_iter))
    assert len(raw_rows) == 1_050
    assert sum(1 for r in raw_rows if isinstance(r, str) and r) == 1_000

    ds = _save_and_load(Dataset.from_dict({"text": raw_rows}), tmp_path / "mixed_1050")
    config = PreprocessingConfig(
        model_name_or_path="fake/bpe",
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )

    ref = _two_step_reference(ds, bpe_tokenizer, config, tmp_path, monkeypatch)

    # Anti-vacuity control: slicing by 1,000 raw rows instead of 1,000 kept rows produces different packed rows.
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "ctrl_raw_slice"))
    tok_first = tokenize_dataset(ds.select(range(1_000)), bpe_tokenizer, config, "train")
    tok_rest = tokenize_dataset(ds.select(range(1_000, 1_050)), bpe_tokenizer, config, "train")
    raw_sliced_packed = list(coordinated_pack(tok_first, 64, "bfd", num_proc=1).with_format(None)["input_ids"]) + list(
        coordinated_pack(tok_rest, 64, "bfd", num_proc=1).with_format(None)["input_ids"]
    )
    assert raw_sliced_packed != list(ref.with_format(None)["input_ids"]), (
        "control failed: raw-row slicing must differ from kept-row slicing on this corpus"
    )

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "fused_1050"))
    fused = preprocess_dataset(ds, bpe_tokenizer, config)["train"]
    _assert_datasets_identical(fused, ref)


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
@pytest.mark.parametrize("num_proc", [1, 2, 3, 4])
def test_fused_matches_two_step_with_drops_non_multiple_and_overflow(
    bpe_tokenizer, tmp_path, monkeypatch, strategy, num_proc
):
    """Non-multiple-of-1000 kept count (2,503) with nulls/empties at block edges and inside blocks, overflow
    truncation/splitting at max_length=64, across 1..4 workers."""
    rows = _mixed_with_drops(2_503, seed=7)
    ds = _save_and_load(Dataset.from_dict({"text": rows, "extra": list(range(len(rows)))}), tmp_path / "corpus")
    config = PreprocessingConfig(
        model_name_or_path="fake/bpe",
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy=strategy,
        num_proc=num_proc,
    )

    ref = _two_step_reference(ds, bpe_tokenizer, config, tmp_path, monkeypatch)

    fused_calls: list[int] = []
    orig_fused = tokenization_mod.coordinated_map_and_pack

    def _spy_fused(*args, **kwargs):
        fused_calls.append(1)
        return orig_fused(*args, **kwargs)

    monkeypatch.setattr(tokenization_mod, "coordinated_map_and_pack", _spy_fused)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"fused_{strategy}_{num_proc}"))
    actual = preprocess_dataset(ds, bpe_tokenizer, config)["train"]

    assert fused_calls == ([1] if num_proc > 1 else [])
    _assert_datasets_identical(actual, ref)


def test_bfd_and_bfd_split_actually_diverge_on_overflow_and_match_reference(bpe_tokenizer, tmp_path, monkeypatch):
    """Anti-vacuity: max_length=48 forces truncation under bfd and splitting under bfd_split; fused matches each."""
    rows = _varied_texts(2_200, seed=11)
    ds = _save_and_load(Dataset.from_dict({"text": rows}), tmp_path / "overflow")

    outputs: dict[str, Dataset] = {}
    for strategy in ("bfd", "bfd_split"):
        cfg = PreprocessingConfig(
            model_name_or_path="fake/bpe",
            mode="text",
            max_length=48,
            pack_sequences=True,
            packing_strategy=strategy,
            num_proc=3,
        )
        ref = _two_step_reference(ds, bpe_tokenizer, cfg, tmp_path / strategy, monkeypatch)
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"fused_{strategy}"))
        fused = preprocess_dataset(ds, bpe_tokenizer, cfg)["train"]
        _assert_datasets_identical(fused, ref)
        outputs[strategy] = fused

    assert outputs["bfd"].with_format(None)[:] != outputs["bfd_split"].with_format(None)[:], (
        "control failed: max_length must force bfd and bfd_split to differ"
    )


@pytest.mark.parametrize("kept_count", [350, 1_450], ids=["one-block", "two-blocks"])
def test_fewer_blocks_than_workers_and_indexed_dataset(bpe_tokenizer, tmp_path, monkeypatch, kept_count):
    """Fewer 1,000-kept-row blocks than num_proc (including 1 block -> 1 worker), plus reversed ``_indices``."""
    rows = _mixed_with_drops(kept_count, seed=19)
    ds = _save_and_load(Dataset.from_dict({"text": rows}), tmp_path / f"few_{kept_count}")
    indexed = ds.select(list(range(len(ds) - 1, -1, -1)))
    assert indexed._indices is not None

    for label, target in (("plain", ds), ("indexed", indexed)):
        cfg = PreprocessingConfig(
            model_name_or_path="fake/bpe",
            mode="text",
            max_length=64,
            pack_sequences=True,
            packing_strategy="bfd",
            num_proc=6,
        )
        ref = _two_step_reference(target, bpe_tokenizer, cfg, tmp_path / f"ref_{label}", monkeypatch)
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"fused_{label}"))
        fused = preprocess_dataset(target, bpe_tokenizer, cfg)["train"]
        _assert_datasets_identical(fused, ref)


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
def test_native_bpe_arrow_fast_path_matches_two_step(qwen2_tokenizer, tmp_path, monkeypatch, strategy):
    """Non-null corpus hitting the C++ ``encode_arrow_batch`` path matches two-step packing bit-for-bit."""
    rows = _varied_texts(2_350, seed=23)
    ds = _save_and_load(Dataset.from_dict({"text": rows}), tmp_path / f"native_{strategy}")
    cfg = PreprocessingConfig(
        model_name_or_path="fake/qwen2",
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy=strategy,
        num_proc=3,
    )
    ref = _two_step_reference(ds, qwen2_tokenizer, cfg, tmp_path, monkeypatch)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"fused_native_{strategy}"))
    fused = preprocess_dataset(ds, qwen2_tokenizer, cfg)["train"]
    _assert_datasets_identical(fused, ref)


def test_block_aligned_ranges_balance_bytes_and_cut_on_1000_kept_multiples(tmp_path):
    """Shards cut strictly on multiples of 1,000 kept rows and balance UTF-8 bytes better than equal block counts."""
    heavy_blocks = ["heavy " + ("αβγδε " * 200) for _ in range(2_000)]
    light_blocks = [f"tiny-{i}" for i in range(6_000)]
    raw: list[str | None] = []
    for i, text in enumerate(heavy_blocks + light_blocks):
        if i % 25 == 0:
            raw.append(None if i % 50 == 0 else "")
        raw.append(text)
    ds = _save_and_load(Dataset.from_dict({"text": raw}), tmp_path / "skewed_blocks")

    shards, kept_total = _resolve_kept_block_ranges(ds, "text", num_proc=4)
    assert kept_total == 8_000
    assert sum(k for _, _, k in shards) == kept_total
    assert shards[0][0] == 0 and shards[-1][1] == len(ds)
    for idx, (start, end, expected_kept) in enumerate(shards):
        assert start < end
        if idx > 0:
            assert start == shards[idx - 1][1]
        if idx < len(shards) - 1:
            assert expected_kept % _PACK_BATCH_ROWS == 0
        actual_kept = sum(1 for r in raw[start:end] if isinstance(r, str) and r)
        assert actual_kept == expected_kept

    row_bytes = [len(r.encode("utf-8")) if isinstance(r, str) else 0 for r in raw]
    shard_bytes = [sum(row_bytes[s:e]) for s, e, _ in shards]
    # Equal-block partitioning would put both heavy blocks on shard 0 (~4.4 MB); byte balancing separates them (~2.2 MB).
    equal_block_max = sum(row_bytes[: shards[1][1]])
    assert max(shard_bytes) < equal_block_max * 0.6

    single_shards, single_kept = _resolve_kept_block_ranges(ds, "text", num_proc=1)
    assert single_shards == [(0, len(ds), kept_total)]
    assert single_kept == kept_total


def test_routing_and_fallbacks_preserve_two_step_and_direct_tokenize(bpe_tokenizer, tmp_path, monkeypatch):
    """``append_eos=False``, ``eos_token_id=None``, ``wrapped``, in-memory, non-string column, and direct
    ``tokenize_dataset`` stay off the fused path and match the two-step contract."""
    rows = _mixed_with_drops(1_200, seed=31)
    disk_ds = _save_and_load(Dataset.from_dict({"text": rows}), tmp_path / "routing")
    mem_ds = Dataset.from_dict({"text": rows})

    def _forbid_fused(*args, **kwargs):
        raise AssertionError("fused path must not run for this configuration")

    monkeypatch.setattr(tokenization_mod, "coordinated_map_and_pack", _forbid_fused)

    # 1) append_eos=False
    no_eos_cfg = PreprocessingConfig(
        model_name_or_path="fake/bpe", mode="text", max_length=64, append_eos=False, pack_sequences=True, num_proc=2
    )
    assert not uses_fused_text_pack(disk_ds, bpe_tokenizer, no_eos_cfg)
    assert len(preprocess_dataset(disk_ds, bpe_tokenizer, no_eos_cfg)["train"]) > 0

    # 2) tokenizer.eos_token_id is None
    no_eos_tok = copy.deepcopy(bpe_tokenizer)
    no_eos_tok.eos_token = None
    no_eos_tok.eos_token_id = None
    eos_cfg = PreprocessingConfig(
        model_name_or_path="fake/bpe", mode="text", max_length=64, pack_sequences=True, num_proc=2
    )
    assert not uses_fused_text_pack(disk_ds, no_eos_tok, eos_cfg)
    assert len(preprocess_dataset(disk_ds, no_eos_tok, eos_cfg)["train"]) > 0

    # 3) wrapped strategy
    wrapped_cfg = PreprocessingConfig(
        model_name_or_path="fake/bpe",
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="wrapped",
        num_proc=2,
    )
    assert not uses_fused_text_pack(disk_ds, bpe_tokenizer, wrapped_cfg)
    assert "seq_lengths" in preprocess_dataset(disk_ds, bpe_tokenizer, wrapped_cfg)["train"].column_names

    # 4) in-memory dataset
    assert not uses_fused_text_pack(mem_ds, bpe_tokenizer, eos_cfg)
    assert len(preprocess_dataset(mem_ds, bpe_tokenizer, eos_cfg)["train"]) > 0

    # 5) non-string column (binary)
    bin_ds = _save_and_load(
        Dataset.from_dict({"text": pa.array([b"abc", b"def"], type=pa.binary())}), tmp_path / "binary_col"
    )
    assert not uses_fused_text_pack(bin_ds, bpe_tokenizer, eos_cfg)

    # 6) direct tokenize_dataset with pack_sequences=True still returns unpacked rows
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "direct_tok"))
    unpacked = tokenize_dataset(disk_ds, bpe_tokenizer, eos_cfg, "train")
    assert unpacked.column_names == ["input_ids"]
    assert len(unpacked) == 1_200


def test_drop_reporting_empty_refusals_and_worker_count_mismatch_guard(bpe_tokenizer, tmp_path, monkeypatch, caplog):
    """Zero-drop runs emit no warning; partial drops report kept (not packed) counts; all-dropped and empty splits
    raise the same ValueErrors as two-step; worker kept-count divergence raises RuntimeError."""
    cfg = PreprocessingConfig(
        model_name_or_path="fake/bpe", mode="text", max_length=64, pack_sequences=True, num_proc=2
    )

    # 1) 0 drops: clean log with OperationClock-compatible start/end and no warning.
    clean_ds = _save_and_load(Dataset.from_dict({"text": _varied_texts(1_200, seed=3)}), tmp_path / "clean")
    with caplog.at_level(logging.INFO, logger="halo"):
        packed_clean = preprocess_dataset(clean_ds, bpe_tokenizer, cfg)["train"]
    assert len(packed_clean) < 1_200
    warnings = [rec.getMessage() for rec in caplog.records if rec.levelno >= logging.WARNING]
    assert warnings == [], f"unexpected warnings on clean corpus: {warnings}"
    op_matches = [_OPERATION_LOG_RE.match(rec.getMessage()) for rec in caplog.records]
    op_events = [(m["operation"], m["end"]) for m in op_matches if m is not None]
    assert any(end == "..." for _, end in op_events) and any(end == " completed" for _, end in op_events)

    # 2) Partial drops: report_rejected_rows sees kept_len (1000), not len(packed).
    reported: list[tuple[int, int, str]] = []
    monkeypatch.setattr(
        tokenization_mod,
        "report_rejected_rows",
        lambda orig, kept, ctx: reported.append((orig, kept, ctx)),
    )
    partial_rows = _varied_texts(1_000, seed=5) + ["", None] * 10
    partial_ds = _save_and_load(Dataset.from_dict({"text": partial_rows}), tmp_path / "partial")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "partial_cache"))
    packed_partial = preprocess_dataset(partial_ds, bpe_tokenizer, cfg)["train"]
    assert len(packed_partial) < 1_000
    assert len(reported) == 1 and reported[0][:2] == (1_020, 1_000)

    # 3) All rows dropped -> ValueError matching tokenization's message.
    all_dropped = _save_and_load(Dataset.from_dict({"text": ["", None, "", None]}), tmp_path / "all_dropped")
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped during tokenization"):
        preprocess_dataset(all_dropped, bpe_tokenizer, cfg)

    # 4) Empty dataset -> ValueError matching coordinated_pack's message.
    empty_ds = _save_and_load(Dataset.from_dict({"text": ["seed"]}), tmp_path / "empty_src").select([])
    with pytest.raises(ValueError, match="Cannot pack the train split: it has no rows"):
        preprocess_dataset(empty_ds, bpe_tokenizer, cfg)

    # 5) Worker kept-count mismatch raises RuntimeError loudly.
    def _dropping_map(batch: dict[str, list]) -> dict[str, list[list[int]]]:
        return {"input_ids": [[1, 2, 3] for i, t in enumerate(batch["text"]) if t and i % 2 == 0]}

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "mismatch_cache"))
    with pytest.raises(RuntimeError, match="expected .* from the parent's kept-row mask"):
        coordinated_map_and_pack(
            clean_ds,
            _dropping_map,
            balance_column="text",
            seq_length=64,
            strategy="bfd",
            desc="mismatch-check",
            num_proc=2,
            remove_columns=["text"],
            batched=True,
        )


def test_fused_cache_key_isolation_reuse_stamp_and_no_unfingerprintable_warning(bpe_tokenizer, tmp_path, monkeypatch):
    """Fused cache keys are isolated from unpacked maps, other strategies, and other max_lengths; stamps survive
    format restoration; second run hits cache without invoking workers; no unfingerprintable warning fires."""
    warnings_seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        map_cache_key,
        "_warn_unfingerprintable",
        lambda owner, kind: warnings_seen.append((owner, kind)),
    )

    ds = _save_and_load(Dataset.from_dict({"text": _varied_texts(1_200, seed=9)}), tmp_path / "cache_src")
    cfg_bfd = PreprocessingConfig(
        model_name_or_path="fake/bpe",
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )
    cfg_split = PreprocessingConfig(
        model_name_or_path="fake/bpe",
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd_split",
        num_proc=2,
    )
    cfg_short = PreprocessingConfig(
        model_name_or_path="fake/bpe",
        mode="text",
        max_length=32,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )

    unpacked = tokenize_dataset(ds, bpe_tokenizer, cfg_bfd, "train")
    fused_bfd = preprocess_dataset(ds, bpe_tokenizer, cfg_bfd)["train"]
    fused_split = preprocess_dataset(ds, bpe_tokenizer, cfg_split)["train"]
    fused_short = preprocess_dataset(ds, bpe_tokenizer, cfg_short)["train"]

    keys = [
        getattr(unpacked, CACHE_KEY_ATTR),
        getattr(fused_bfd, CACHE_KEY_ATTR),
        getattr(fused_split, CACHE_KEY_ATTR),
        getattr(fused_short, CACHE_KEY_ATTR),
    ]
    assert all(isinstance(k, str) and k.startswith("cache-") for k in keys)
    assert len(set(keys)) == 4, f"cache keys collided: {keys}"
    assert warnings_seen == []

    # Second run hits the cache without running _map_balanced_slices.
    def _fail_worker(*args, **kwargs):
        raise AssertionError("cached fused run must not re-run workers")

    monkeypatch.setattr(coordinated_map_mod, "_map_balanced_slices", _fail_worker)
    fused_cached = preprocess_dataset(ds, bpe_tokenizer, cfg_bfd)["train"]
    _assert_datasets_identical(fused_cached, fused_bfd)
    assert getattr(fused_cached, CACHE_KEY_ATTR) == getattr(fused_bfd, CACHE_KEY_ATTR)


@pytest.fixture(scope="module")
def qwen2_nfc_tokenizer() -> PreTrainedTokenizerFast:
    """In-memory Qwen2-regex BPE tokenizer with NFC normalizer to test threaded NFC + added-token fallbacks."""
    backend = Tokenizer(models.BPE())
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(QWEN2_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=512,
        special_tokens=[_EOS, "<|pad|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(_CORPUS, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=_EOS, pad_token="<|pad|>")
    assert resolve_cached_encoder_key(tok) is not None, "test setup: qwen2_nfc_tokenizer must hit native BPE"
    return tok


def _mixed_native_with_fallbacks(kept_count: int, *, seed: int) -> list[str | None]:
    """Corpus with scattered nulls/empties, NFC-decomposed Unicode, and added tokens across multi-block spans."""
    base = _mixed_with_drops(kept_count, seed=seed)
    out: list[str | None] = []
    seen = 0
    for item in base:
        if item is None or item == "":
            out.append(item)
            continue
        if seen % 17 == 0:
            out.append(f"cafe\u0301 hangul \u1100\u1161 {item}")
        elif seen % 23 == 0:
            out.append(f"prefix {_EOS} middle <|pad|> {item}")
        else:
            out.append(item)
        seen += 1
    return out


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
@pytest.mark.parametrize("num_proc", [1, 8, 16])
def test_native_threaded_fused_matches_two_step_with_fallbacks_drops_and_in_memory(
    qwen2_nfc_tokenizer, tmp_path, monkeypatch, strategy, num_proc
):
    """In-process native fused pack matches two-step TRL across 2,503 kept rows with nulls/empties, NFC and
    added-token fallbacks, in-memory Dataset (no cache_files), num_proc=1 (no thread pool), and 8/16 threads."""
    rows = _mixed_native_with_fallbacks(2_503, seed=41)
    mem_ds = Dataset.from_dict({"text": rows})
    assert not mem_ds.cache_files
    cfg = PreprocessingConfig(
        model_name_or_path="fake/qwen2-nfc",
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy=strategy,
        num_proc=num_proc,
    )
    assert uses_fused_text_pack(mem_ds, qwen2_nfc_tokenizer, cfg)

    ref = _two_step_reference(mem_ds, qwen2_nfc_tokenizer, cfg, tmp_path / f"ref_{strategy}_{num_proc}", monkeypatch)

    if num_proc == 1:

        class _ForbidPool:
            def __init__(self, *args, **kwargs):
                raise AssertionError("num_proc=1 must run in-process without creating a ThreadPoolExecutor")

        monkeypatch.setattr(coordinated_map_mod, "ThreadPoolExecutor", _ForbidPool)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"native_{strategy}_{num_proc}"))
    actual = preprocess_dataset(mem_ds, qwen2_nfc_tokenizer, cfg)["train"]
    _assert_datasets_identical(actual, ref)
    assert not actual.cache_files


@pytest.mark.parametrize("kept_count", [350, 1_450], ids=["one-block", "two-blocks"])
def test_native_threaded_fewer_blocks_than_threads_and_indexed_dataset(
    qwen2_nfc_tokenizer, tmp_path, monkeypatch, kept_count
):
    """num_proc > blocks (16 threads on 1 or 2 blocks) and sliced/reversed ``_indices`` match two-step bit-for-bit."""
    rows = _mixed_native_with_fallbacks(kept_count, seed=53)
    mem_ds = Dataset.from_dict({"text": rows})
    indexed = mem_ds.select(list(range(len(mem_ds) - 1, -1, -2)))
    assert indexed._indices is not None

    cfg = PreprocessingConfig(
        model_name_or_path="fake/qwen2-nfc",
        mode="text",
        max_length=48,
        pack_sequences=True,
        packing_strategy="bfd_split",
        num_proc=16,
    )
    for label, target in (("plain", mem_ds), ("indexed", indexed)):
        ref = _two_step_reference(
            target, qwen2_nfc_tokenizer, cfg, tmp_path / f"ref_{kept_count}_{label}", monkeypatch
        )
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"nat_{kept_count}_{label}"))
        actual = preprocess_dataset(target, qwen2_nfc_tokenizer, cfg)["train"]
        _assert_datasets_identical(actual, ref)


def test_native_threaded_contracts_format_logs_stamp_and_exception_propagation(
    qwen2_nfc_tokenizer, tmp_path, monkeypatch, caplog
):
    """Native threaded path preserves OperationClock log lines, format restoration, cache-key stamp, drop counts,
    kept-count mismatch RuntimeError, and loud thread exception propagation."""
    rows = _mixed_native_with_fallbacks(1_200, seed=61)
    ds = Dataset.from_dict({"text": rows}).with_format("torch")
    cfg = PreprocessingConfig(
        model_name_or_path="fake/qwen2-nfc",
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=4,
    )

    reported: list[tuple[int, int, str]] = []
    monkeypatch.setattr(
        tokenization_mod, "report_rejected_rows", lambda orig, kept, ctx: reported.append((orig, kept, ctx))
    )
    with caplog.at_level(logging.INFO, logger="halo"):
        packed = preprocess_dataset(ds, qwen2_nfc_tokenizer, cfg)["train"]

    assert packed.format["type"] == "torch"
    assert isinstance(getattr(packed, CACHE_KEY_ATTR, None), str)
    assert len(reported) == 1 and reported[0][:2] == (len(rows), 1_200)
    op_matches = [_OPERATION_LOG_RE.match(rec.getMessage()) for rec in caplog.records]
    op_events = [(m["operation"], m["end"]) for m in op_matches if m is not None]
    assert any("tokenizing and packing train" in op and end == "..." for op, end in op_events)
    assert any("tokenizing and packing train" in op and end == " completed" for op, end in op_events)

    # Thread exception propagates loudly (no silent fallback).
    enc_key = resolve_cached_encoder_key(qwen2_nfc_tokenizer)
    enc = resolve_cached_encoder(enc_key, qwen2_nfc_tokenizer)
    assert enc is not None

    def _boom(*args, **kwargs):
        raise RuntimeError("injected native thread failure")

    monkeypatch.setattr(enc, "encode_and_pack_arrow_block", _boom)
    with pytest.raises(RuntimeError, match="injected native thread failure"):
        preprocess_dataset(ds, qwen2_nfc_tokenizer, cfg)


def test_native_encoder_worker_state_concurrent_fallbacks(qwen2_nfc_tokenizer):
    """16 threads sharing one Encoder via worker_state() produce exact output and accurate fallback counters."""
    enc_key = resolve_cached_encoder_key(qwen2_nfc_tokenizer)
    enc = resolve_cached_encoder(enc_key, qwen2_nfc_tokenizer)
    assert enc is not None
    enc.reset_stats()

    docs = [
        "hello world 12345",
        "cafe\u0301 decomposed \u1100\u1161",
        f"with special {_EOS} and <|pad|>",
        "plain ascii sentence for fast path",
    ] * 8
    arr = pa.array(docs, type=pa.string())
    eos_id = qwen2_nfc_tokenizer.eos_token_id
    expected = enc.encode_and_pack_arrow_block(arr, eos_id=eos_id, seq_length=32, strategy="bfd")
    enc.reset_stats()

    def _worker(_idx: int) -> pa.Table:
        with enc.worker_state() as state:
            return enc.encode_and_pack_arrow_block(
                arr, eos_id=eos_id, seq_length=32, strategy="bfd", expected_kept=len(docs), state_handle=state
            )

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(_worker, range(16)))

    for tbl in results:
        assert tbl.equals(expected)
    assert enc.total_docs == 16 * len(docs)
    assert enc.fallback_docs == 16 * 8  # 8 added-token docs per batch route to HF


def test_native_threaded_follower_rank_caps_worker_threads(qwen2_nfc_tokenizer, monkeypatch):
    """Follower ranks cap native threads to ``max(1, num_proc // local_world_size)`` and pack every block identically."""
    rows = _mixed_native_with_fallbacks(3_200, seed=71)
    ds = Dataset.from_dict({"text": rows})
    cfg_8 = PreprocessingConfig(
        model_name_or_path="fake/qwen2-nfc",
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=8,
    )
    expected = preprocess_dataset(ds, qwen2_nfc_tokenizer, cfg_8)["train"]

    pool_sizes: list[int] = []
    real_executor = ThreadPoolExecutor

    class _SpyExecutor(real_executor):
        def __init__(self, max_workers=None, **kwargs):
            pool_sizes.append(max_workers)
            super().__init__(max_workers=max_workers, **kwargs)

    monkeypatch.setattr(coordinated_map_mod, "is_fs_load_rank", lambda: False)
    monkeypatch.setattr(coordinated_map_mod, "get_local_world_size", lambda: 4)
    monkeypatch.setattr(coordinated_map_mod, "run_load_rank_first", lambda work, _op: work())
    monkeypatch.setattr(coordinated_map_mod, "ThreadPoolExecutor", _SpyExecutor)

    # num_proc=8 on 4 local ranks -> 2 threads.
    actual_8 = preprocess_dataset(ds, qwen2_nfc_tokenizer, cfg_8)["train"]
    assert pool_sizes == [2]
    _assert_datasets_identical(actual_8, expected)

    # num_proc=2 on 4 local ranks -> effective_proc=1 -> no pool created, all 4 blocks still packed.
    pool_sizes.clear()
    cfg_2 = PreprocessingConfig(
        model_name_or_path="fake/qwen2-nfc",
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )
    actual_2 = preprocess_dataset(ds, qwen2_nfc_tokenizer, cfg_2)["train"]
    assert pool_sizes == []
    _assert_datasets_identical(actual_2, expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
