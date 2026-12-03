#!/usr/bin/env python
"""Fork-inherited map callables: parity with the pickle path, zero-payload inheritance in forked workers,
registry cleanup on success and failure, spawn fallback, fail-loud lookup misses, and gigatoken fork safety."""

import os
from pathlib import Path

import datasets.arrow_dataset as arrow_dataset
import multiprocess
import pytest
from datasets import Dataset
from multiprocess.reduction import ForkingPickler
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

import halo.data.pipeline.coordinated_map as coordination
from halo.data.pipeline.coordinated_map import (
    _load_map_callable,
    _worker_map_callable,
    coordinated_map,
    coordinated_pack,
)
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, resolve_tokenizer_backend

_EOS = "<|im_end|>"
_SPECIAL = "<|im_start|>"
_ADDED = "<custom_tok>"
_CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "Alpha beta gamma delta epsilon zeta eta theta.",
    "Ünïcodé — em—dash… quotes and emoji 🚀🔥 日本語",
]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_cache"))
    _InheritanceTracker.pickles = 0


@pytest.fixture(scope="module")
def bpe_tokenizer() -> PreTrainedTokenizerFast:
    """In-memory byte-level BPE tokenizer with special and added tokens; no network needed."""
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=512,
        special_tokens=[_EOS, _SPECIAL, "<|pad|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(_CORPUS, trainer)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=_EOS, pad_token="<|pad|>")
    tokenizer.add_tokens([_ADDED])
    return tokenizer


def _save_and_load(dataset: Dataset, path: Path) -> Dataset:
    dataset.save_to_disk(str(path))
    reloaded = Dataset.load_from_disk(str(path))
    assert reloaded.cache_files, "test setup: reloaded dataset must be disk-backed"
    return reloaded


def _rebuild_tracker(scale: int, origin_id: int) -> "_InheritanceTracker":
    tracker = _InheritanceTracker(scale)
    tracker.unpickled = True
    tracker.origin_id = origin_id
    return tracker


class _InheritanceTracker:
    """Records whether a worker received this object via fork inheritance or via unpickling."""

    pickles = 0

    def __init__(self, scale: int):
        self.scale = scale
        self.unpickled = False
        self.origin_id = id(self)

    def __reduce__(self):
        _InheritanceTracker.pickles += 1
        return _rebuild_tracker, (self.scale, self.origin_id)


def _track_inheritance(batch: dict[str, list], tracker: _InheritanceTracker) -> dict[str, list]:
    pid = os.getpid()
    same_id = id(tracker) == tracker.origin_id
    return {
        "scaled": [len(t) * tracker.scale for t in batch["text"]],
        "unpickled": [tracker.unpickled] * len(batch["text"]),
        "same_id": [same_id] * len(batch["text"]),
        "worker_pid": [pid] * len(batch["text"]),
    }


def _raise_in_worker(batch: dict[str, list]) -> dict[str, list]:
    raise ValueError("worker boom")


def _double_value(x: int) -> int:
    return x * 2


@pytest.mark.parametrize("disk_backed", [False, True], ids=["in-memory", "disk-balanced"])
@pytest.mark.parametrize("pack_sequences", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize("num_proc", [2, 3])
def test_fork_and_pickle_paths_match_for_bpe_text_mode(
    bpe_tokenizer, tmp_path, monkeypatch, disk_backed, pack_sequences, num_proc
):
    """Text-mode batched tokenization (normal and byte-balanced) and packing match with and without fork."""
    texts = (
        ["The quick brown fox jumps over the lazy dog. " * 25] * 10
        + ["", None, f"before {_SPECIAL} {_ADDED} {_EOS} after", "Ünïcodé — em—dash… 🚀🔥 日本語"]
        + ["Alpha beta gamma delta."] * 36
    )
    raw = Dataset.from_dict({"text": texts, "row_id": list(range(len(texts)))})
    dataset = _save_and_load(raw, tmp_path / "src") if disk_backed else raw
    config = PreprocessingConfig(
        model_name_or_path="fake/bpe",
        mode="text",
        max_length=48,
        pack_sequences=pack_sequences,
        num_proc=num_proc,
    )

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "fork_cache"))
    fork_out = tokenize_dataset(dataset, bpe_tokenizer, config)
    assert coordination._fork_callables == {}

    monkeypatch.setattr(coordination, "_uses_fork_start_method", lambda: False)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "pickle_cache"))
    pickle_out = tokenize_dataset(dataset, bpe_tokenizer, config)
    assert coordination._fork_callables == {}

    assert fork_out.column_names == pickle_out.column_names
    assert fork_out.features == pickle_out.features
    assert fork_out[:] == pickle_out[:]
    assert getattr(fork_out, CACHE_KEY_ATTR) == getattr(pickle_out, CACHE_KEY_ATTR)


@pytest.mark.parametrize("balanced", [False, True], ids=["normal", "balanced"])
@pytest.mark.parametrize("num_proc", [2, 3])
def test_forked_workers_inherit_callable_without_pickling(tmp_path, balanced, num_proc):
    """Under fork, workers receive the parent's object directly, the pickle payload is None, and no pickles occur."""
    assert coordination._uses_fork_start_method(), "this test requires the fork start method"
    ds = Dataset.from_dict({"text": [f"row-{i}" * (1 + i % 5) for i in range(24)]})
    if balanced:
        ds = _save_and_load(ds, tmp_path / f"balanced-{num_proc}")

    tracker = _InheritanceTracker(scale=3)
    with _worker_map_callable(_track_inheritance, {"tracker": tracker}, "cache-k.arrow") as wrapped:
        reconstructor, args = wrapped.__reduce__()
        assert reconstructor is _load_map_callable
        assert args == (None, "cache-k.arrow")
        assert coordination._fork_callables["cache-k.arrow"] is wrapped._fn
    assert coordination._fork_callables == {}
    assert _InheritanceTracker.pickles == 0

    parent_pid = os.getpid()
    mapped = coordinated_map(
        ds,
        _track_inheritance,
        desc="track-fork",
        num_proc=num_proc,
        batched=True,
        batch_size=4,
        remove_columns=["text"],
        fn_kwargs={"tracker": tracker},
        balance_column="text" if balanced else None,
    )
    assert mapped["scaled"] == [len(t) * 3 for t in ds["text"]]
    assert all(not u for u in mapped["unpickled"]), "worker unpickled instead of inheriting via fork"
    assert all(mapped["same_id"]), "worker did not inherit the parent's callable object"
    assert all(pid != parent_pid for pid in mapped["worker_pid"]), "map did not run in worker processes"
    assert _InheritanceTracker.pickles == 0
    assert coordination._fork_callables == {}


def test_fork_registry_is_cleaned_up_when_map_or_pack_raises():
    """Neither a failing map nor a failing pack leaves a callable behind in ``_fork_callables``."""
    ds = Dataset.from_dict({"text": ["a", "b", "c", "d"]})
    with pytest.raises(ValueError, match="worker boom"):
        coordinated_map(ds, _raise_in_worker, desc="fail-map", num_proc=2, batched=True, batch_size=2)
    assert coordination._fork_callables == {}

    empty_pack_ds = Dataset.from_dict({"input_ids": [[1, 2]]}).select([])
    with pytest.raises(ValueError, match="Cannot pack"):
        coordinated_pack(empty_pack_ds, seq_length=8, num_proc=2)
    assert coordination._fork_callables == {}


def test_nested_worker_map_callable_restores_outer_entry():
    """Re-entering ``_worker_map_callable`` under the same cache key restores the outer registration on exit."""
    assert coordination._uses_fork_start_method(), "this test requires the fork start method"
    key = "cache-nested.arrow"
    with _worker_map_callable(_double_value, None, key) as outer:
        assert coordination._fork_callables[key] is outer._fn
        with _worker_map_callable(_raise_in_worker, None, key) as inner:
            assert coordination._fork_callables[key] is inner._fn
            assert _load_map_callable(None, key) is inner._fn
        assert coordination._fork_callables[key] is outer._fn
        assert _load_map_callable(None, key) is outer._fn
        with pytest.raises(RuntimeError, match="inner boom"), _worker_map_callable(_raise_in_worker, None, key):
            raise RuntimeError("inner boom")
        assert coordination._fork_callables[key] is outer._fn
    assert coordination._fork_callables == {}


def test_load_map_callable_payload_and_fail_loud_on_missing_registration():
    """Direct payload path unpickles cleanly; a missing fork registration with no payload raises loudly."""
    payload = bytes(ForkingPickler.dumps(_double_value))
    loaded = _load_map_callable(payload, "cache-direct.arrow")
    assert loaded(21) == 42

    with pytest.raises(RuntimeError, match="missing from _fork_callables"):
        _load_map_callable(None, "cache-missing.arrow")


def test_spawn_start_method_falls_back_to_single_pickle_payload(monkeypatch):
    """Under ``spawn``, ``coordinated_map`` skips ``_fork_callables``, pickles once, and runs in spawned workers."""
    spawn_ctx = multiprocess.get_context("spawn")
    monkeypatch.setattr(multiprocess, "get_start_method", lambda allow_none=False: "spawn")
    monkeypatch.setattr(arrow_dataset.mp, "Pool", spawn_ctx.Pool)

    ds = Dataset.from_dict({"text": [f"item-{i}" for i in range(12)]})
    tracker = _InheritanceTracker(scale=2)
    parent_pid = os.getpid()

    mapped = coordinated_map(
        ds,
        _track_inheritance,
        desc="spawn-fallback",
        num_proc=2,
        batched=True,
        batch_size=3,
        remove_columns=["text"],
        fn_kwargs={"tracker": tracker},
    )

    assert mapped["scaled"] == [len(t) * 2 for t in ds["text"]]
    assert all(mapped["unpickled"]), "spawned workers must unpickle from the payload"
    assert all(pid != parent_pid for pid in mapped["worker_pid"])
    assert _InheritanceTracker.pickles == 1
    assert coordination._fork_callables == {}


@pytest.mark.parametrize("disk_backed", [False, True], ids=["in-memory", "disk-balanced"])
@pytest.mark.parametrize("pack_sequences", [False, True], ids=["unpacked", "packed"])
def test_gigatoken_proxy_matches_hf_across_fork_workers(
    bpe_tokenizer, tmp_path, monkeypatch, disk_backed, pack_sequences
):
    """``GigatokenTokenizerProxy`` stays fork-safe with ``_compat`` live even after parent batch encodes."""
    pytest.importorskip("gigatoken")
    proxy = resolve_tokenizer_backend(bpe_tokenizer, "gigatoken")
    assert type(proxy) is GigatokenTokenizerProxy
    assert proxy._compat is not None

    # Exercise a parent batch encode before forking (initializes gigatoken's parent Rayon pool).
    warmup_texts = ["The quick brown fox jumps over the lazy dog. " * 20] * 64
    assert len(proxy(warmup_texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]) == 64

    texts = (
        ["The quick brown fox jumps over the lazy dog. " * 20] * 12
        + ["", None, "   ", f"before {_SPECIAL} middle {_EOS} {_ADDED} after", "Ünïcodé — em—dash… 🚀🔥 日本語"]
        + ["Alpha beta gamma delta."] * 30
    )
    raw = Dataset.from_dict({"text": texts, "extra": list(range(len(texts)))})
    dataset = _save_and_load(raw, tmp_path / "gt_src") if disk_backed else raw

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    hf_out = tokenize_dataset(
        dataset,
        bpe_tokenizer,
        PreprocessingConfig(
            model_name_or_path="fake/bpe",
            mode="text",
            max_length=32,
            pack_sequences=pack_sequences,
            num_proc=2,
            tokenizer_backend="hf",
        ),
    )

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "gt"))
    gt_out = tokenize_dataset(
        dataset,
        proxy,
        PreprocessingConfig(
            model_name_or_path="fake/bpe",
            mode="text",
            max_length=32,
            pack_sequences=pack_sequences,
            num_proc=2,
            tokenizer_backend="gigatoken",
        ),
    )

    assert gt_out.column_names == hf_out.column_names
    assert gt_out.features == hf_out.features
    assert gt_out[:] == hf_out[:]
    assert coordination._fork_callables == {}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
