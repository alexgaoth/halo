#!/usr/bin/env python
"""Batched raw-text tokenization: parity with per-row tokenization, folded rejection filtering, packed
``attention_mask`` omission, BPE cache resizing without mutating ``to_str()``, and cache-key cleanliness."""

import logging
import os
import subprocess

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast

from halo.data.bpe import encoder as bpe_encoder
from halo.data.bpe.encoder import QWEN2_PATTERN, Encoder, resolve_cached_encoder_key
from halo.data.pipeline import map_cache_key, text_rows
from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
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
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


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


class _SingleStringTokenizer:
    """Test double that only accepts a single ``str`` and returns ``[]`` for whitespace-only input."""

    name_or_path = "org/single-string-tokenizer"
    vocab_size = 1000
    bos_token = None
    bos_token_id = None
    eos_token_id = 7

    def __len__(self) -> int:
        return self.vocab_size

    def __call__(self, text, add_special_tokens=True, truncation=False, **kwargs):
        ids = [10 + (i % 50) for i, _ in enumerate(text.split())]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _reference_text_rows(
    texts: list[object],
    tokenizer,
    *,
    max_length: int,
    append_eos: bool,
    truncate: bool,
) -> list[list[int]]:
    """Per-row reference matching the original single-row map + ``is_valid_example`` filter."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    expected = []
    for text in texts:
        if not isinstance(text, str) or not text:
            continue
        ids = list(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        if ids:
            expected.append(ids)
    return expected


@pytest.mark.parametrize("pack_sequences", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize("append_eos", [True, False], ids=["eos", "no-eos"])
@pytest.mark.parametrize("num_proc", [1, 2], ids=["proc1", "proc2"])
def test_batched_text_map_matches_per_row_reference(bpe_tokenizer, pack_sequences, append_eos, num_proc):
    max_length = 12
    texts = [
        "The quick brown fox jumps.",
        "",
        None,
        "   ",
        " ".join(["alpha beta gamma delta"] * 10),
        f"before {_SPECIAL} middle {_EOS} {_ADDED} after",
        "Ünïcodé — em—dash… 🚀🔥 日本語",
        "",
        "Short.",
    ]
    expected = _reference_text_rows(
        texts,
        bpe_tokenizer,
        max_length=max_length,
        append_eos=append_eos,
        truncate=not pack_sequences,
    )
    dataset = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(
        model_name_or_path="fake/bpe",
        mode="text",
        max_length=max_length,
        append_eos=append_eos,
        pack_sequences=pack_sequences,
        num_proc=num_proc,
    )

    tokenized = tokenize_dataset(dataset, bpe_tokenizer, config)

    assert tokenized["input_ids"] == expected
    assert ("attention_mask" in tokenized.column_names) != pack_sequences
    if not pack_sequences:
        assert tokenized["attention_mask"] == [[1] * len(ids) for ids in expected]
    ids_type = tokenized.data.schema.field("input_ids").type
    assert pa.types.is_list(ids_type) or pa.types.is_large_list(ids_type)
    assert ids_type.value_type == pa.int32()


def test_build_text_row_processor_drops_non_string_values(bpe_tokenizer):
    """Non-string cells (None, ints, containers) are dropped without reaching the tokenizer."""
    values = ["The quick brown fox.", None, 42, ["list"], "", "Short."]
    processor = build_text_row_processor(
        bpe_tokenizer, max_length=32, append_eos=True, truncate=True, include_attention_mask=False
    )
    out = processor({"text": values})
    assert list(out) == ["input_ids"]
    assert out["input_ids"] == _reference_text_rows(
        values, bpe_tokenizer, max_length=32, append_eos=True, truncate=True
    )


@pytest.mark.parametrize("append_eos", [False, True], ids=["no-eos", "eos"])
def test_single_string_tokenizer_and_empty_ids_drop(append_eos):
    """A tokenizer that cannot accept a list works identically, and rows whose final ids are empty are dropped."""
    tokenizer = _SingleStringTokenizer()
    texts = ["", None, "   ", "hello world", "one"]
    expected = _reference_text_rows(texts, tokenizer, max_length=16, append_eos=append_eos, truncate=True)
    config = PreprocessingConfig(
        model_name_or_path="fake/word",
        mode="text",
        max_length=16,
        append_eos=append_eos,
        num_proc=1,
    )
    tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)
    assert tokenized["input_ids"] == expected
    assert tokenized["attention_mask"] == [[1] * len(ids) for ids in expected]


@pytest.mark.parametrize("pack_sequences", [False, True], ids=["unpacked", "packed"])
def test_all_rejected_worker_shard_preserves_arrow_schema(bpe_tokenizer, pack_sequences):
    """Worker 0 receives only empty strings while worker 1 receives real rows: pinned ``features=`` prevents a null
    type inference crash when shards concatenate."""
    dataset = Dataset.from_dict({"text": [""] * 20 + ["The quick brown fox."] * 20})
    config = PreprocessingConfig(
        model_name_or_path="fake/bpe",
        mode="text",
        max_length=32,
        pack_sequences=pack_sequences,
        num_proc=2,
    )
    tokenized = tokenize_dataset(dataset, bpe_tokenizer, config)
    assert len(tokenized) == 20
    assert tokenized.data.schema.field("input_ids").type.value_type == pa.int32()


@pytest.mark.parametrize(
    ("pack_sequences", "num_proc"),
    [(False, 1), (True, 1), (True, 2)],
    ids=["unpacked-proc1", "packed-proc1", "packed-proc2"],
)
def test_bake_preserves_tokenizer_to_str_and_avoids_unfingerprintable_warning(
    bpe_tokenizer, monkeypatch, pack_sequences, num_proc
):
    """Resizing the BPE cache never alters ``backend_tokenizer.to_str()``, and the map closure captures only
    fingerprintable objects."""
    before = bpe_tokenizer.backend_tokenizer.to_str()
    warnings_seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        map_cache_key,
        "_warn_unfingerprintable",
        lambda owner, kind: warnings_seen.append((owner, kind)),
    )

    dataset = Dataset.from_dict({"text": ["The quick brown fox jumps over the lazy dog.", "", "Short."]})
    config = PreprocessingConfig(
        model_name_or_path="fake/bpe",
        mode="text",
        max_length=32,
        pack_sequences=pack_sequences,
        num_proc=num_proc,
    )
    baked = preprocess_dataset(dataset, bpe_tokenizer, config)["train"]

    assert len(baked) > 0
    assert bpe_tokenizer.backend_tokenizer.to_str() == before
    assert warnings_seen == []


def test_bpe_cache_resize_runs_once_per_processor_and_skips_non_bpe():
    """``_resize_cache`` is invoked once on the first batch with the configured capacity, and tokenizers lacking it
    are skipped cleanly."""
    calls: list[int] = []

    class _FakeModel:
        def _resize_cache(self, capacity: int) -> None:
            calls.append(capacity)

    class _FakeBackend:
        model = _FakeModel()

    class _FakeBpeTokenizer(_SingleStringTokenizer):
        backend_tokenizer = _FakeBackend()

    processor = build_text_row_processor(_FakeBpeTokenizer(), max_length=16, include_attention_mask=False)
    processor({"text": ["first batch"]})
    processor({"text": ["second batch"]})
    assert calls == [100_000]

    class _NonBpeTokenizer(_SingleStringTokenizer):
        backend_tokenizer = type("_Backend", (), {"model": object()})()

    non_bpe = build_text_row_processor(_NonBpeTokenizer(), max_length=16, include_attention_mask=False)
    assert non_bpe({"text": ["still works"]}) == {"input_ids": [[10, 11, 7]]}


def test_text_mode_skips_separate_filter_pass_and_reports_rejections(bpe_tokenizer, monkeypatch):
    """Text mode folds rejection filtering into the batched map, reports counts, and fails loud when all rows drop."""

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("coordinated_filter must not run in text mode")

    monkeypatch.setattr(tokenization, "coordinated_filter", _fail_if_called)
    reported: list[tuple[int, int, str]] = []
    monkeypatch.setattr(
        tokenization,
        "report_rejected_rows",
        lambda original, kept, context: reported.append((original, kept, context)),
    )

    config = PreprocessingConfig(model_name_or_path="fake/bpe", mode="text", max_length=32, num_proc=1)
    raw = Dataset.from_dict({"text": ["", "The quick brown fox.", None, "Short."]})
    tokenized = tokenize_dataset(raw, bpe_tokenizer, config)
    assert len(tokenized) == 2
    assert len(reported) == 1 and reported[0][:2] == (4, 2)

    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(Dataset.from_dict({"text": ["", ""]}), bpe_tokenizer, config)


def test_text_processor_cache_key_distinguishes_knobs(bpe_tokenizer):
    """Every output-affecting knob of ``build_text_row_processor`` enters the coordinated-map cache key."""
    dataset = Dataset.from_dict({"text": ["alpha", "beta"]})

    def cache_name(**kwargs) -> str:
        proc = build_text_row_processor(bpe_tokenizer, max_length=kwargs.pop("max_length", 32), **kwargs)
        return map_cache_file_name("map", proc, dataset, "tokenizing train", {"batched": True})

    base = cache_name()
    assert cache_name(include_attention_mask=False) != base
    assert cache_name(truncate=False) != base
    assert cache_name(append_eos=False) != base
    assert cache_name(max_length=64) != base
    assert cache_name(text_field="body") != base


@pytest.mark.parametrize("pack_sequences", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize("num_proc", [1, 2], ids=["proc1", "proc2"])
def test_gigatoken_backend_batched_text_parity(bpe_tokenizer, pack_sequences, num_proc, tmp_path, monkeypatch):
    """``GigatokenTokenizerProxy`` spoofs ``__class__`` and enters the batched ``list[str]`` path with
    ``return_attention_mask=False, return_token_type_ids=False``; verify exact parity with ``hf``."""
    pytest.importorskip("gigatoken")
    proxy = resolve_tokenizer_backend(bpe_tokenizer, "gigatoken")
    assert type(proxy) is GigatokenTokenizerProxy
    assert isinstance(proxy, PreTrainedTokenizerBase)

    texts = [
        "The quick brown fox jumps.",
        "",
        None,
        "   ",
        " ".join(["alpha beta gamma delta"] * 10),
        f"before {_SPECIAL} middle {_EOS} {_ADDED} after",
        "Ünïcodé — em—dash… 🚀🔥 日本語",
        "",
        "Short.",
    ]
    dataset = Dataset.from_dict({"text": texts})

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    hf_config = PreprocessingConfig(
        model_name_or_path="fake/bpe",
        mode="text",
        max_length=12,
        pack_sequences=pack_sequences,
        num_proc=num_proc,
        tokenizer_backend="hf",
    )
    hf_out = tokenize_dataset(dataset, bpe_tokenizer, hf_config)

    calls: list[tuple[bool, dict]] = []
    if num_proc == 1:
        orig_call = GigatokenTokenizerProxy.__call__

        def _record_call(self, text=None, **kwargs):
            calls.append((isinstance(text, list), dict(kwargs)))
            return orig_call(self, text, **kwargs)

        monkeypatch.setattr(GigatokenTokenizerProxy, "__call__", _record_call)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "gigatoken"))
    gt_config = PreprocessingConfig(
        model_name_or_path="fake/bpe",
        mode="text",
        max_length=12,
        pack_sequences=pack_sequences,
        num_proc=num_proc,
        tokenizer_backend="gigatoken",
    )
    gt_out = tokenize_dataset(dataset, proxy, gt_config)

    if num_proc == 1:
        assert calls, "GigatokenTokenizerProxy.__call__ was not invoked"
        assert all(is_batch for is_batch, _ in calls)
        assert all(
            kw.get("return_attention_mask") is False and kw.get("return_token_type_ids") is False for _, kw in calls
        )
    assert gt_out.column_names == hf_out.column_names
    assert gt_out[:] == hf_out[:]


@pytest.fixture(scope="module")
def qwen2_tokenizer() -> PreTrainedTokenizerFast:
    """In-memory Qwen2-style fast tokenizer (NFC + Qwen2 Split + ByteLevel + BPE) accepted by the native encoder."""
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
        special_tokens=[_EOS, _SPECIAL, "<|pad|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(
        [*_CORPUS, "I'm sure you'll see he's got what they're doing. 12345!\r\n  trailing   "],
        trainer,
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=_EOS, pad_token="<|pad|>")
    tokenizer.add_tokens([_ADDED])
    return tokenizer


@pytest.fixture(scope="module")
def cached_qwen25_tokenizer() -> PreTrainedTokenizerFast:
    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    except Exception as exc:
        pytest.skip(f"Qwen/Qwen2.5-0.5B not present in local HF cache: {exc}")


_NATIVE_INTEGRATION_TEXTS = [
    "The quick brown fox jumps over the lazy dog. I'm sure they're here.",
    "",
    None,
    "   ",
    " ".join(["alpha beta gamma delta"] * 10),
    f"before {_SPECIAL} middle {_EOS} {_ADDED} after",
    "combining mark e\u0301 and hangul \u1100\u1161 and long s 'ſ",
    "Ünïcodé — em—dash… 🚀🔥 日本語 한국어",
    "def f(x):\n\treturn x * 2  # comment\r\n\r\n",
    "Short.",
]


def _assert_native_matches_hf(
    tokenizer: PreTrainedTokenizerFast,
    *,
    pack_sequences: bool,
    num_proc: int,
    tmp_path,
    monkeypatch,
) -> None:
    dataset = Dataset.from_dict({"text": _NATIVE_INTEGRATION_TEXTS})
    config = PreprocessingConfig(
        model_name_or_path="fake/qwen2",
        mode="text",
        max_length=16,
        pack_sequences=pack_sequences,
        num_proc=num_proc,
    )

    resize_calls: list[int] = []
    orig_resize = text_rows._resize_bpe_cache
    monkeypatch.setattr(text_rows, "_resize_bpe_cache", lambda tok, cap: resize_calls.append(cap))

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "native"))
    native_out = tokenize_dataset(dataset, tokenizer, config)
    if num_proc == 1:
        assert resize_calls == [], "_resize_bpe_cache must be skipped when native path is active"

    monkeypatch.setattr(text_rows, "_resize_bpe_cache", orig_resize)
    monkeypatch.setattr(text_rows, "resolve_cached_encoder_key", lambda tok: None)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    hf_out = tokenize_dataset(dataset, tokenizer, config)

    assert native_out.column_names == hf_out.column_names
    assert native_out[:] == hf_out[:]
    assert len(native_out) > 0


@pytest.mark.parametrize("pack_sequences", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize("num_proc", [1, 2], ids=["proc1", "proc2"])
def test_native_text_map_matches_hf_synthetic_qwen2(qwen2_tokenizer, pack_sequences, num_proc, tmp_path, monkeypatch):
    assert resolve_cached_encoder_key(qwen2_tokenizer) is not None
    _assert_native_matches_hf(
        qwen2_tokenizer,
        pack_sequences=pack_sequences,
        num_proc=num_proc,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )


@pytest.mark.parametrize("pack_sequences", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize("num_proc", [1, 2], ids=["proc1", "proc2"])
def test_native_text_map_matches_hf_cached_qwen25(
    cached_qwen25_tokenizer, pack_sequences, num_proc, tmp_path, monkeypatch
):
    assert resolve_cached_encoder_key(cached_qwen25_tokenizer) is not None
    _assert_native_matches_hf(
        cached_qwen25_tokenizer,
        pack_sequences=pack_sequences,
        num_proc=num_proc,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )


def test_refused_tokenizer_stays_on_hf_path(bpe_tokenizer):
    """A fast BPE tokenizer outside the native allowlist returns no cache key and stays on HF."""
    assert resolve_cached_encoder_key(bpe_tokenizer) is None
    dataset = Dataset.from_dict({"text": _NATIVE_INTEGRATION_TEXTS})
    config = PreprocessingConfig(model_name_or_path="fake/bpe", mode="text", max_length=16, num_proc=1)
    tokenized = tokenize_dataset(dataset, bpe_tokenizer, config)
    assert tokenized["input_ids"] == _reference_text_rows(
        _NATIVE_INTEGRATION_TEXTS, bpe_tokenizer, max_length=16, append_eos=True, truncate=True
    )


def test_native_processor_closure_captures_only_key_and_avoids_unfingerprintable_warning(qwen2_tokenizer, monkeypatch):
    before = qwen2_tokenizer.backend_tokenizer.to_str()
    warnings_seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        map_cache_key,
        "_warn_unfingerprintable",
        lambda owner, kind: warnings_seen.append((owner, kind)),
    )

    proc = build_text_row_processor(qwen2_tokenizer, max_length=32, include_attention_mask=False)
    cell_values = [cell.cell_contents for cell in (proc.__closure__ or ())]
    assert not any(isinstance(val, Encoder) for val in cell_values)
    expected_key = resolve_cached_encoder_key(qwen2_tokenizer)
    assert expected_key is not None and expected_key in cell_values

    dataset = Dataset.from_dict({"text": ["The quick brown fox jumps over the lazy dog.", "Short."]})
    cache_name = map_cache_file_name("map", proc, dataset, "tokenizing train", {"batched": True})
    assert cache_name.startswith("cache-")
    assert warnings_seen == []
    assert qwen2_tokenizer.backend_tokenizer.to_str() == before


def test_native_encoder_parent_builds_once_and_forked_workers_reuse_it(qwen2_tokenizer, tmp_path, monkeypatch):
    build_log = tmp_path / "builds.log"
    orig_build = bpe_encoder._build_verified_encoder

    def _recording_build(tokenizer, serialized, *, cache_dir=None):
        with open(build_log, "a", encoding="utf-8") as fh:
            fh.write(f"{os.getpid()}\n")
        return orig_build(tokenizer, serialized, cache_dir=cache_dir)

    monkeypatch.setattr(bpe_encoder, "_build_verified_encoder", _recording_build)
    monkeypatch.setattr(bpe_encoder, "_encoder_cache", {})

    dataset = Dataset.from_dict({"text": _NATIVE_INTEGRATION_TEXTS * 4})
    config = PreprocessingConfig(model_name_or_path="fake/qwen2", mode="text", max_length=16, num_proc=2)
    tokenized = tokenize_dataset(dataset, qwen2_tokenizer, config)
    assert len(tokenized) > 0
    assert build_log.read_text(encoding="utf-8").splitlines() == [str(os.getpid())]

    # Spawn-style cache miss in a worker rebuilds lazily from the tokenizer against the warm .so.
    proc = build_text_row_processor(qwen2_tokenizer, max_length=16, include_attention_mask=False)
    bpe_encoder._encoder_cache.clear()
    out = proc({"text": ["The quick brown fox."]})
    assert out["input_ids"] == _reference_text_rows(
        ["The quick brown fox."], qwen2_tokenizer, max_length=16, append_eos=True, truncate=True
    )
    assert len(build_log.read_text(encoding="utf-8").splitlines()) == 2


def test_native_encoder_falls_back_to_hf_when_gxx_missing(qwen2_tokenizer, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cold_cache"))
    monkeypatch.setattr(bpe_encoder, "_encoder_cache", {})
    monkeypatch.setattr(bpe_encoder, "_loaded_libs", {})
    monkeypatch.setattr(bpe_encoder, "_compiler_version", None)
    monkeypatch.setattr(bpe_encoder, "_build_failure_warned", set())

    orig_run = subprocess.run

    def _missing_gxx(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "g++":
            raise FileNotFoundError("No such file or directory: 'g++'")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _missing_gxx)

    dataset = Dataset.from_dict({"text": _NATIVE_INTEGRATION_TEXTS})
    config = PreprocessingConfig(model_name_or_path="fake/qwen2", mode="text", max_length=16, num_proc=1)
    with caplog.at_level(logging.WARNING, logger="halo.data.bpe.encoder"):
        tokenized = tokenize_dataset(dataset, qwen2_tokenizer, config)
        # Second build attempt with the same failure must not emit a duplicate warning.
        assert resolve_cached_encoder_key(qwen2_tokenizer) is None

    warnings = [rec.message for rec in caplog.records if rec.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "g++" in warnings[0]
    assert tokenized["input_ids"] == _reference_text_rows(
        _NATIVE_INTEGRATION_TEXTS, qwen2_tokenizer, max_length=16, append_eos=True, truncate=True
    )


def test_native_encoder_parity_mismatch_still_raises_in_processor(qwen2_tokenizer, monkeypatch):
    monkeypatch.setattr(bpe_encoder, "_encoder_cache", {})
    orig = Encoder.encode_batch

    def _corrupted(self, texts: list[str]) -> list[list[int]]:
        out = orig(self, texts)
        if out and len(out) > 1 and out[1]:
            out[1][0] ^= 1
        return out

    monkeypatch.setattr(Encoder, "encode_batch", _corrupted)
    with pytest.raises(ValueError, match="diverges from backend_tokenizer.encode_batch_fast"):
        build_text_row_processor(qwen2_tokenizer, max_length=16)


def test_gigatoken_proxy_bypasses_native_encoder_on_qwen2(qwen2_tokenizer, tmp_path, monkeypatch):
    pytest.importorskip("gigatoken")
    assert resolve_cached_encoder_key(qwen2_tokenizer) is not None
    proxy = resolve_tokenizer_backend(qwen2_tokenizer, "gigatoken")
    assert type(proxy) is GigatokenTokenizerProxy
    assert resolve_cached_encoder_key(proxy) is None

    calls: list[bool] = []
    orig_call = GigatokenTokenizerProxy.__call__

    def _record_call(self, text=None, **kwargs):
        calls.append(isinstance(text, list))
        return orig_call(self, text, **kwargs)

    monkeypatch.setattr(GigatokenTokenizerProxy, "__call__", _record_call)
    dataset = Dataset.from_dict({"text": _NATIVE_INTEGRATION_TEXTS})

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "gt"))
    gt_out = tokenize_dataset(
        dataset,
        proxy,
        PreprocessingConfig(
            model_name_or_path="fake/qwen2", mode="text", max_length=16, num_proc=1, tokenizer_backend="gigatoken"
        ),
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "native"))
    native_out = tokenize_dataset(
        dataset,
        qwen2_tokenizer,
        PreprocessingConfig(
            model_name_or_path="fake/qwen2", mode="text", max_length=16, num_proc=1, tokenizer_backend="hf"
        ),
    )
    assert calls and all(calls)
    assert gt_out[:] == native_out[:]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
