#!/usr/bin/env python
"""Batched raw-text tokenization: parity with per-row tokenization, folded rejection filtering, packed
``attention_mask`` omission, BPE cache resizing without mutating ``to_str()``, and cache-key cleanliness."""

import copy
import logging
import os
import subprocess

import pyarrow as pa
import pytest
from datasets import Dataset, Features, List, Value
from datasets.formatting.formatting import LazyBatch, PythonFormatter
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast

from halo.data.bpe import encoder as bpe_encoder
from halo.data.bpe.encoder import (
    QWEN2_PATTERN,
    Encoder,
    resolve_cached_encoder,
    resolve_cached_encoder_key,
    supports_fast_batch_encode,
)
from halo.data.pipeline import coordinated_map as coordinated_map_mod
from halo.data.pipeline import map_cache_key, text_rows
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR, map_cache_file_name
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


@pytest.mark.parametrize("append_eos", [False, True], ids=["no-eos", "eos"])
def test_fast_batch_encode_parity_and_skips_tokenizer_call(bpe_tokenizer, monkeypatch, append_eos):
    """Plain fast tokenizers bypass ``PreTrainedTokenizerBase.__call__`` via ``encode_batch_fast`` with exact parity
    on special tokens, added tokens, unicode, empty and whitespace-only texts, without mutating ``to_str()``."""
    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "",
        "   ",
        "\t\n  ",
        f"{_SPECIAL}{_EOS}",
        f"before {_SPECIAL} middle {_ADDED} {_EOS} after",
        "Ünïcodé — em—dash… quotes and emoji 🚀🔥 日本語",
        "Short.",
    ]
    expected = _reference_text_rows(texts, bpe_tokenizer, max_length=64, append_eos=append_eos, truncate=False)
    before = bpe_tokenizer.backend_tokenizer.to_str()

    def _fail_if_called(self, *args, **kwargs):
        raise AssertionError("fast batch path should call backend_tokenizer.encode_batch_fast, not tokenizer.__call__")

    monkeypatch.setattr(PreTrainedTokenizerBase, "__call__", _fail_if_called)
    processor = build_text_row_processor(
        bpe_tokenizer, max_length=64, append_eos=append_eos, truncate=False, include_attention_mask=False
    )
    out = processor({"text": texts})

    assert out["input_ids"] == expected
    assert bpe_tokenizer.backend_tokenizer.to_str() == before


def test_gigatoken_proxy_not_bypassed_by_fast_batch_encode(bpe_tokenizer, monkeypatch):
    """``GigatokenTokenizerProxy`` spoofs ``__class__`` and forwards ``.backend_tokenizer``, so guard 2 must route it
    through ``GigatokenTokenizerProxy.__call__`` instead of ``encode_batch_fast``."""
    pytest.importorskip("gigatoken")
    proxy = resolve_tokenizer_backend(bpe_tokenizer, "gigatoken")
    texts = [
        "The quick brown fox jumps.",
        "",
        "   ",
        f"before {_SPECIAL} {_ADDED} {_EOS} after",
        "Ünïcodé — em—dash… 🚀🔥 日本語",
    ]
    expected = build_text_row_processor(
        bpe_tokenizer, max_length=64, append_eos=True, truncate=True, include_attention_mask=False
    )({"text": texts})["input_ids"]

    calls: list[tuple[bool, dict]] = []
    orig_call = GigatokenTokenizerProxy.__call__

    def _record_call(self, text=None, **kwargs):
        calls.append((isinstance(text, list), dict(kwargs)))
        return orig_call(self, text, **kwargs)

    monkeypatch.setattr(GigatokenTokenizerProxy, "__call__", _record_call)
    processor = build_text_row_processor(
        proxy, max_length=64, append_eos=True, truncate=True, include_attention_mask=False
    )
    out = processor({"text": texts})

    assert len(calls) == 1
    assert calls[0][0] is True
    assert calls[0][1].get("return_attention_mask") is False
    assert calls[0][1].get("return_token_type_ids") is False
    assert out["input_ids"] == expected


@pytest.mark.parametrize("mode", ["padding", "truncation"])
def test_fast_batch_encode_falls_back_with_backend_padding_or_truncation(bpe_tokenizer, monkeypatch, mode):
    """Active backend ``padding`` or ``truncation`` falls back to ``tokenizer(...)``, matches old ids, and is never
    mutated by ``build_text_row_processor``."""
    tok_copy = copy.deepcopy(bpe_tokenizer)
    ref_tok = copy.deepcopy(bpe_tokenizer)
    if mode == "padding":
        for tok in (tok_copy, ref_tok):
            tok.backend_tokenizer.enable_padding(length=24, pad_id=tok.pad_token_id, pad_token=tok.pad_token)
    else:
        for tok in (tok_copy, ref_tok):
            tok.backend_tokenizer.enable_truncation(max_length=3)

    texts = [
        "Short.",
        "",
        "   ",
        "The quick brown fox jumps over the lazy dog.",
        f"before {_SPECIAL} {_ADDED} after",
    ]
    non_empty = [text for text in texts if text]
    # Anti-vacuity: bypassing the guard would silently pad or truncate these rows.
    raw_fast_ids = [
        encoding.ids for encoding in tok_copy.backend_tokenizer.encode_batch_fast(non_empty, add_special_tokens=False)
    ]
    expected_unpadded = [
        bpe_tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in non_empty
    ]
    assert raw_fast_ids != expected_unpadded

    expected = _reference_text_rows(texts, ref_tok, max_length=64, append_eos=True, truncate=True)
    before = tok_copy.backend_tokenizer.to_str()
    fixture_before = bpe_tokenizer.backend_tokenizer.to_str()

    calls: list[list[str]] = []
    orig_call = PreTrainedTokenizerBase.__call__

    def _record_call(self, text=None, *args, **kwargs):
        calls.append(text)
        return orig_call(self, text, *args, **kwargs)

    monkeypatch.setattr(PreTrainedTokenizerBase, "__call__", _record_call)
    processor = build_text_row_processor(
        tok_copy, max_length=64, append_eos=True, truncate=True, include_attention_mask=False
    )
    # Guard evaluation itself must not mutate backend_tokenizer.
    assert tok_copy.backend_tokenizer.to_str() == before

    out = processor({"text": texts})

    assert len(calls) == 1
    assert calls[0] == non_empty
    assert out["input_ids"] == expected
    # HF's own fallback __call__ clears padding/truncation inside set_truncation_and_padding, matching ref_tok.
    assert tok_copy.backend_tokenizer.to_str() == ref_tok.backend_tokenizer.to_str()
    assert bpe_tokenizer.backend_tokenizer.to_str() == fixture_before

    # Across worker processes, the parent process's tokenizer keeps its serialized state unchanged end to end.
    mp_tok = copy.deepcopy(bpe_tokenizer)
    if mode == "padding":
        mp_tok.backend_tokenizer.enable_padding(length=24, pad_id=mp_tok.pad_token_id, pad_token=mp_tok.pad_token)
    else:
        mp_tok.backend_tokenizer.enable_truncation(max_length=3)
    mp_before = mp_tok.backend_tokenizer.to_str()
    config = PreprocessingConfig(
        model_name_or_path="fake/bpe",
        mode="text",
        max_length=64,
        append_eos=True,
        pack_sequences=False,
        num_proc=2,
    )
    mp_out = tokenize_dataset(Dataset.from_dict({"text": texts}), mp_tok, config)
    assert mp_out["input_ids"] == expected
    assert mp_tok.backend_tokenizer.to_str() == mp_before


def test_fast_batch_encode_falls_back_on_subclass_overrides_and_split_special_tokens(bpe_tokenizer, monkeypatch):
    """Guards 2, 3 and 4 reject ``__call__`` overrides, ``_encode_plus`` overrides and ``split_special_tokens=True``."""
    call_hits: list[int] = []

    class _CustomCallFastTokenizer(PreTrainedTokenizerFast):
        def __call__(self, *args, **kwargs):
            call_hits.append(1)
            return super().__call__(*args, **kwargs)

    encode_plus_hits: list[int] = []

    class _CustomEncodePlusFastTokenizer(PreTrainedTokenizerFast):
        def _encode_plus(self, *args, **kwargs):
            encode_plus_hits.append(1)
            return super()._encode_plus(*args, **kwargs)

    custom_call_tok = _CustomCallFastTokenizer(
        tokenizer_object=Tokenizer.from_str(bpe_tokenizer.backend_tokenizer.to_str()),
        eos_token=_EOS,
        pad_token="<|pad|>",
    )
    build_text_row_processor(custom_call_tok, max_length=32, include_attention_mask=False)({"text": ["Short."]})
    assert call_hits == [1]

    custom_ep_tok = _CustomEncodePlusFastTokenizer(
        tokenizer_object=Tokenizer.from_str(bpe_tokenizer.backend_tokenizer.to_str()),
        eos_token=_EOS,
        pad_token="<|pad|>",
    )
    build_text_row_processor(custom_ep_tok, max_length=32, include_attention_mask=False)({"text": ["Short."]})
    assert encode_plus_hits == [1]

    split_tok = copy.deepcopy(bpe_tokenizer)
    split_tok.split_special_tokens = True
    ref_split_tok = copy.deepcopy(split_tok)
    texts = [f"before {_SPECIAL} after"]
    expected = _reference_text_rows(texts, ref_split_tok, max_length=32, append_eos=True, truncate=True)
    # Anti-vacuity: encode_batch_fast with encode_special_tokens=False keeps _SPECIAL unsplit.
    unsplit = _reference_text_rows(texts, bpe_tokenizer, max_length=32, append_eos=True, truncate=True)
    assert expected != unsplit

    calls: list[int] = []
    orig_call = PreTrainedTokenizerBase.__call__

    def _record_call(self, *args, **kwargs):
        calls.append(1)
        return orig_call(self, *args, **kwargs)

    monkeypatch.setattr(PreTrainedTokenizerBase, "__call__", _record_call)
    out = build_text_row_processor(
        split_tok, max_length=32, append_eos=True, truncate=True, include_attention_mask=False
    )({"text": texts})
    assert calls == [1]
    assert out["input_ids"] == expected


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
    monkeypatch.setattr(tokenization, "resolve_cached_encoder_key", lambda tok: None)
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


def test_native_encoder_refuses_split_special_tokens_and_stays_on_hf_path(qwen2_tokenizer, monkeypatch, caplog):
    """A Qwen2-style tokenizer with ``split_special_tokens=True`` fails the shared predicate, skips both the native
    encoder and ``encode_batch_fast``, and stays on the HF ``__call__`` path with identical ids."""
    assert supports_fast_batch_encode(qwen2_tokenizer)
    assert resolve_cached_encoder_key(qwen2_tokenizer) is not None

    split_tok = copy.deepcopy(qwen2_tokenizer)
    split_tok.split_special_tokens = True
    ref_split_tok = copy.deepcopy(split_tok)

    texts = [f"before {_SPECIAL} after", "The quick brown fox jumps over the lazy dog."]
    expected = _reference_text_rows(texts, ref_split_tok, max_length=32, append_eos=True, truncate=True)
    # Anti-vacuity: bypassing the shared gate would leave _SPECIAL unsplit and disagree with HF __call__.
    unsplit = _reference_text_rows(texts, qwen2_tokenizer, max_length=32, append_eos=True, truncate=True)
    assert expected != unsplit

    assert not supports_fast_batch_encode(split_tok)
    with caplog.at_level(logging.DEBUG, logger="halo.data.bpe.encoder"):
        assert resolve_cached_encoder_key(split_tok) is None
    assert any("Native BPE encoder unsupported" in rec.message for rec in caplog.records)

    calls: list[int] = []
    orig_call = PreTrainedTokenizerBase.__call__

    def _record_call(self, *args, **kwargs):
        calls.append(1)
        return orig_call(self, *args, **kwargs)

    monkeypatch.setattr(PreTrainedTokenizerBase, "__call__", _record_call)
    config = PreprocessingConfig(model_name_or_path="fake/qwen2", mode="text", max_length=32, num_proc=1)
    tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), split_tok, config)
    assert calls == [1]
    assert tokenized["input_ids"] == expected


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


def test_native_arrow_io_fast_path_chunked_large_and_null_fallback(qwen2_tokenizer, monkeypatch):
    """Non-null ``LazyBatch`` Arrow inputs (chunked arrays, ``large_string``) enter ``encode_arrow_batch`` and return
    a schema-identical ``pa.Table``; nulls and plain dicts stay on the Python path."""
    arrow_calls: list[int] = []
    py_calls: list[int] = []
    orig_arrow = Encoder.encode_arrow_batch
    orig_py = Encoder.encode_batch

    def _rec_arrow(self, arr, **kwargs):
        arrow_calls.append(len(arr))
        return orig_arrow(self, arr, **kwargs)

    def _rec_py(self, texts):
        py_calls.append(len(texts))
        return orig_py(self, texts)

    monkeypatch.setattr(Encoder, "encode_arrow_batch", _rec_arrow)
    monkeypatch.setattr(Encoder, "encode_batch", _rec_py)

    proc = build_text_row_processor(
        qwen2_tokenizer, max_length=16, append_eos=True, truncate=True, include_attention_mask=False
    )
    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "",
        f"contains {_SPECIAL} and {_ADDED}",
        "combining mark e\u0301 fallback",
        "Short.",
    ]
    expected = _reference_text_rows(texts, qwen2_tokenizer, max_length=16, append_eos=True, truncate=True)
    expected_schema = Features({"input_ids": List(Value("int32"))}).arrow_schema

    # 1) LazyBatch with multi-chunk ChunkedArray enters Arrow path.
    chunked = pa.chunked_array([pa.array(texts[:2]), pa.array(texts[2:])])
    lazy_batch = LazyBatch(pa.table({"text": chunked}), PythonFormatter())
    out_lazy = proc(lazy_batch)
    assert isinstance(out_lazy, pa.Table)
    assert out_lazy.schema == expected_schema
    assert out_lazy.column("input_ids").to_pylist() == expected
    assert arrow_calls == [len(texts)] and py_calls == []

    # 2) Sliced large_string LazyBatch enters Arrow path.
    large_tbl = pa.table({"text": pa.array(["skip", *texts, "skip"], type=pa.large_string())}).slice(1, len(texts))
    out_large = proc(LazyBatch(large_tbl, PythonFormatter()))
    assert isinstance(out_large, pa.Table)
    assert out_large.schema == expected_schema
    assert out_large.column("input_ids").to_pylist() == expected
    assert len(arrow_calls) == 2 and py_calls == []

    # 3) Null-bearing LazyBatch falls back cleanly to Python path and matches reference.
    null_texts = ["The quick brown fox.", None, "", "Short."]
    null_lazy = LazyBatch(pa.table({"text": pa.array(null_texts)}), PythonFormatter())
    out_null = proc(null_lazy)
    assert isinstance(out_null, dict)
    assert out_null["input_ids"] == _reference_text_rows(
        null_texts, qwen2_tokenizer, max_length=16, append_eos=True, truncate=True
    )
    assert len(arrow_calls) == 2 and len(py_calls) == 1

    # 4) Plain Mapping of lists stays on Python path.
    out_dict = proc({"text": texts})
    assert isinstance(out_dict, dict)
    assert out_dict["input_ids"] == expected
    assert len(arrow_calls) == 2 and len(py_calls) == 2


@pytest.mark.parametrize("pack_sequences", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize("num_proc", [1, 2], ids=["proc1", "proc2"])
def test_native_arrow_io_end_to_end_tokenize_dataset(qwen2_tokenizer, pack_sequences, num_proc, tmp_path, monkeypatch):
    """End-to-end ``tokenize_dataset`` on a non-null dataset hits the Arrow fast path and matches HF bit-for-bit."""
    non_null_texts = [t for t in _NATIVE_INTEGRATION_TEXTS if t is not None] * 4
    dataset = Dataset.from_dict({"text": non_null_texts})
    config = PreprocessingConfig(
        model_name_or_path="fake/qwen2",
        mode="text",
        max_length=16,
        pack_sequences=pack_sequences,
        num_proc=num_proc,
    )

    arrow_calls: list[int] = []
    if num_proc == 1:
        orig_arrow = Encoder.encode_arrow_batch

        def _rec_arrow(self, arr, **kwargs):
            arrow_calls.append(len(arr))
            return orig_arrow(self, arr, **kwargs)

        monkeypatch.setattr(Encoder, "encode_arrow_batch", _rec_arrow)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "native_arrow"))
    native_out = tokenize_dataset(dataset, qwen2_tokenizer, config)
    if num_proc == 1:
        assert arrow_calls, "Expected non-null tokenize_dataset to invoke encode_arrow_batch"

    monkeypatch.setattr(text_rows, "resolve_cached_encoder_key", lambda tok: None)
    monkeypatch.setattr(tokenization, "resolve_cached_encoder_key", lambda tok: None)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_ref"))
    hf_out = tokenize_dataset(dataset, qwen2_tokenizer, config)

    assert native_out.column_names == hf_out.column_names
    assert native_out.data.schema == hf_out.data.schema
    assert native_out[:] == hf_out[:]


@pytest.mark.parametrize("pack_sequences", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize("append_eos", [True, False], ids=["eos_on", "eos_off"])
@pytest.mark.parametrize("num_proc", [1, 4], ids=["threads1", "threads4"])
def test_threaded_native_text_map_matches_coordinated_map(
    qwen2_tokenizer, pack_sequences, append_eos, num_proc, tmp_path, monkeypatch, caplog
):
    """Multi-block threaded native text tokenization matches ``coordinated_map`` byte-for-byte across
    over-``max_length`` truncation, empty/null drops, shuffled ``_indices``, ``append_eos`` on/off,
    unpacked and packed schemas, single cache file, and ``OperationClock`` map logs."""
    long_doc = " ".join(["The quick brown fox jumps over the lazy dog."] * 12)
    base_rows: list[str | None] = [
        "",
        None,
        long_doc,
        "Short.",
        f"before {_SPECIAL} middle {_ADDED} after",
        "combining mark e\u0301 and \u1100\u1161",
        "Ünïcodé — em—dash… quotes and emoji 🚀🔥 日本語",
        "",
        None,
    ]
    # >2x _NATIVE_TEXT_BLOCK_ROWS so multi-thread streaming spans multiple blocks and exercises ordering.
    raw = (base_rows * 140)[:1210]
    dataset = Dataset.from_dict({"text": raw, "extra": list(range(len(raw)))}).shuffle(seed=42).select(range(1150))
    assert dataset._indices is not None

    config = PreprocessingConfig(
        model_name_or_path="fake/qwen2",
        mode="text",
        max_length=16,
        pack_sequences=pack_sequences,
        append_eos=append_eos,
        num_proc=num_proc,
    )

    native_calls: list[int] = []
    cmap_calls: list[int] = []
    orig_native = tokenization.coordinated_native_text_map
    orig_cmap = tokenization.coordinated_map

    def _spy_native(*args, **kwargs):
        native_calls.append(1)
        return orig_native(*args, **kwargs)

    def _spy_cmap(*args, **kwargs):
        cmap_calls.append(1)
        return orig_cmap(*args, **kwargs)

    monkeypatch.setattr(tokenization, "coordinated_native_text_map", _spy_native)
    monkeypatch.setattr(tokenization, "coordinated_map", _spy_cmap)

    native_cache = tmp_path / "native_cache"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(native_cache))
    with caplog.at_level(logging.INFO, logger="halo.data.pipeline.coordinated_map"):
        native_out = tokenize_dataset(dataset, qwen2_tokenizer, config, "train")

    assert native_calls == [1] and cmap_calls == []
    assert len(native_out.cache_files) == 1
    assert native_out.cache_files[0]["filename"].startswith(str(native_cache))
    assert getattr(native_out, CACHE_KEY_ATTR, None) == os.path.basename(native_out.cache_files[0]["filename"])

    map_logs = [rec.message for rec in caplog.records]
    assert any("[map operation (tokenizing train)] Main (rank 0)..." in m for m in map_logs)
    assert any("[map operation (tokenizing train)] Main (rank 0) completed" in m for m in map_logs)

    # Reference through coordinated_map (native encoder disabled on both tokenization and text_rows).
    monkeypatch.setattr(tokenization, "resolve_cached_encoder_key", lambda tok: None)
    monkeypatch.setattr(text_rows, "resolve_cached_encoder_key", lambda tok: None)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cmap_cache"))
    ref_out = tokenize_dataset(dataset, qwen2_tokenizer, config, "train")

    assert cmap_calls == [1]
    assert native_out.column_names == ref_out.column_names
    assert native_out.features == ref_out.features
    assert native_out.data.schema == ref_out.data.schema
    assert native_out.format == ref_out.format
    assert len(native_out) == len(ref_out)
    for col in ref_out.column_names:
        for idx, (got_row, exp_row) in enumerate(zip(native_out[col], ref_out[col], strict=True)):
            assert got_row == exp_row, f"Mismatch in column {col!r} at row {idx}"
    if not pack_sequences:
        assert max(len(ids) for ids in native_out["input_ids"]) <= config.max_length
    if append_eos:
        assert all(ids[-1] == qwen2_tokenizer.eos_token_id for ids in native_out["input_ids"])
    else:
        assert any(ids[-1] != qwen2_tokenizer.eos_token_id for ids in native_out["input_ids"])


def test_threaded_native_text_map_reuses_cache_file(qwen2_tokenizer, tmp_path, monkeypatch):
    """A second ``tokenize_dataset`` call with identical inputs loads the cached Arrow file without re-encoding;
    changing ``max_length`` or ``append_eos`` misses the cache and re-encodes."""
    dataset = Dataset.from_dict({"text": ["The quick brown fox jumps over the lazy dog.", "", "Short."] * 20})
    config = PreprocessingConfig(
        model_name_or_path="fake/qwen2", mode="text", max_length=16, pack_sequences=False, num_proc=2
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "shared_cache"))

    encode_calls: list[int] = []
    orig_arrow = Encoder.encode_arrow_batch

    def _rec_arrow(self, arr, **kwargs):
        encode_calls.append(len(arr))
        return orig_arrow(self, arr, **kwargs)

    monkeypatch.setattr(Encoder, "encode_arrow_batch", _rec_arrow)

    first = tokenize_dataset(dataset, qwen2_tokenizer, config, "train")
    assert len(encode_calls) >= 1
    first_calls = len(encode_calls)

    second = tokenize_dataset(dataset, qwen2_tokenizer, config, "train")
    assert len(encode_calls) == first_calls, "Expected cache hit on identical second call"
    assert first.cache_files == second.cache_files
    assert getattr(first, CACHE_KEY_ATTR) == getattr(second, CACHE_KEY_ATTR)
    assert first.data.schema == second.data.schema
    assert first[:] == second[:]

    # Changing append_eos must miss cache and produce different rows.
    no_eos_config = PreprocessingConfig(
        model_name_or_path="fake/qwen2",
        mode="text",
        max_length=16,
        pack_sequences=False,
        append_eos=False,
        num_proc=2,
    )
    third = tokenize_dataset(dataset, qwen2_tokenizer, no_eos_config, "train")
    assert len(encode_calls) > first_calls
    assert third.cache_files != first.cache_files
    assert third["input_ids"] != first["input_ids"]


def test_threaded_native_text_map_preserves_format_drops_empty_split_and_scales_follower_threads(
    qwen2_tokenizer, tmp_path, monkeypatch
):
    """Preserves dataset format, rejects all-dropped splits, handles ``eos_token_id=None`` and ``max_length=0``,
    and scales follower-rank thread counts by ``local_world_size``."""
    # 1) Format preservation (torch format).
    ds = Dataset.from_dict({"text": ["The quick brown fox.", "Short."]}).with_format("torch")
    cfg = PreprocessingConfig(
        model_name_or_path="fake/qwen2", mode="text", max_length=16, pack_sequences=False, num_proc=2
    )
    out = tokenize_dataset(ds, qwen2_tokenizer, cfg, "train")
    assert out.format["type"] == "torch"
    assert out.format["columns"] == ["input_ids", "attention_mask"]

    # 2) All-null/empty split fails loud via _report_dropped_rows.
    all_empty = Dataset.from_dict({"text": ["", None, ""]})
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(all_empty, qwen2_tokenizer, cfg, "train")

    # 3) max_length=0 with append_eos=False drops every post-truncation empty row and fails loud.
    zero_cfg = PreprocessingConfig(
        model_name_or_path="fake/qwen2", mode="text", max_length=0, pack_sequences=False, append_eos=False, num_proc=2
    )
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(Dataset.from_dict({"text": ["hello", "world"]}), qwen2_tokenizer, zero_cfg, "train")

    # 4) Follower-rank thread count scales down by local_world_size.
    seen_num_proc: list[int] = []
    orig_write = coordinated_map_mod._write_native_text_cache

    def _spy_write(*args, **kwargs):
        seen_num_proc.append(kwargs["num_proc"])
        return orig_write(*args, **kwargs)

    monkeypatch.setattr(coordinated_map_mod, "_write_native_text_cache", _spy_write)
    monkeypatch.setattr(coordinated_map_mod, "is_fs_load_rank", lambda: False)
    monkeypatch.setattr(coordinated_map_mod, "get_local_world_size", lambda: 4)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "follower_cache"))
    follower_cfg = PreprocessingConfig(
        model_name_or_path="fake/qwen2", mode="text", max_length=16, pack_sequences=False, num_proc=8
    )
    tokenize_dataset(Dataset.from_dict({"text": ["The quick brown fox.", "Short."]}), qwen2_tokenizer, follower_cfg)
    assert seen_num_proc == [2]


def test_threaded_native_text_map_falls_back_to_coordinated_map_for_unsupported_configs(
    qwen2_tokenizer, bpe_tokenizer, tmp_path, monkeypatch
):
    """Non-native tokenizers, unsupported tokenizer overrides, non-string text columns, chat mode, and
    ``train_on_completions_only`` stay on ``coordinated_map``."""
    native_calls: list[int] = []
    cmap_calls: list[int] = []
    orig_native = tokenization.coordinated_native_text_map
    orig_cmap = tokenization.coordinated_map

    def _spy_native(*args, **kwargs):
        native_calls.append(1)
        return orig_native(*args, **kwargs)

    def _spy_cmap(*args, **kwargs):
        cmap_calls.append(1)
        return orig_cmap(*args, **kwargs)

    monkeypatch.setattr(tokenization, "coordinated_native_text_map", _spy_native)
    monkeypatch.setattr(tokenization, "coordinated_map", _spy_cmap)

    ds = Dataset.from_dict({"text": ["The quick brown fox.", "Short."]})

    # 1) Non-native tokenizer.
    tokenize_dataset(
        ds,
        bpe_tokenizer,
        PreprocessingConfig(model_name_or_path="fake/bpe", mode="text", max_length=16, num_proc=1),
    )
    assert native_calls == [] and len(cmap_calls) == 1

    # 2) Unsupported tokenizer override (split_special_tokens=True).
    split_tok = copy.deepcopy(qwen2_tokenizer)
    split_tok.split_special_tokens = True
    tokenize_dataset(
        ds,
        split_tok,
        PreprocessingConfig(model_name_or_path="fake/qwen2", mode="text", max_length=16, num_proc=1),
    )
    assert native_calls == [] and len(cmap_calls) == 2

    # 3) Non-string text column.
    int_ds = Dataset.from_dict({"text": [1, 2, 3]})
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(
            int_ds,
            qwen2_tokenizer,
            PreprocessingConfig(model_name_or_path="fake/qwen2", mode="text", max_length=16, num_proc=1),
        )
    assert native_calls == [] and len(cmap_calls) == 3

    # 4) train_on_completions_only=True stays on coordinated_map.
    monkeypatch.setattr(tokenization, "_bake_labels", lambda tok_ds, *a, **kw: tok_ds)
    monkeypatch.setattr(tokenization, "_reject_fully_masked_labels", lambda tok_ds, split: None)
    cfg_comp = PreprocessingConfig(model_name_or_path="fake/qwen2", mode="text", max_length=16, num_proc=1)
    cfg_comp.train_on_completions_only = True
    tokenize_dataset(ds, qwen2_tokenizer, cfg_comp)
    assert native_calls == [] and len(cmap_calls) == 4

    # 5) Chat mode stays on coordinated_map.
    chat_tok = copy.deepcopy(qwen2_tokenizer)
    chat_tok.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    chat_ds = Dataset.from_dict({"prompt": [[{"role": "user", "content": "Short."}]]})
    cfg_chat = PreprocessingConfig(
        model_name_or_path="fake/qwen2",
        mode="chat",
        max_length=16,
        num_proc=1,
        train_on_completions_only=False,
    )
    tokenize_dataset(chat_ds, chat_tok, cfg_chat, eos_token_ids=frozenset({chat_tok.eos_token_id}))
    assert native_calls == [] and len(cmap_calls) == 5


def test_coordinated_native_text_map_cache_key_isolates_and_keys_native_params(qwen2_tokenizer, tmp_path, monkeypatch):
    """Direct ``coordinated_native_text_map`` calls key every native parameter (so changing ``cap``, ``add_eos``,
    ``truncate``, ``eos_id``, ``text_column``, or ``cache_key_extras`` with the same ``map_fn`` changes the cache file
    name), isolate their cache namespace from ``coordinated_map``, and reject ignored kwargs."""
    encoder_key = resolve_cached_encoder_key(qwen2_tokenizer)
    assert encoder_key is not None
    native_encoder = resolve_cached_encoder(encoder_key, qwen2_tokenizer)
    assert native_encoder is not None

    long_doc = " ".join(["The quick brown fox jumps over the lazy dog."] * 4)
    dataset = Dataset.from_dict({"text": [long_doc, "Short."], "alt": ["Alpha beta gamma.", "Short."]})
    features = Features({"input_ids": List(Value("int32")), "attention_mask": List(Value("int8"))})
    proc = build_text_row_processor(
        qwen2_tokenizer, max_length=16, append_eos=True, truncate=True, include_attention_mask=True
    )
    eos_id = qwen2_tokenizer.eos_token_id
    assert eos_id is not None

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "direct_native"))

    def _call(**overrides):
        params = {
            "text_column": "text",
            "native_encoder": native_encoder,
            "features": features,
            "truncate": True,
            "cap": 15,
            "add_eos": True,
            "eos_id": eos_id,
            "include_attention_mask": True,
            "desc": "tokenizing train",
            "num_proc": 1,
        }
        params.update(overrides)
        return coordinated_map_mod.coordinated_native_text_map(dataset, proc, **params)

    base = _call()
    base_key = getattr(base, CACHE_KEY_ATTR)

    # Changing cap or add_eos with the exact same map_fn must produce a distinct cache file and output.
    short_cap = _call(cap=4)
    assert getattr(short_cap, CACHE_KEY_ATTR) != base_key
    assert short_cap["input_ids"] != base["input_ids"]
    assert max(len(ids) for ids in short_cap["input_ids"]) <= 5

    no_eos = _call(add_eos=False)
    assert getattr(no_eos, CACHE_KEY_ATTR) != base_key
    assert no_eos["input_ids"] != base["input_ids"]
    assert all(ids[-1] != eos_id for ids in no_eos["input_ids"])

    # Every other native parameter and caller cache_key_extras also re-keys the cache file.
    untruncated = _call(truncate=False)
    assert getattr(untruncated, CACHE_KEY_ATTR) != base_key
    assert len(untruncated["input_ids"][0]) > len(base["input_ids"][0])

    alt_eos_id = eos_id + 1
    alt_eos = _call(eos_id=alt_eos_id)
    assert getattr(alt_eos, CACHE_KEY_ATTR) != base_key
    assert all(ids[-1] == alt_eos_id for ids in alt_eos["input_ids"])

    alt_col = _call(text_column="alt")
    assert getattr(alt_col, CACHE_KEY_ATTR) != base_key
    assert alt_col["input_ids"] != base["input_ids"]

    with_extra = _call(cache_key_extras={"caller_tag": "v2"})
    assert getattr(with_extra, CACHE_KEY_ATTR) != base_key

    # Native cache filename must differ from coordinated_map's for the same map_fn, dataset, desc, and features.
    cmap_out = coordinated_map_mod.coordinated_map(
        dataset,
        proc,
        desc="tokenizing train",
        num_proc=1,
        batched=True,
        remove_columns=list(dataset.column_names),
        features=features,
    )
    assert getattr(cmap_out, CACHE_KEY_ATTR) != base_key
    plain_cmap_key = map_cache_file_name("map", proc, dataset, "tokenizing train", {"features": features})
    assert plain_cmap_key != base_key

    # Ignored execution/map kwargs cannot silently enter the cache key.
    for bad_kwarg in ({"keep_in_memory": True}, {"load_from_cache_file": False}, {"batch_size": 128}):
        with pytest.raises(TypeError):
            _call(**bad_kwarg)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
