#!/usr/bin/env python
"""Batched raw-text tokenization: parity with per-row tokenization, folded rejection filtering, packed
``attention_mask`` omission, BPE cache resizing without mutating ``to_str()``, and cache-key cleanliness."""

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

from halo.data.pipeline import map_cache_key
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
