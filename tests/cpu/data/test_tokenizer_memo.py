#!/usr/bin/env python
"""Bake-scoped tokenizer memo: single ``to_str`` and ``len`` read per bake, invalidation on exit, identical output."""

import json
import types

import pytest
from datasets import Dataset, DatasetDict
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data import tokenizer_memo
from halo.data.bpe import encoder as bpe_encoder
from halo.data.bpe.encoder import QWEN2_PATTERN, resolve_cached_encoder_key
from halo.data.pipeline import coordinated_map, map_cache_key
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.tokenizer_memo import (
    tokenizer_backend_str,
    tokenizer_backend_utf8_and_sha256,
    tokenizer_length,
    tokenizer_memo_scope,
)

_CORPUS = ["The quick brown fox jumps over the lazy dog.", "Alpha beta gamma delta epsilon."]
_CONFIG = PreprocessingConfig(
    model_name_or_path="dummy/qwen2", mode="text", max_length=64, pack_sequences=True, num_proc=1
)


def _build_tokenizer() -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.BPE())
    tok.normalizer, tok.decoder = normalizers.NFC(), decoders.ByteLevel()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(QWEN2_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.train_from_iterator(
        _CORPUS,
        trainers.BpeTrainer(
            vocab_size=384,
            special_tokens=["<|im_end|>", "<|pad|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|pad|>")


def _attach_spies(tok: PreTrainedTokenizerFast, monkeypatch) -> dict[str, int]:
    counts, orig_len, inner = {"to_str": 0, "len": 0}, PreTrainedTokenizerFast.__len__, tok._tokenizer

    class _Spy:
        def to_str(self, *a, **kw) -> str:
            counts["to_str"] += 1
            return inner.to_str(*a, **kw)

        def __getattr__(self, name: str):
            return getattr(inner, name)

    tok._tokenizer = _Spy()
    monkeypatch.setattr(
        PreTrainedTokenizerFast,
        "__len__",
        lambda self: (counts.__setitem__("len", counts["len"] + (self is tok)), orig_len(self))[1],
    )
    return counts


def test_bake_reads_to_str_and_len_once(tmp_path, monkeypatch):
    tok = _build_tokenizer()
    counts = _attach_spies(tok, monkeypatch)
    Dataset.from_dict({"text": _CORPUS * 2}).save_to_disk(raw_dir := tmp_path / "raw")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(prepare_dataset_tool, "PartialState", lambda: types.SimpleNamespace(num_processes=1))
    monkeypatch.setattr(prepare_dataset_tool.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **k: tok))
    monkeypatch.setattr(
        prepare_dataset_tool.AutoConfig,
        "from_pretrained",
        staticmethod(lambda *a, **k: types.SimpleNamespace(model_type="qwen3")),
    )
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(raw_dir), output=str(tmp_path / "out"))
    prepare_dataset_tool.run_dataset_preparation(args, _CONFIG)
    assert counts == {"to_str": 1, "len": 1}


def test_scope_caches_clears_on_exit_and_isolates_objects(monkeypatch):
    tok_a, tok_b = _build_tokenizer(), _build_tokenizer()
    tok_b.add_tokens(["<extra_b>"])
    ds = Dataset.from_dict({"text": _CORPUS})
    proc = build_text_row_processor(tok_a, max_length=64, truncate=False, include_attention_mask=False)
    counts = _attach_spies(tok_a, monkeypatch)

    with tokenizer_memo_scope():
        len_a, len_b = tokenizer_length(tok_a), tokenizer_length(tok_b)
        assert len_b == len_a + 1 and tokenizer_length(tok_a) == len_a
        assert tokenizer_backend_str(tok_a.backend_tokenizer) == tokenizer_backend_str(tok_a.backend_tokenizer)
        cache_before = map_cache_key.map_cache_file_name("map", proc, ds, "tokenize", {"batched": True})
        assert counts == {"to_str": 1, "len": 1}

    tok_a.add_tokens(["<new_e2_token>"])
    assert tokenizer_length(tok_a) == len_a + 1
    assert map_cache_key.map_cache_file_name("map", proc, ds, "tokenize", {"batched": True}) != cache_before


def test_map_cache_name_and_metadata_identical_with_scope(tmp_path, monkeypatch):
    tok = _build_tokenizer()
    ds = DatasetDict({"train": Dataset.from_dict({"text": _CORPUS * 2})})
    real_cache_name, names = map_cache_key.map_cache_file_name, []
    monkeypatch.setattr(
        coordinated_map, "map_cache_file_name", lambda *a, **k: (names.append(n := real_cache_name(*a, **k)), n)[1]
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    res_a = preprocess_dataset(ds, tok, _CONFIG, output_dir=str(tmp_path / "a"))
    names_a, _ = list(names), names.clear()
    with tokenizer_memo_scope():
        _ = tokenizer_length(tok), resolve_cached_encoder_key(tok)
        res_b = preprocess_dataset(ds, tok, _CONFIG, output_dir=str(tmp_path / "b"))

    assert names_a and names == names_a and res_a["train"].to_dict() == res_b["train"].to_dict()
    metas = [
        {k: v for k, v in json.loads((tmp_path / d / "metadata.json").read_text()).items() if k != "created_at"}
        for d in ("a", "b")
    ]
    assert metas[0] == metas[1]


def test_resolve_tokenizer_key_memoized_within_scope(monkeypatch):
    tok_a, tok_b = _build_tokenizer(), _build_tokenizer()
    tok_b.add_tokens(["<extra_key_b>"])
    counts_a = _attach_spies(tok_a, monkeypatch)
    counts_b = _attach_spies(tok_b, monkeypatch)
    real_sha256 = tokenizer_memo.hashlib.sha256
    sha_calls = 0

    def _spy_sha256(data: bytes):
        nonlocal sha_calls
        sha_calls += 1
        return real_sha256(data)

    monkeypatch.setattr(tokenizer_memo.hashlib, "sha256", _spy_sha256)

    with tokenizer_memo_scope():
        key_a1 = bpe_encoder._resolve_tokenizer_key(tok_a)
        key_a2 = bpe_encoder._resolve_tokenizer_key(tok_a)
        enc_a1 = resolve_cached_encoder_key(tok_a)
        enc_a2 = resolve_cached_encoder_key(tok_a)
        key_b1 = bpe_encoder._resolve_tokenizer_key(tok_b)
        key_b2 = bpe_encoder._resolve_tokenizer_key(tok_b)
        assert key_a1 is not None and key_a2 is not None and key_b1 is not None and key_b2 is not None
        assert key_a1[0] == key_a2[0] == enc_a1 == enc_a2
        assert key_a1[1] is key_a2[1]
        assert key_b1[0] == key_b2[0] != key_a1[0]
        assert counts_a["to_str"] == 1 and counts_b["to_str"] == 1
        assert sha_calls == 2

    # Outside any scope, each call recomputes instead of reading a stale cache.
    out_1 = bpe_encoder._resolve_tokenizer_key(tok_a)
    out_2 = bpe_encoder._resolve_tokenizer_key(tok_a)
    assert out_1 is not None and out_2 is not None and out_1[0] == out_2[0] == key_a1[0]
    assert counts_a["to_str"] == 3
    assert sha_calls == 4

    tok_a.add_tokens(["<after_scope_token>"])
    out_3 = bpe_encoder._resolve_tokenizer_key(tok_a)
    assert out_3 is not None and out_3[0] != key_a1[0]
    assert sha_calls == 5


def test_nested_scope_reuses_outer_memo(monkeypatch):
    tok_a, tok_b = _build_tokenizer(), _build_tokenizer()
    tok_b.add_tokens(["<nested_b>"])
    counts_a = _attach_spies(tok_a, monkeypatch)
    counts_b = _attach_spies(tok_b, monkeypatch)
    real_sha256 = tokenizer_memo.hashlib.sha256
    sha_calls = 0

    def _spy_sha256(data: bytes):
        nonlocal sha_calls
        sha_calls += 1
        return real_sha256(data)

    monkeypatch.setattr(tokenizer_memo.hashlib, "sha256", _spy_sha256)

    with tokenizer_memo_scope():
        outer_str = tokenizer_backend_str(tok_a.backend_tokenizer)
        outer_len = tokenizer_length(tok_a)
        with tokenizer_memo_scope():
            assert tokenizer_backend_str(tok_a.backend_tokenizer) == outer_str
            assert tokenizer_length(tok_a) == outer_len
            _, digest_a = tokenizer_backend_utf8_and_sha256(tok_a.backend_tokenizer)
            assert resolve_cached_encoder_key(tok_a) == digest_a
            inner_b_str = tokenizer_backend_str(tok_b.backend_tokenizer)
            inner_b_len = tokenizer_length(tok_b)
        assert tokenizer_backend_str(tok_a.backend_tokenizer) == outer_str
        assert tokenizer_length(tok_a) == outer_len
        assert tokenizer_backend_str(tok_b.backend_tokenizer) == inner_b_str
        assert tokenizer_length(tok_b) == inner_b_len
        assert counts_a == {"to_str": 1, "len": 1}
        assert counts_b == {"to_str": 1, "len": 1}
        assert sha_calls == 1

        with pytest.raises(RuntimeError, match="boom"):
            with tokenizer_memo_scope():
                assert tokenizer_backend_str(tok_a.backend_tokenizer) == outer_str
                raise RuntimeError("boom")
        assert tokenizer_backend_str(tok_a.backend_tokenizer) == outer_str
        assert counts_a == {"to_str": 1, "len": 1}

    assert tokenizer_backend_str(tok_a.backend_tokenizer) == outer_str
    assert tokenizer_length(tok_a) == outer_len
    assert counts_a == {"to_str": 2, "len": 2}


@pytest.mark.parametrize("pack_sequences", [True, False])
def test_tokenize_dataset_memoizes_and_preserves_cache_key(tmp_path, monkeypatch, pack_sequences):
    tok = _build_tokenizer()
    counts = _attach_spies(tok, monkeypatch)
    real_sha256 = tokenizer_memo.hashlib.sha256
    sha_calls = 0

    def _spy_sha256(data: bytes):
        nonlocal sha_calls
        sha_calls += 1
        return real_sha256(data)

    monkeypatch.setattr(tokenizer_memo.hashlib, "sha256", _spy_sha256)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))

    captured: list[tuple[tuple, dict, str]] = []
    real_cache_name = map_cache_key.map_cache_file_name

    def _spy_cache_name(*args, **kwargs):
        name = real_cache_name(*args, **kwargs)
        captured.append((args, kwargs, name))
        return name

    monkeypatch.setattr(coordinated_map, "map_cache_file_name", _spy_cache_name)

    ds = Dataset.from_dict({"text": _CORPUS * 2})
    cfg = PreprocessingConfig(
        model_name_or_path="dummy/qwen2",
        mode="text",
        max_length=64,
        pack_sequences=pack_sequences,
        num_proc=1,
    )
    tokenized = tokenize_dataset(ds, tok, cfg, split_name="train")

    assert counts == {"to_str": 1, "len": 1}
    assert sha_calls == 1
    assert len(captured) == 1
    args, kwargs, cache_name = captured[0]
    assert getattr(tokenized, map_cache_key.CACHE_KEY_ATTR) == cache_name
    # Recomputing outside any memo scope must yield the exact same cache file name.
    assert real_cache_name(*args, **kwargs) == cache_name
    assert counts == {"to_str": 2, "len": 2}

    # Nested inside an active outer scope (as in run_dataset_preparation), tokenize_dataset reuses it.
    counts["to_str"] = 0
    counts["len"] = 0
    sha_calls = 0
    with tokenizer_memo_scope():
        _ = resolve_cached_encoder_key(tok)
        _ = tokenizer_length(tok)
        nested = tokenize_dataset(ds, tok, cfg, split_name="train")
    assert counts == {"to_str": 1, "len": 1}
    assert sha_calls == 1
    assert getattr(nested, map_cache_key.CACHE_KEY_ATTR) == cache_name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
