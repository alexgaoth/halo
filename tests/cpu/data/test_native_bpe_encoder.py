#!/usr/bin/env python
"""Tests for Halo's native C++ byte-level BPE encoder: parity on adversarial inputs, fallback triggers,
unsupported-pipeline rejections, parity-probe failure, and content-hashed build cache/locking."""

from __future__ import annotations

import concurrent.futures
import contextlib
import copy
import ctypes
import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset, Features, Sequence, Value
from datasets.arrow_writer import ArrowWriter
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from halo.data.bpe import encoder as bpe_encoder
from halo.data.bpe.encoder import (
    O200K_PATTERN,
    QWEN2_PATTERN,
    SCANNER_QWEN2,
    SCANNER_TEKKEN,
    TEKKEN_PATTERN,
    ArrowEncodeBufferSlot,
    Encoder,
    NativeBuildError,
    build_parquet_library,
    build_shared_library,
    load_shared_library,
    supports_fast_batch_encode,
    try_build,
    warm_native_bpe_build,
)
from halo.data.pipeline import coordinated_map

_EOS = "<|im_end|>"
_SPECIAL = "<|im_start|>"
_ADDED = "<custom_tok>"
_TRAIN_CORPUS = [
    "The quick brown fox jumps over the lazy dog. I'm sure they're here and we've got 12345!",
    "Alpha beta gamma delta epsilon zeta eta theta. She'll say it's fine, he'd go.",
    "Ünïcodé — em—dash… “quotes” and emoji 🚀🔥 日本語 한국어 العربية",
    "def compute(x, y):\n    return (x + y) * 2  # comment\n\n\n   ",
    "longword" * 30 + " " + "z" * 160,
]

_ADVERSARIAL_FAST_TEXTS = [
    "",
    " ",
    "   ",
    "\n",
    "\r\n",
    "  \r\n  ",
    "a",
    "The quick brown fox jumps over the lazy dog.",
    "I'm you'll he's we've they're it'd wouldn't I'M YOU'LL HE'S WE'VE THEY'RE IT'D 's't're've'm'll'd",
    " 's ''a 'r1 'l 'a 'sa 'reabc ' foo'ſ FOO'ſ 'ſ'ſ",
    "!abc abc\tabc\u00a0abc\rabc\nabc0abc—abc",
    "0 1 12 123 1234 12345 123456 1234567 0.12345 ²³ ١٢٣",
    "ABcDef ABCdef aBCd ǅabc ǅABC AʰBC 中文ABC ABC中文",
    " !?  !? !?\r\n\n!!!\r\n\t!?—…“” !/ !// !\n/ !\r\n//\n/! https://example.com/a/b\n/c",
    "   a  1 1   \t\t \u00a0\u00a0a\r a \n a   ",
    "hello\x00world\x00\x00end",
    "<div>not an added token</div> <a href='x'>1 < 2</a>",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥 日本語 한국어 العربية",
    "longword" * 25 + " " + "x" * 150 + " " + "0123456789" * 20,
]


def _make_qwen2_tokenizer(
    *,
    normalizer=None,
    use_nfc: bool = True,
    pattern: str = QWEN2_PATTERN,
    split_behavior: str = "isolated",
    split_invert: bool = False,
    add_prefix_space: bool = False,
    use_regex: bool = False,
    dropout: float | None = None,
    byte_fallback: bool = False,
    continuing_subword_prefix: str = "",
    end_of_word_suffix: str = "",
    ignore_merges: bool = False,
    unk_token: str | None = None,
    with_added_tokens: bool = True,
) -> PreTrainedTokenizerFast:
    model = models.BPE(
        dropout=dropout,
        byte_fallback=byte_fallback,
        continuing_subword_prefix=continuing_subword_prefix,
        end_of_word_suffix=end_of_word_suffix,
        ignore_merges=ignore_merges,
        unk_token=unk_token,
    )
    backend = Tokenizer(model)
    if normalizer is not None:
        backend.normalizer = normalizer
    elif use_nfc:
        backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior=split_behavior, invert=split_invert),
            pre_tokenizers.ByteLevel(add_prefix_space=add_prefix_space, use_regex=use_regex),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    specials = [_EOS, _SPECIAL, "<|pad|>"] if with_added_tokens else []
    if unk_token is not None:
        specials.append(unk_token)
    trainer_kwargs = {
        "vocab_size": 600,
        "special_tokens": specials,
        "initial_alphabet": pre_tokenizers.ByteLevel.alphabet(),
    }
    if continuing_subword_prefix:
        trainer_kwargs["continuing_subword_prefix"] = continuing_subword_prefix
    if end_of_word_suffix:
        trainer_kwargs["end_of_word_suffix"] = end_of_word_suffix
    trainer = trainers.BpeTrainer(**trainer_kwargs)
    backend.train_from_iterator(_TRAIN_CORPUS, trainer)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token=_EOS if with_added_tokens else None,
        pad_token="<|pad|>" if with_added_tokens else None,
    )
    if with_added_tokens:
        tokenizer.add_tokens([_ADDED])
    return tokenizer


@pytest.fixture(scope="module")
def synthetic_qwen2_tokenizer() -> PreTrainedTokenizerFast:
    return _make_qwen2_tokenizer()


@pytest.fixture(scope="module")
def cached_qwen25_tokenizer() -> PreTrainedTokenizerFast:
    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    except Exception as exc:
        pytest.skip(f"Qwen/Qwen2.5-0.5B not present in local HF cache: {exc}")


def _hf_ids(tokenizer: PreTrainedTokenizerFast, texts: list[str]) -> list[list[int]]:
    return [enc.ids for enc in tokenizer.backend_tokenizer.encode_batch_fast(texts, add_special_tokens=False)]


def test_adversarial_parity_and_fast_path_synthetic(synthetic_qwen2_tokenizer):
    enc = try_build(synthetic_qwen2_tokenizer)
    assert isinstance(enc, Encoder)

    assert enc.encode_batch([]) == []
    assert enc.encode_batch(["", ""]) == [[], []]

    actual = enc.encode_batch(_ADVERSARIAL_FAST_TEXTS)
    expected = _hf_ids(synthetic_qwen2_tokenizer, _ADVERSARIAL_FAST_TEXTS)
    assert actual == expected
    assert enc.fallback_docs == 0
    assert enc.total_docs == len(_ADVERSARIAL_FAST_TEXTS) + 2

    # Second pass hits the word cache and must return identical IDs.
    assert enc.encode_batch(_ADVERSARIAL_FAST_TEXTS) == expected
    enc.close()


def test_null_normalizer_is_supported():
    tokenizer = _make_qwen2_tokenizer(use_nfc=False)
    enc = try_build(tokenizer)
    assert isinstance(enc, Encoder)
    assert enc.encode_batch(_ADVERSARIAL_FAST_TEXTS) == _hf_ids(tokenizer, _ADVERSARIAL_FAST_TEXTS)
    enc.close()


def test_bpe_non_monotonic_merge_order_and_ties_small_and_large():
    """Verify exact HF merge priority (lowest rank first, leftmost on ties) on both small (<=64) and large (>64) pieces."""
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {ch: idx for idx, ch in enumerate(alphabet)}
    vocab["ab"] = len(vocab)
    vocab["aba"] = len(vocab)
    vocab["aa"] = len(vocab)
    vocab["aaaa"] = len(vocab)
    merges = [
        ("ab", "a"),
        ("a", "b"),
        ("aa", "aa"),
        ("a", "a"),
    ]
    backend = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(QWEN2_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)

    enc = try_build(tokenizer)
    assert isinstance(enc, Encoder)
    texts = [
        "abab",
        "ababa",
        "ababab",
        "aaa",
        "aaaaa",
        "ab" * 40,
        "a" * 95,
        "aba" * 50,
    ]
    assert enc.encode_batch(texts) == _hf_ids(tokenizer, texts)
    assert enc.fallback_docs == 0
    enc.close()


def test_fallback_triggers_preserve_order_and_parity(synthetic_qwen2_tokenizer):
    enc = try_build(synthetic_qwen2_tokenizer)
    assert isinstance(enc, Encoder)

    mixed = [
        "clean ascii document",
        "combining mark e\u0301 here",
        f"contains special {_SPECIAL} token",
        "another clean doc with <div>html</div> and 'ſ contraction",
        f"contains added {_ADDED} token",
        "angstrom sign \u212b normalizes under NFC",
        "hangul jamo \u1100\u1161 sequence",
        "final clean doc 🚀",
    ]
    actual = enc.encode_batch(mixed)
    expected = _hf_ids(synthetic_qwen2_tokenizer, mixed)
    assert actual == expected
    assert enc.total_docs == len(mixed)
    # Docs 1, 5, 6 are NFC-only and re-encoded natively; only docs 2 (special) and 4 (added) go to HF.
    assert enc.fallback_docs == 2
    enc.close()


@pytest.mark.parametrize(
    ("label", "factory"),
    [
        ("non-fast-object", lambda: object()),
        ("nfkc-normalizer", lambda: _make_qwen2_tokenizer(normalizer=normalizers.NFKC())),
        ("wrong-regex", lambda: _make_qwen2_tokenizer(pattern=r"\w+|\s+")),
        ("wrong-behavior", lambda: _make_qwen2_tokenizer(split_behavior="removed")),
        ("invert-split", lambda: _make_qwen2_tokenizer(split_invert=True)),
        ("add-prefix-space", lambda: _make_qwen2_tokenizer(add_prefix_space=True)),
        ("bytelevel-use-regex", lambda: _make_qwen2_tokenizer(use_regex=True)),
        ("bpe-dropout", lambda: _make_qwen2_tokenizer(dropout=0.1)),
        ("bpe-byte-fallback", lambda: _make_qwen2_tokenizer(byte_fallback=True)),
        ("bpe-continuing-prefix", lambda: _make_qwen2_tokenizer(continuing_subword_prefix="##")),
        ("bpe-end-suffix", lambda: _make_qwen2_tokenizer(end_of_word_suffix="</w>")),
        ("bpe-unk-token", lambda: _make_qwen2_tokenizer(unk_token="<unk>")),
    ],
)
def test_unsupported_pipelines_return_none_with_debug_log(label, factory, caplog):
    tok = factory()
    with caplog.at_level(logging.DEBUG, logger="halo.data.bpe.encoder"):
        assert try_build(tok) is None, label
    assert any("Native BPE encoder unsupported" in rec.message for rec in caplog.records), label


def test_active_padding_or_truncation_rejected_without_mutating_to_str():
    tok = _make_qwen2_tokenizer()
    tok.backend_tokenizer.enable_truncation(max_length=16)
    before = tok.backend_tokenizer.to_str()
    assert try_build(tok) is None
    assert tok.backend_tokenizer.to_str() == before

    tok2 = _make_qwen2_tokenizer()
    tok2.backend_tokenizer.enable_padding(length=16)
    before2 = tok2.backend_tokenizer.to_str()
    assert try_build(tok2) is None
    assert tok2.backend_tokenizer.to_str() == before2


def test_custom_call_subclass_rejected(synthetic_qwen2_tokenizer):
    class _CustomCallTokenizer(PreTrainedTokenizerFast):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs)

    tok = _CustomCallTokenizer(tokenizer_object=synthetic_qwen2_tokenizer.backend_tokenizer)
    assert try_build(tok) is None


def test_shared_predicate_rejects_custom_encode_plus_and_split_special_tokens(synthetic_qwen2_tokenizer, caplog):
    assert supports_fast_batch_encode(synthetic_qwen2_tokenizer)

    class _CustomEncodePlusTokenizer(PreTrainedTokenizerFast):
        def _encode_plus(self, *args, **kwargs):
            return super()._encode_plus(*args, **kwargs)

    custom_ep_tok = _CustomEncodePlusTokenizer(tokenizer_object=synthetic_qwen2_tokenizer.backend_tokenizer)
    assert not supports_fast_batch_encode(custom_ep_tok)
    with caplog.at_level(logging.DEBUG, logger="halo.data.bpe.encoder"):
        assert try_build(custom_ep_tok) is None
    assert any("Native BPE encoder unsupported" in rec.message for rec in caplog.records)

    caplog.clear()
    split_tok = copy.deepcopy(synthetic_qwen2_tokenizer)
    split_tok.split_special_tokens = True
    assert not supports_fast_batch_encode(split_tok)
    with caplog.at_level(logging.DEBUG, logger="halo.data.bpe.encoder"):
        assert try_build(split_tok) is None
    assert any("Native BPE encoder unsupported" in rec.message for rec in caplog.records)


def _create_from_json_bytes(raw: bytes) -> tuple[int | None, bytes | None, str]:
    """Call ``halo_bpe_create_from_json`` directly and return ``(handle, meta_bytes, err_reason)``."""
    lib = load_shared_library()
    arr = np.frombuffer(raw, dtype=np.uint8)
    c_json = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if len(arr) else None
    meta_ptr = ctypes.POINTER(ctypes.c_uint8)()
    meta_len = ctypes.c_uint32(0)
    err_buf = ctypes.create_string_buffer(512)
    handle = lib.halo_bpe_create_from_json(
        c_json, len(raw), ctypes.byref(meta_ptr), ctypes.byref(meta_len), err_buf, 512
    )
    if not handle:
        return None, None, err_buf.value.decode("utf-8", errors="replace")
    try:
        addr = ctypes.cast(meta_ptr, ctypes.c_void_p).value
        meta = ctypes.string_at(addr, meta_len.value) if addr else b""
    finally:
        lib.halo_bpe_free(meta_ptr)
    return handle, meta, ""


@pytest.mark.parametrize("bad_merge", [["", "a"], ["a", ""], " a", "a "])
def test_empty_merge_half_rejected(synthetic_qwen2_tokenizer, bad_merge):
    cfg = json.loads(synthetic_qwen2_tokenizer.backend_tokenizer.to_str())
    cfg["model"]["vocab"][""] = len(cfg["model"]["vocab"])
    cfg["model"]["merges"] = [bad_merge, *cfg["model"]["merges"]]
    handle, _, reason = _create_from_json_bytes(json.dumps(cfg).encode("utf-8"))
    assert handle is None
    assert "empty BPE merge half" in reason


def test_encode_batch_oom_or_error_raises_clearly(synthetic_qwen2_tokenizer, monkeypatch):
    enc = try_build(synthetic_qwen2_tokenizer)
    assert isinstance(enc, Encoder)
    try:

        class _FailingLib:
            def halo_bpe_encode_batch(self, *args):
                return -1

            def halo_bpe_destroy(self, handle):
                enc._lib.halo_bpe_destroy(handle)

        orig_lib = enc._lib
        monkeypatch.setattr(enc, "_lib", _FailingLib())
        with pytest.raises(RuntimeError, match="out of memory"):
            enc.encode_batch(["hello world"])
        monkeypatch.setattr(enc, "_lib", orig_lib)
    finally:
        enc.close()


def test_parity_probe_raises_loudly_on_mismatch(synthetic_qwen2_tokenizer, monkeypatch):
    orig = Encoder.encode_batch

    def _corrupted(self, texts: list[str]) -> list[list[int]]:
        out = orig(self, texts)
        if out and len(out) > 1 and out[1]:
            out[1][0] ^= 1
        return out

    monkeypatch.setattr(Encoder, "encode_batch", _corrupted)
    with pytest.raises(ValueError, match="diverges from backend_tokenizer.encode_batch_fast"):
        try_build(synthetic_qwen2_tokenizer)


def test_build_cache_hits_and_concurrent_lock(tmp_path, monkeypatch):
    cache_dir = tmp_path / "bpe_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_dir))

    # Concurrent cold builds against an empty cache directory must produce one valid .so with no leftover temps.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(build_shared_library, cache_dir) for _ in range(4)]
        paths = [f.result() for f in futures]
    assert len(set(paths)) == 1
    so_path = paths[0]
    assert so_path.is_file()
    assert not list(cache_dir.glob("*.tmp.so"))
    assert not list(cache_dir.glob(".bpe_build_*"))

    # Warm hit must not invoke g++.
    orig_run = subprocess.run
    orig_popen = subprocess.Popen

    def _forbid_compile_run(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "g++":
            raise AssertionError("g++ should not run on a warm build cache")
        return orig_run(cmd, *args, **kwargs)

    def _forbid_compile_popen(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and cmd and cmd[0] in {"g++", "/bin/sh"}:
            raise AssertionError("build runner should not start on a warm build cache")
        return orig_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _forbid_compile_run)
    monkeypatch.setattr(subprocess, "Popen", _forbid_compile_popen)
    assert build_shared_library(cache_dir) == so_path

    # Fallback to TMPDIR when XDG_CACHE_HOME is unset.
    tmp_fallback = tmp_path / "tmp_fallback"
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_fallback))
    resolved = bpe_encoder._resolve_cache_dir()
    assert resolved == Path(tmp_fallback) / "halo_bpe_cache"


def test_qwen25_cached_tokenizer_parity_and_fallbacks(cached_qwen25_tokenizer):
    enc = try_build(cached_qwen25_tokenizer)
    assert isinstance(enc, Encoder)

    fast_actual = enc.encode_batch(_ADVERSARIAL_FAST_TEXTS)
    fast_expected = _hf_ids(cached_qwen25_tokenizer, _ADVERSARIAL_FAST_TEXTS)
    assert fast_actual == fast_expected
    assert enc.fallback_docs == 0

    enc.reset_stats()
    fallback_docs = [
        "hello <|im_start|>user\nhi<|im_end|>",
        "cafe\u0301",
        "angstrom \u212b sign",
        "hangul \u1100\u1161",
    ]
    assert enc.encode_batch(fallback_docs) == _hf_ids(cached_qwen25_tokenizer, fallback_docs)
    # Only the special-token doc goes to HF; the three NFC-only docs re-encode natively.
    assert enc.fallback_docs == 1
    enc.close()


@pytest.mark.parametrize("pattern", [O200K_PATTERN, TEKKEN_PATTERN])
@pytest.mark.parametrize("ignore_merges", [False, True])
def test_o200k_and_tekken_synthetic_parity_and_fallbacks(pattern: str, ignore_merges: bool):
    tokenizer = _make_qwen2_tokenizer(
        use_nfc=False,
        pattern=pattern,
        ignore_merges=ignore_merges,
        with_added_tokens=True,
    )
    tokenizer.add_tokens(["[INST]", "[/INST]", "[TOOL_CALLS]"])
    enc = try_build(tokenizer)
    assert isinstance(enc, Encoder)

    # With normalizer=None, combining marks, U+017F, and Hangul Jamo stay on the native fast path.
    fast_texts = [
        *_ADVERSARIAL_FAST_TEXTS,
        "A\u0301BC A\u0301B\u0301 A\u0301B\u0301c \u0301AB \u0301\u0301A \u0301ABC \u0301\u0301ABC \u0301a",
        "AʰaʰB ǅ\u0301AB A\u0301's A\u0301'\u017f \u0301's \u0301'S \u0301'\u017f",
        " \u0301 \u0301ABC !\u0301 !\u0301ABC !!\u0301!\r\n/ \r\u0301 \n\u0301 1\u0301",
        "foo's FOO'S foo'\u017f FOO'\u017f foo're foo'RE foo've foo'll foo'd foo'm foo't foo'\u017fa",
        "arr[i] < arr[j] and [0, 1] != <tag> (not added tokens)",
        "hangul \u1100\u1161 and cafe\u0301 and \u212b",
    ]
    expected = _hf_ids(tokenizer, fast_texts)
    assert enc.encode_batch(fast_texts) == expected
    assert enc.fallback_docs == 0
    # Second pass exercises the word cache.
    assert enc.encode_batch(fast_texts) == expected

    # Simple normalized=False added tokens (_SPECIAL) encode natively; normalized=True ([INST], [/INST]) fall back.
    enc.reset_stats()
    mixed = [
        "clean fast doc",
        f"has {_SPECIAL} special",
        "has [INST] bracket added token",
        "has [not_added] and <not_added>",
        "ends with [/INST]",
    ]
    assert enc.encode_batch(mixed) == _hf_ids(tokenizer, mixed)
    assert enc.fallback_docs == 2
    enc.close()


def test_ignore_merges_prefers_direct_vocab_before_merges_and_2byte_fast_path():
    """Verify ignore_merges=True emits whole-piece vocab IDs before BPE and the 2-byte merge fast path,
    skips non-ByteLevel vocab keys cleanly, and falls through to normal BPE when absent from vocab."""
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {ch: idx for idx, ch in enumerate(alphabet)}
    # 2-byte piece in vocab WITHOUT any merge rule (would split into 2 byte tokens if vocab lookup were skipped).
    vocab["xy"] = len(vocab)
    # 3-byte piece in vocab WITH only a partial merge ("a","b") so BPE would emit [ab, c], while ignore_merges emits [abc].
    vocab["ab"] = len(vocab)
    vocab["abc"] = len(vocab)
    # Multi-byte piece in vocab with NO merge path at all, plus one longer than the 128-byte word cache limit.
    vocab["directword"] = len(vocab)
    long_vocab_word = "longvocabpiece" * 10  # 140 bytes > kCacheMaxWordLen (128)
    vocab[long_vocab_word] = len(vocab)
    # Piece built only via merges (NOT directly in vocab as a whole): "cd" + "ef" -> [cd, ef].
    vocab["cd"] = len(vocab)
    vocab["ef"] = len(vocab)
    # Non-ByteLevel key in vocab (e.g. a raw special/Unicode string) must be ignored without rejecting the pipeline.
    vocab["\u2603snowman"] = len(vocab)

    merges = [("a", "b"), ("c", "d"), ("e", "f")]
    backend = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=True))
    backend.normalizer = None
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(O200K_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)

    enc = try_build(tokenizer)
    assert isinstance(enc, Encoder)
    texts = [
        "xy",
        "abc",
        "directword",
        long_vocab_word,
        "cdef",
        f"xy directword cdef abc {long_vocab_word}",
        "directword" * 3,
    ]
    actual = enc.encode_batch(texts)
    expected = _hf_ids(tokenizer, texts)
    assert actual == expected
    assert actual[0] == [vocab["xy"]]
    assert actual[1] == [vocab["abc"]]
    assert actual[2] == [vocab["directword"]]
    assert actual[3] == [vocab[long_vocab_word]]
    assert actual[4] == [vocab["cd"], vocab["ef"]]
    assert enc.fallback_docs == 0
    enc.close()

    # Contrast: with ignore_merges=False on the same vocab+merges, "xy" splits and "abc" merges to [ab, c].
    backend_no_ig = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=False))
    backend_no_ig.normalizer = None
    backend_no_ig.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(O200K_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend_no_ig.decoder = decoders.ByteLevel()
    tok_no_ig = PreTrainedTokenizerFast(tokenizer_object=backend_no_ig)
    enc_no_ig = try_build(tok_no_ig)
    assert isinstance(enc_no_ig, Encoder)
    assert enc_no_ig.encode_batch(["xy", "abc", "directword"]) == _hf_ids(tok_no_ig, ["xy", "abc", "directword"])
    assert enc_no_ig.encode_batch(["xy", "abc"]) == [[vocab["x"], vocab["y"]], [vocab["ab"], vocab["c"]]]
    enc_no_ig.close()


def test_malformed_ignore_merges_rejected(synthetic_qwen2_tokenizer):
    cfg = json.loads(synthetic_qwen2_tokenizer.backend_tokenizer.to_str())
    cfg["model"]["ignore_merges"] = "yes"
    handle, _, reason = _create_from_json_bytes(json.dumps(cfg).encode("utf-8"))
    assert handle is None
    assert "ignore_merges" in reason


def test_invalid_utf8_bytes_trigger_fallback_in_cpp():
    """Invalid UTF-8 byte sequences are rejected by decode_utf8 and flag per-document fallback cleanly."""
    lib = bpe_encoder.load_shared_library()
    for scanner_mode in (bpe_encoder.SCANNER_QWEN2, bpe_encoder.SCANNER_O200K, bpe_encoder.SCANNER_TEKKEN):
        for bad in (b"\xff", b"\xc0\xaf", b"\xed\xa0\x80", b"hello\x80world", b"\xf4\x90\x80\x80"):
            c_data = ctypes.cast(ctypes.c_char_p(bad), ctypes.POINTER(ctypes.c_uint8))
            out_offsets = ctypes.POINTER(ctypes.c_uint32)()
            out_num = ctypes.c_uint32(0)
            out_fb = ctypes.c_uint8(0)
            rc = lib.halo_bpe_scan_debug(
                scanner_mode,
                0,
                c_data,
                len(bad),
                ctypes.byref(out_offsets),
                ctypes.byref(out_num),
                ctypes.byref(out_fb),
            )
            assert rc == 0
            assert out_fb.value == 1, f"Expected fallback for {bad!r} in mode {scanner_mode}"


def test_warm_native_bpe_build_overlaps_and_matches_cold(tmp_path, caplog):
    cold_dir = tmp_path / "cold"
    t0 = time.perf_counter()
    cold_so = build_shared_library(cold_dir)
    cold_s = time.perf_counter() - t0

    warm_dir = tmp_path / "warm"
    with caplog.at_level(logging.INFO, logger="halo.data.bpe.encoder"), warm_native_bpe_build(warm_dir):
        handle = bpe_encoder._warm_build
        assert handle is not None
        handle.wait()
        t1 = time.perf_counter()
        warm_so = build_shared_library(warm_dir)
        wait_s = time.perf_counter() - t1

    assert warm_so.name == cold_so.name and warm_so.is_file()
    assert not list(warm_dir.glob(".bpe_build_*")) and bpe_encoder._warm_build is None
    assert wait_s < cold_s * 0.5, f"expected overlapped wait ({wait_s:.3f}s) << cold build ({cold_s:.3f}s)"
    assert any("overlapped" in rec.message and "waited" in rec.message for rec in caplog.records)
    assert load_shared_library(warm_dir) is not None


def test_warm_native_bpe_build_unused_cleans_child_and_temp(tmp_path):
    cache_dir = tmp_path / "unused"
    with warm_native_bpe_build(cache_dir):
        handle = bpe_encoder._warm_build
        assert handle is not None
        stage_dir = handle.stage_dir
        assert stage_dir is not None and stage_dir.is_dir()
        assert (stage_dir / "build.sh").is_file()
        proc = handle.proc
        assert proc is not None
        pgid = proc.pid

    assert proc.poll() is not None
    with pytest.raises(ProcessLookupError):
        os.kill(proc.pid, 0)
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)
    assert not stage_dir.exists()
    assert not list(cache_dir.glob(".bpe_build_*"))
    assert not list(cache_dir.glob("*.so"))
    assert bpe_encoder._warm_build is None


def test_warm_native_bpe_build_failing_compile_raises_with_stderr(tmp_path, monkeypatch):
    cache_dir = tmp_path / "broken"
    bad_tus = tuple((src, (*flags, "-fhalo-bad-flag")) for src, flags in bpe_encoder._TRANSLATION_UNITS)
    monkeypatch.setattr(bpe_encoder, "_TRANSLATION_UNITS", bad_tus)
    with warm_native_bpe_build(cache_dir):
        assert bpe_encoder._warm_build is not None
        with pytest.raises(NativeBuildError, match="fhalo-bad-flag"):
            build_shared_library(cache_dir)

    assert not list(cache_dir.glob("*.so"))
    assert not list(cache_dir.glob(".bpe_build_*"))
    assert bpe_encoder._warm_build is None


def _reference_arrow_rows(
    tokenizer: PreTrainedTokenizerFast,
    texts: list[str],
    *,
    truncate: bool,
    cap: int,
    add_eos: bool,
    eos_id: int | None,
) -> list[list[int]]:
    non_empty = [t for t in texts if t]
    if not non_empty:
        return []
    out: list[list[int]] = []
    for enc in tokenizer.backend_tokenizer.encode_batch_fast(non_empty, add_special_tokens=False):
        ids = enc.ids[:cap] if truncate else list(enc.ids)
        if add_eos:
            ids.append(eos_id)
        if ids:
            out.append(ids)
    return out


@pytest.mark.parametrize("arrow_type", [pa.string(), pa.large_string()], ids=["string", "large_string"])
@pytest.mark.parametrize("include_attention_mask", [False, True], ids=["no-mask", "with-mask"])
@pytest.mark.parametrize(
    "truncate,cap,add_eos", [(False, 0, False), (False, 0, True), (True, 5, True), (True, 0, False), (True, 0, True)]
)
def test_arrow_batch_parity_sliced_and_schema(
    synthetic_qwen2_tokenizer, arrow_type, include_attention_mask, truncate, cap, add_eos
):
    enc = try_build(synthetic_qwen2_tokenizer)
    assert isinstance(enc, Encoder)
    eos_id = synthetic_qwen2_tokenizer.eos_token_id
    try:
        # Prefix/suffix elements ensure arr.offset > 0 on the slice.
        full_texts = ["prefix_ignored", "", *_ADVERSARIAL_FAST_TEXTS, "", "suffix_ignored"]
        full_arr = pa.array(full_texts, type=arrow_type)
        sliced = full_arr.slice(1, len(full_texts) - 2)
        assert sliced.offset == 1

        tbl = enc.encode_arrow_batch(
            sliced,
            truncate=truncate,
            cap=cap,
            add_eos=add_eos,
            eos_id=eos_id if add_eos else None,
            include_attention_mask=include_attention_mask,
        )
        assert isinstance(tbl, pa.Table)
        expected_ids = _reference_arrow_rows(
            synthetic_qwen2_tokenizer,
            full_texts[1:-1],
            truncate=truncate,
            cap=cap,
            add_eos=add_eos,
            eos_id=eos_id,
        )
        assert tbl.column("input_ids").to_pylist() == expected_ids
        assert tbl.schema.field("input_ids").type == pa.list_(pa.field("item", pa.int32()))
        if include_attention_mask:
            assert tbl.column_names == ["input_ids", "attention_mask"]
            assert tbl.column("attention_mask").to_pylist() == [[1] * len(ids) for ids in expected_ids]
            assert tbl.schema.field("attention_mask").type == pa.list_(pa.field("item", pa.int32()))
        else:
            assert tbl.column_names == ["input_ids"]
        assert enc.fallback_docs == 0

        # Empty array and all-empty-strings array produce 0-row tables with exact schema.
        for empty_arr in (pa.array([], type=arrow_type), pa.array(["", ""], type=arrow_type)):
            empty_tbl = enc.encode_arrow_batch(
                empty_arr,
                truncate=truncate,
                cap=cap,
                add_eos=add_eos,
                eos_id=eos_id if add_eos else None,
                include_attention_mask=include_attention_mask,
            )
            assert empty_tbl.num_rows == 0
            assert empty_tbl.schema == tbl.schema
    finally:
        enc.close()


def test_arrow_batch_buffer_ownership_across_batches_and_close(synthetic_qwen2_tokenizer):
    """Returned Arrow tables own their buffers and remain intact across subsequent batches and encoder close."""
    enc = try_build(synthetic_qwen2_tokenizer)
    assert isinstance(enc, Encoder)
    eos_id = synthetic_qwen2_tokenizer.eos_token_id
    batch_a = ["The quick brown fox jumps over the lazy dog.", "Alpha beta gamma delta."]
    batch_b = ["Completely different content 1234567890!", "Short.", "Another row 🚀🔥"]
    expected_a = _reference_arrow_rows(
        synthetic_qwen2_tokenizer, batch_a, truncate=False, cap=0, add_eos=True, eos_id=eos_id
    )
    expected_b = _reference_arrow_rows(
        synthetic_qwen2_tokenizer, batch_b, truncate=False, cap=0, add_eos=True, eos_id=eos_id
    )

    tbl_a = enc.encode_arrow_batch(
        pa.array(batch_a), truncate=False, cap=0, add_eos=True, eos_id=eos_id, include_attention_mask=True
    )
    tbl_b = enc.encode_arrow_batch(
        pa.array(batch_b), truncate=False, cap=0, add_eos=True, eos_id=eos_id, include_attention_mask=True
    )
    enc.close()

    assert tbl_a.column("input_ids").to_pylist() == expected_a
    assert tbl_a.column("attention_mask").to_pylist() == [[1] * len(ids) for ids in expected_a]
    assert tbl_b.column("input_ids").to_pylist() == expected_b


def test_arrow_batch_fallback_splicing_positions_and_tail_validation(synthetic_qwen2_tokenizer, monkeypatch):
    """Fallbacks at start, middle, adjacent, end, and past a truncation boundary splice with exact HF parity;
    a zero-fallback batch skips splicing completely."""
    enc = try_build(synthetic_qwen2_tokenizer)
    assert isinstance(enc, Encoder)
    eos_id = synthetic_qwen2_tokenizer.eos_token_id
    try:
        # Zero-fallback batch must not invoke _splice_fallbacks.
        orig_splice = enc._splice_fallbacks

        def _forbid_splice(*args, **kwargs):
            raise AssertionError("_splice_fallbacks should not run when n_fallbacks == 0")

        monkeypatch.setattr(enc, "_splice_fallbacks", _forbid_splice)
        clean_tbl = enc.encode_arrow_batch(
            pa.array(["clean one", "", "clean two"]),
            truncate=True,
            cap=8,
            add_eos=True,
            eos_id=eos_id,
            include_attention_mask=False,
        )
        assert clean_tbl.column("input_ids").to_pylist() == _reference_arrow_rows(
            synthetic_qwen2_tokenizer,
            ["clean one", "", "clean two"],
            truncate=True,
            cap=8,
            add_eos=True,
            eos_id=eos_id,
        )
        monkeypatch.setattr(enc, "_splice_fallbacks", orig_splice)

        # Fallback docs at index 0, middle, adjacent, end, plus combining mark AFTER truncation cap.
        mixed = [
            f"start {_SPECIAL} fallback",
            "",
            "clean middle doc",
            "cafe\u0301 combining fallback",
            f"adjacent {_ADDED} fallback",
            "another clean doc",
            "The quick brown fox jumps over the lazy dog and then e\u0301",
            "end hangul \u1100\u1161",
        ]
        for arrow_type in (pa.string(), pa.large_string()):
            for truncate, cap, add_eos in ((False, 0, True), (True, 4, True), (True, 4, False), (True, 0, False)):
                enc.reset_stats()
                arr = pa.array(["ignored_head", *mixed, "ignored_tail"], type=arrow_type).slice(1, len(mixed))
                tbl = enc.encode_arrow_batch(
                    arr,
                    truncate=truncate,
                    cap=cap,
                    add_eos=add_eos,
                    eos_id=eos_id if add_eos else None,
                    include_attention_mask=True,
                )
                expected = _reference_arrow_rows(
                    synthetic_qwen2_tokenizer, mixed, truncate=truncate, cap=cap, add_eos=add_eos, eos_id=eos_id
                )
                assert tbl.column("input_ids").to_pylist() == expected
                assert tbl.column("attention_mask").to_pylist() == [[1] * len(ids) for ids in expected]
                # Only docs 0 (special) and 4 (added) go to HF; docs 3, 6 (tail combining mark), 7 re-encode natively.
                assert enc.fallback_docs == 2
    finally:
        enc.close()


@pytest.mark.parametrize("pattern", [O200K_PATTERN, TEKKEN_PATTERN])
@pytest.mark.parametrize("ignore_merges", [False, True])
def test_arrow_batch_o200k_and_tekken_parity(pattern: str, ignore_merges: bool):
    tokenizer = _make_qwen2_tokenizer(
        use_nfc=False, pattern=pattern, ignore_merges=ignore_merges, with_added_tokens=True
    )
    tokenizer.add_tokens(["[INST]"])
    enc = try_build(tokenizer)
    assert isinstance(enc, Encoder)
    eos_id = tokenizer.eos_token_id
    texts = ["", *_ADVERSARIAL_FAST_TEXTS, "has [INST] fallback", f"has {_SPECIAL} fallback", "trailing clean"]
    try:
        for arrow_type in (pa.string(), pa.large_string()):
            arr = pa.array(["head", *texts], type=arrow_type).slice(1, len(texts))
            tbl = enc.encode_arrow_batch(
                arr, truncate=True, cap=12, add_eos=True, eos_id=eos_id, include_attention_mask=False
            )
            assert tbl.column("input_ids").to_pylist() == _reference_arrow_rows(
                tokenizer, texts, truncate=True, cap=12, add_eos=True, eos_id=eos_id
            )
    finally:
        enc.close()


def test_arrow_batch_rejects_nulls_bad_types_and_cpp_error(synthetic_qwen2_tokenizer, monkeypatch):
    enc = try_build(synthetic_qwen2_tokenizer)
    assert isinstance(enc, Encoder)
    try:
        with pytest.raises(ValueError, match="non-null"):
            enc.encode_arrow_batch(
                pa.array(["ok", None]), truncate=False, cap=0, add_eos=False, eos_id=None, include_attention_mask=False
            )
        with pytest.raises(TypeError, match="string or large_string"):
            enc.encode_arrow_batch(
                pa.array([1, 2]), truncate=False, cap=0, add_eos=False, eos_id=None, include_attention_mask=False
            )

        class _FailingLib:
            def halo_bpe_encode_arrow_batch(self, *args):
                return -1

            def halo_bpe_destroy(self, handle):
                enc._lib.halo_bpe_destroy(handle)

        orig_lib = enc._lib
        monkeypatch.setattr(enc, "_lib", _FailingLib())
        with pytest.raises(RuntimeError, match="out of memory"):
            enc.encode_arrow_batch(
                pa.array(["hello"]), truncate=False, cap=0, add_eos=False, eos_id=None, include_attention_mask=False
            )
        monkeypatch.setattr(enc, "_lib", orig_lib)
    finally:
        enc.close()


@pytest.mark.parametrize("arrow_type", [pa.string(), pa.large_string()], ids=["string", "large_string"])
@pytest.mark.parametrize("include_attention_mask", [False, True], ids=["no-mask", "with-mask"])
def test_arrow_batch_empty_fallback_row_dropped(
    synthetic_qwen2_tokenizer, arrow_type, include_attention_mask, monkeypatch
):
    """Fallback rows truncated to empty (``cap=0``, no EOS) splice cleanly into an empty typed table."""
    enc = try_build(synthetic_qwen2_tokenizer)
    assert isinstance(enc, Encoder)
    splice_calls: list[int] = []
    orig_splice = enc._splice_fallbacks

    def _rec_splice(*args, **kwargs):
        splice_calls.append(len(args[4]))
        return orig_splice(*args, **kwargs)

    monkeypatch.setattr(enc, "_splice_fallbacks", _rec_splice)
    try:
        batches = [
            [f"only {_SPECIAL} fallback", "cafe\u0301 adjacent fallback"],
            ["native row", f"middle {_ADDED} fallback", "cafe\u0301 second fallback", "trailing native"],
        ]
        for texts in batches:
            enc.reset_stats()
            splice_calls.clear()
            tbl = enc.encode_arrow_batch(
                pa.array(texts, type=arrow_type),
                truncate=True,
                cap=0,
                add_eos=False,
                eos_id=None,
                include_attention_mask=include_attention_mask,
            )
            assert tbl.num_rows == 0
            assert tbl.schema.field("input_ids").type == pa.list_(pa.field("item", pa.int32()))
            expected_cols = ["input_ids", "attention_mask"] if include_attention_mask else ["input_ids"]
            assert tbl.column_names == expected_cols
            # One added/special doc goes to HF and one NFC-only doc re-encodes natively; both splice.
            assert enc.fallback_docs == 1
            assert splice_calls == [2]
    finally:
        enc.close()


_NFC_CORPUS = [
    "decomposed accents cafe\u0301 re\u0301sume\u0301 nai\u0308ve",
    "reordered combining marks q\u0307\u0323 and a\u0301\u0323 and o\u0302\u0323",
    "hangul jamo lvt \u1100\u1161\u11a8 and lv \u1100\u1161 and precomposed lv plus t \uac00\u11a8",
    "cjk compatibility ideographs \uf900 and \ufa10",
    "nfc byte expansion \u0344 and \ufb1f",
]


@pytest.fixture(scope="module", params=["qwen3-synthetic", "qwen3-cached", "o200k-synthetic", "gpt-oss-cached"])
def nfc_parity_tokenizer(request) -> tuple[str, PreTrainedTokenizerFast]:
    kind = request.param
    if kind == "qwen3-synthetic":
        return kind, _make_qwen2_tokenizer(use_nfc=True, pattern=QWEN2_PATTERN)
    if kind == "o200k-synthetic":
        return kind, _make_qwen2_tokenizer(use_nfc=False, pattern=O200K_PATTERN)
    repo = "Qwen/Qwen3-4B-Instruct-2507" if kind == "qwen3-cached" else "openai/gpt-oss-20b"
    try:
        return kind, AutoTokenizer.from_pretrained(repo, local_files_only=True)
    except Exception as exc:
        pytest.skip(f"{repo} not present in local HF cache: {exc}")


def _assert_batch_and_arrow_parity(
    tokenizer: PreTrainedTokenizerFast, enc: Encoder, texts: list[str], *, expected_hf_fallbacks: int
) -> None:
    eos_id = tokenizer.eos_token_id
    enc.reset_stats()
    assert enc.encode_batch(texts) == _hf_ids(tokenizer, texts)
    assert enc.fallback_docs == expected_hf_fallbacks

    for arrow_type in (pa.string(), pa.large_string()):
        arr = pa.array(["ignored_head", *texts, "ignored_tail"], type=arrow_type).slice(1, len(texts))
        for truncate, cap, add_eos in ((False, 0, False), (False, 0, True), (True, 6, False), (True, 6, True)):
            use_eos = add_eos and eos_id is not None
            enc.reset_stats()
            tbl = enc.encode_arrow_batch(
                arr,
                truncate=truncate,
                cap=cap,
                add_eos=use_eos,
                eos_id=eos_id if use_eos else None,
                include_attention_mask=True,
            )
            expected = _reference_arrow_rows(
                tokenizer, texts, truncate=truncate, cap=cap, add_eos=use_eos, eos_id=eos_id
            )
            assert tbl.column("input_ids").to_pylist() == expected
            assert tbl.column("attention_mask").to_pylist() == [[1] * len(ids) for ids in expected]
            assert tbl.schema.field("input_ids").type == pa.list_(pa.field("item", pa.int32()))
            assert enc.fallback_docs == expected_hf_fallbacks


def test_nfc_native_reencode_and_arrow_splice_parity(nfc_parity_tokenizer):
    """NFC-only docs re-encode natively with 0 HF fallbacks across Qwen3 and o200k, including Arrow splice edges."""
    kind, tok = nfc_parity_tokenizer
    enc = try_build(tok)
    assert isinstance(enc, Encoder)
    try:
        _assert_batch_and_arrow_parity(tok, enc, _NFC_CORPUS, expected_hf_fallbacks=0)
        nfc_edges = [_NFC_CORPUS[0], "clean", _NFC_CORPUS[2], "", "clean tail", _NFC_CORPUS[3]]
        _assert_batch_and_arrow_parity(tok, enc, nfc_edges, expected_hf_fallbacks=0)
        special = _SPECIAL if _SPECIAL in tok.get_vocab() else tok.eos_token
        mixed = [_NFC_CORPUS[0], "clean", f"hf {special} added", _NFC_CORPUS[3], _NFC_CORPUS[1]]
        _assert_batch_and_arrow_parity(tok, enc, mixed, expected_hf_fallbacks=1 if kind.startswith("qwen3") else 0)
    finally:
        enc.close()


def test_nfc_and_non_nfc_added_tokens_route_to_hf(nfc_parity_tokenizer):
    """Raw non-NFC and post-NFC added tokens match HF; simple non-NFC added tokens stay native without NFC."""
    kind, base_tok = nfc_parity_tokenizer
    tok = copy.deepcopy(base_tok)
    raw_non_nfc, norm_only, norm_hangul, unnorm_nfc = (
        "<raw_e\u0301>",
        "<norm_\u00e9>",
        "<hangul_\uac01>",
        "<unnorm_\u00e9>",
    )
    tok.add_tokens(
        [
            AddedToken(raw_non_nfc, normalized=False),
            AddedToken(norm_only, normalized=True),
            AddedToken(norm_hangul, normalized=True),
            AddedToken(unnorm_nfc, normalized=False),
        ]
    )
    enc = try_build(tok)
    assert isinstance(enc, Encoder)
    try:
        raw_docs = ["clean cafe\u0301 native", f"alpha {raw_non_nfc} beta"]
        _assert_batch_and_arrow_parity(tok, enc, raw_docs, expected_hf_fallbacks=1 if kind.startswith("qwen3") else 0)
        assert tok.convert_tokens_to_ids(raw_non_nfc) in enc.encode_batch(raw_docs)[1]
        norm_docs = ["clean native", f"alpha {norm_only} beta"]
        _assert_batch_and_arrow_parity(tok, enc, norm_docs, expected_hf_fallbacks=1)

        if kind.startswith("qwen3"):
            post_nfc = ["alpha <norm_e\u0301> beta", "gamma <hangul_\u1100\u1161\u11a8> delta"]
            _assert_batch_and_arrow_parity(tok, enc, post_nfc, expected_hf_fallbacks=2)
            out = enc.encode_batch(post_nfc)
            assert tok.convert_tokens_to_ids(norm_only) in out[0]
            assert tok.convert_tokens_to_ids(norm_hangul) in out[1]

            # normalized=False NFC added token created only after NFC must send original raw text to HF.
            unnorm_post = ["alpha <unnorm_e\u0301> beta"]
            _assert_batch_and_arrow_parity(tok, enc, unnorm_post, expected_hf_fallbacks=1)
            assert tok.convert_tokens_to_ids(unnorm_nfc) not in enc.encode_batch(unnorm_post)[0]
    finally:
        enc.close()


def _oracle_gpt2_tables() -> tuple[tuple[str, ...], dict[int, int]]:
    direct = (
        list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = list(direct)
    extra = 0
    direct_set = set(direct)
    for byte in range(256):
        if byte not in direct_set:
            direct.append(byte)
            chars.append(256 + extra)
            extra += 1
    b2u = [""] * 256
    for byte, cp in zip(direct, chars, strict=True):
        b2u[byte] = chr(cp)
    to_latin1 = {cp: 0x200 for cp in range(256)}
    for byte, ch in enumerate(b2u):
        to_latin1[ord(ch)] = byte
    return tuple(b2u), to_latin1


def test_cpp_json_builder_encode_equivalence_synthetic_and_nfc_added():
    """C++ JSON builder matches HF encoding and fallback routing across patterns, merge forms, ignore_merges, and NFC added tokens."""
    b2u, _ = _oracle_gpt2_tables()
    cases = [
        ("qwen2-nfc-list-merges", QWEN2_PATTERN, True, False, True),
        ("o200k-ignore-str-merges", O200K_PATTERN, False, True, False),
        ("o200k-no-ignore", O200K_PATTERN, False, False, True),
        ("tekken-nfc-ignore", TEKKEN_PATTERN, True, True, False),
    ]
    for label, pattern, use_nfc, ignore_merges, list_merges in cases:
        tok = _make_qwen2_tokenizer(use_nfc=use_nfc, pattern=pattern)
        tok.add_tokens(
            [
                AddedToken("cafe\u0301", normalized=True),
                AddedToken("<raw_e\u0301>", normalized=False),
                AddedToken("dup_tok", normalized=True),
                AddedToken("dup_tok", normalized=False),
            ]
        )
        cfg = json.loads(tok.backend_tokenizer.to_str())
        cfg["model"]["ignore_merges"] = ignore_merges
        # Include a non-ByteLevel key plus 2-byte and 3-byte ByteLevel keys not built by merges so ignore_merges
        # direct-vocab lookup (including the 2-byte fast path) is exercised directly against HF.
        next_id = max(cfg["model"]["vocab"].values()) + 1
        two_byte_key = f"{b2u[0x20]}z"
        cfg["model"]["vocab"]["<|non_bytelevel_Ω|>"] = next_id
        cfg["model"]["vocab"][two_byte_key] = next_id + 1
        cfg["model"]["vocab"][f"{b2u[0x20]}xy"] = next_id + 2
        if list_merges:
            cfg["model"]["merges"] = [m.split(" ") if isinstance(m, str) else m for m in cfg["model"]["merges"]]
        else:
            cfg["model"]["merges"] = [" ".join(m) if isinstance(m, list) else m for m in cfg["model"]["merges"]]

        mut_tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(cfg)))
        enc = try_build(mut_tok)
        assert isinstance(enc, Encoder), label
        try:
            clean_docs = ["The quick brown fox 12345", " z", " xy", "alpha beta gamma"]
            expected_clean = [
                e.ids for e in mut_tok.backend_tokenizer.encode_batch_fast(clean_docs, add_special_tokens=False)
            ]
            enc.reset_stats()
            got_clean = enc.encode_batch(clean_docs)
            assert got_clean == expected_clean, label
            assert enc.fallback_docs == 0, label
            if ignore_merges:
                assert got_clean[1] == [next_id + 1], label

            added_docs = ["alpha <raw_e\u0301> beta", "alpha dup_tok beta", "alpha cafe\u0301 beta"]
            if use_nfc:
                added_docs.append("alpha caf\u00e9 beta")
            expected_added = [
                e.ids for e in mut_tok.backend_tokenizer.encode_batch_fast(added_docs, add_special_tokens=False)
            ]
            enc.reset_stats()
            assert enc.encode_batch(added_docs) == expected_added, label
            assert enc.fallback_docs == (len(added_docs) if use_nfc else 1), label
        finally:
            enc.close()


@pytest.mark.parametrize(
    "repo",
    ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen3-4B-Instruct-2507", "openai/gpt-oss-20b"],
)
def test_cpp_json_builder_encode_equivalence_cached_real_tokenizers(repo):
    try:
        tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
    except Exception as exc:
        pytest.skip(f"{repo} not in local cache: {exc}")
    enc = try_build(tok)
    assert isinstance(enc, Encoder)
    try:
        clean_docs = [
            "The quick brown fox jumps over the lazy dog. 12345",
            " a an in on to of is it by at we he",
            "def f(x):\n    return x * 2 + 1  # ok\n",
            "Ünïcodé — em—dashes… 日本語 한국어 🚀",
        ]
        expected = [e.ids for e in tok.backend_tokenizer.encode_batch_fast(clean_docs, add_special_tokens=False)]
        enc.reset_stats()
        assert enc.encode_batch(clean_docs) == expected
        assert enc.fallback_docs == 0

        if tok.eos_token:
            special_docs = [f"prefix {tok.eos_token} suffix"]
            exp_sp = [e.ids for e in tok.backend_tokenizer.encode_batch_fast(special_docs, add_special_tokens=False)]
            enc.reset_stats()
            assert enc.encode_batch(special_docs) == exp_sp
            assert enc.fallback_docs == (1 if repo.startswith("Qwen/") else 0)
    finally:
        enc.close()


def test_cpp_json_builder_surrogates_embedded_nul_key_order_and_probes(synthetic_qwen2_tokenizer):
    """Valid UTF-16 surrogate pairs, embedded NUL, reversed model key order, and <=8 probes encode identically to HF."""
    b2u, _ = _oracle_gpt2_tables()
    lib = load_shared_library()
    cfg = json.loads(synthetic_qwen2_tokenizer.backend_tokenizer.to_str())
    next_id = max(cfg["model"]["vocab"].values()) + 1
    two_byte_key = f"{b2u[0x20]}z"
    cfg["model"]["vocab"][two_byte_key] = next_id
    added = [
        {
            "id": next_id + 1 + i,
            "content": f"<tok_{i}>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": False,
        }
        for i in range(10)
    ]
    added[0]["content"] = "rocket\U0001f680"
    added[1]["content"] = "nul\x00tail"
    cfg["added_tokens"] = added
    # Reorder model so merges and ignore_merges precede vocab, and put model before pre_tokenizer.
    reordered_cfg = {
        "model": {
            "merges": cfg["model"]["merges"],
            "ignore_merges": True,
            "type": cfg["model"]["type"],
            "vocab": cfg["model"]["vocab"],
        },
        "added_tokens": cfg["added_tokens"],
        "pre_tokenizer": cfg["pre_tokenizer"],
        "normalizer": cfg["normalizer"],
        "padding": None,
        "truncation": None,
    }
    # ensure_ascii=True forces \uD83D\uDE80 surrogate pair and \u0000 escape in the JSON bytes.
    raw = json.dumps(reordered_cfg, ensure_ascii=True).encode("utf-8")
    assert rb"\ud83d\ude80" in raw and rb"\u0000" in raw
    handle, meta, reason = _create_from_json_bytes(raw)
    assert handle is not None, reason
    mut_tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(raw.decode("utf-8")))
    enc = Encoder(mut_tok.backend_tokenizer, lib, handle)
    try:
        _has_nfc, probes, _nfc_cands = bpe_encoder._unpack_json_meta(meta)
        assert len(probes) == 8
        assert probes[0] == "rocket\U0001f680"
        assert probes[1] == "nul\x00tail"
        docs = ["The quick brown fox", " z", "alpha rocket\U0001f680 beta", "alpha nul\x00tail beta"]
        expected = [e.ids for e in mut_tok.backend_tokenizer.encode_batch_fast(docs, add_special_tokens=False)]
        enc.reset_stats()
        got = enc.encode_batch(docs)
        assert got == expected
        assert got[1] == [next_id]
        assert enc.fallback_docs == 2
    finally:
        enc.close()


def test_build_shared_library_cache_hit_aborts_matching_warm_build(tmp_path):
    """If target_so appears while a warm build runs, build_shared_library detaches and aborts it immediately."""
    _, target_so, _, _ = bpe_encoder._resolve_build_target(tmp_path)
    with warm_native_bpe_build(cache_dir=tmp_path):
        pending = bpe_encoder._warm_build
        assert pending is not None
        stage_dir = pending.stage_dir
        assert stage_dir is not None
        proc = pending.proc
        assert proc is not None
        pgid = proc.pid
        target_so.write_bytes(b"fake-so")
        got = build_shared_library(cache_dir=tmp_path)
        assert got == target_so
        assert bpe_encoder._warm_build is None
        assert proc.poll() is not None
        with pytest.raises(ProcessLookupError):
            os.killpg(pgid, 0)
        assert not stage_dir.exists()


def test_build_shared_library_aborts_pending_on_exception(tmp_path, monkeypatch):
    """An exception during finish() still aborts the build process group and removes the staging directory."""
    aborted: list[bpe_encoder._PendingBuild] = []
    orig_abort = bpe_encoder._PendingBuild.abort

    def _spy_abort(self):
        aborted.append(self)
        return orig_abort(self)

    def _boom(self):
        raise KeyboardInterrupt("simulated interrupt")

    monkeypatch.setattr(bpe_encoder._PendingBuild, "finish", _boom)
    monkeypatch.setattr(bpe_encoder._PendingBuild, "abort", _spy_abort)
    with pytest.raises(KeyboardInterrupt):
        build_shared_library(cache_dir=tmp_path)
    assert len(aborted) == 1
    proc = aborted[0].proc
    assert proc is not None and proc.poll() is not None
    with pytest.raises(ProcessLookupError):
        os.killpg(proc.pid, 0)
    assert aborted[0].stage_dir is not None and not aborted[0].stage_dir.exists()


def test_pending_build_start_cleans_up_on_script_write_failure(tmp_path, monkeypatch):
    """If writing build.sh fails in start(), stage_dir is removed cleanly."""
    target_dir, target_so, digest, src_dir = bpe_encoder._resolve_build_target(tmp_path)
    pending = bpe_encoder._PendingBuild(src_dir, target_dir, target_so, digest)

    def _fail_write(self, stage_dir, out_so):
        raise OSError("simulated disk full")

    monkeypatch.setattr(bpe_encoder._PendingBuild, "_write_build_script", _fail_write)
    with pytest.raises(OSError, match="simulated disk full"):
        pending.start()
    assert pending.proc is None
    assert pending.stage_dir is not None and not pending.stage_dir.exists()


@pytest.mark.parametrize(
    "bad_raw",
    [
        b"",
        b"{",
        b'{"a": 1} trailing',
        b'{"a": "\\q"}',
        b'{"a": "raw\nnewline"}',
        b'{"a": "\\uD800"}',
        b'{"a": "\\uDC00"}',
        b'{"a": "\\uD800\\u0041"}',
    ],
)
def test_cpp_json_builder_rejects_malformed_json(bad_raw):
    handle, _, reason = _create_from_json_bytes(bad_raw)
    assert handle is None
    assert reason


def test_cpp_json_builder_rejects_strict_schema_and_vocab_errors(synthetic_qwen2_tokenizer):
    base = json.loads(synthetic_qwen2_tokenizer.backend_tokenizer.to_str())

    def _mut(fn):
        c = copy.deepcopy(base)
        fn(c)
        return json.dumps(c).encode("utf-8")

    bad_payloads = [
        _mut(lambda c: c.update({"normalizer": {"type": "NFC", "extra": 1}})),
        _mut(lambda c: c["pre_tokenizer"]["pretokenizers"][0]["pattern"].update({"extra": 1})),
        _mut(lambda c: c["pre_tokenizer"]["pretokenizers"][0].update({"invert": 0})),
        _mut(lambda c: c["pre_tokenizer"]["pretokenizers"][1].update({"add_prefix_space": 0})),
        _mut(lambda c: c["pre_tokenizer"]["pretokenizers"][1].update({"use_regex": 0})),
        _mut(lambda c: c["model"].update({"byte_fallback": None})),
        _mut(lambda c: c["model"]["vocab"].pop("a")),
        _mut(lambda c: c["model"]["vocab"].update({"bad_neg": -1})),
        _mut(lambda c: c["model"]["vocab"].update({"bad_big": 2**31})),
        _mut(lambda c: c["model"]["vocab"].update({"bad_float": 1.5})),
        _mut(lambda c: c["model"]["merges"].insert(0, "a b c")),
        _mut(lambda c: c["model"]["merges"].insert(0, ["nonexistent_tok_x", "a"])),
        _mut(lambda c: c.update({"added_tokens": [{"content": ""}]})),
        _mut(lambda c: c.update({"added_tokens": "not-a-list"})),
    ]
    for payload in bad_payloads:
        handle, _, reason = _create_from_json_bytes(payload)
        assert handle is None, payload[:120]
        assert reason


def test_build_hash_changes_on_any_source_or_flag_and_warm_cold_no_collision(tmp_path, monkeypatch):
    cache_dir = tmp_path / "hash_cache"
    _, base_so, base_digest, _ = bpe_encoder._resolve_build_target(cache_dir)

    # Changing a single TU flag changes the content hash.
    tweak_tus = list(bpe_encoder._TRANSLATION_UNITS)
    src0, flags0 = tweak_tus[0]
    tweak_tus[0] = (src0, (*flags0, "-fno-math-errno"))
    with monkeypatch.context() as mp:
        mp.setattr(bpe_encoder, "_TRANSLATION_UNITS", tuple(tweak_tus))
        _, flag_so, flag_digest, _ = bpe_encoder._resolve_build_target(cache_dir)
    assert flag_digest != base_digest and flag_so != base_so

    # Changing any single source or header file's bytes changes the content hash.
    orig_read_bytes = Path.read_bytes
    all_files = sorted({*bpe_encoder._HEADERS, *(s for s, _ in bpe_encoder._TRANSLATION_UNITS)})
    for fname in all_files:
        with monkeypatch.context() as mp:

            def _patched_read(self: Path, target: str = fname) -> bytes:
                data = orig_read_bytes(self)
                return data + b"\n" if self.name == target else data

            mp.setattr(Path, "read_bytes", _patched_read)
            _, _, mod_digest, _ = bpe_encoder._resolve_build_target(cache_dir)
        assert mod_digest != base_digest, f"hash ignored change to {fname}"

    # Warm build outside flock + concurrent cold builders do not collide and leave no staging dirs.
    race_dir = tmp_path / "warm_cold_race"
    with warm_native_bpe_build(race_dir):
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(build_shared_library, race_dir) for _ in range(3)]
            paths = [f.result() for f in futs]
    assert len(set(paths)) == 1 and paths[0].is_file()
    assert not list(race_dir.glob(".bpe_build_*"))


def _char_sp_split_info(enc: Encoder) -> tuple[bool, set[str]]:
    enabled = ctypes.c_uint8(0)
    cps = (ctypes.c_uint32 * 16)()
    num = ctypes.c_uint32(0)
    rc = enc._lib.halo_bpe_char_sp_split_info(enc._handle, ctypes.byref(enabled), cps, 16, ctypes.byref(num))
    assert rc == 0
    assert num.value <= 16
    return bool(enabled.value), {chr(cps[i]) for i in range(num.value)}


def _make_char_sp_tokenizer(extra_merges: list[tuple[str, str]] | None = None) -> PreTrainedTokenizerFast:
    vocab: dict[str, int] = {"<unk>": 0, "<eos>": 1, "<bos>": 2, "<|turn>": 3}
    next_id = 4
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = next_id
        next_id += 1
    single_chars = "\u2581" + "".join(chr(c) for c in range(0x21, 0x7F)) + "日本한국é\u0301\U0001f602\U0001f525"
    for ch in single_chars:
        if ch not in vocab:
            vocab[ch] = next_id
            next_id += 1
    merges: list[tuple[str, str]] = [
        ("a", "a"),
        ("b", "aa"),
        (">", "\u2581"),
        ("<", "/"),
        (">\u2581", "</"),
        ("\u2581", "t"),
        ("\u2581t", "h"),
        ("\u2581th", "e"),
        ("\u2581", "\u2581"),
        ("\u2581\u2581", "\u2581"),
        ("e", "\u0301"),
    ]
    if extra_merges:
        merges.extend(extra_merges)
    for left, right in merges:
        merged = left + right
        if merged not in vocab:
            vocab[merged] = next_id
            next_id += 1

    tok = Tokenizer(
        models.BPE(
            vocab=vocab,
            merges=merges,
            unk_token="<unk>",
            byte_fallback=True,
            fuse_unk=True,
            ignore_merges=False,
        )
    )
    tok.normalizer = normalizers.Replace(" ", "\u2581")
    tok.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous", invert=False)
    tok.add_special_tokens(
        [AddedToken(s, special=True, normalized=False) for s in ("<unk>", "<eos>", "<bos>", "<|turn>")]
    )
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<eos>", bos_token="<bos>", unk_token="<unk>")


def test_char_sp_encode_arrow_tiebreak_and_invalid_utf8():
    """Char-BPE matches HF on cross-word merges, tie-breaking, byte fallback, astral chars, truncation, and invalid UTF-8."""
    tok = _make_char_sp_tokenizer()
    enc = try_build(tok)
    assert isinstance(enc, Encoder)
    try:
        assert _char_sp_split_info(enc) == (True, {">"})
        native_docs = [
            "",
            "> </",
            ">\u2581</",
            "\u2581 ",
            " \u2581",
            "     ",
            "a> </b",
            "   >   </   ",
            "\u2581\u2581> \u2581</\u2581 ",
            "baaab",
            "literal \u2581 here",
            "<0x41> and <0x00> literal",
            "astral \U0001f602\U0001f525 and fallback \U0001f63e\U00010fff",
            "ctrl \r \x00 \x0c end",
            "   spaces   everywhere   ",
            "CJK 日本 한국 and combining e\u0301",
            "a" * 160,
            "the " * 40 + "> </ baaab",
        ]
        _assert_batch_and_arrow_parity(tok, enc, native_docs, expected_hf_fallbacks=0)

        # Verify > </ actually merged into the single cross-word token >▁</ and baaab took leftmost tie-break.
        out = enc.encode_batch(["> </", "baaab", "<0x41>"])
        assert out[0] == [tok.convert_tokens_to_ids(">\u2581</")]
        assert out[1] == [
            tok.convert_tokens_to_ids("baa"),
            tok.convert_tokens_to_ids("a"),
            tok.convert_tokens_to_ids("b"),
        ]
        assert tok.convert_tokens_to_ids("<0x41>") not in out[2]

        # Added tokens route per-document to HF.
        mixed = ["clean the > </", "has <eos> token", "prefix <|turn> suffix", "baaab"]
        _assert_batch_and_arrow_parity(tok, enc, mixed, expected_hf_fallbacks=2)

        # Invalid UTF-8 bytes in raw C++ call trigger FALLBACK_HF without error or OOM.
        raw_bad = b"bad\xffutf8"
        raw_arr = np.frombuffer(raw_bad, dtype=np.uint8)
        doc_off = np.array([0, len(raw_bad)], dtype=np.uint64)
        out_ids_ptr = ctypes.POINTER(ctypes.c_int32)()
        out_total = ctypes.c_uint64(0)
        out_off = np.zeros(2, dtype=np.uint64)
        out_fb = np.zeros(1, dtype=np.uint8)
        out_nfb = ctypes.c_uint32(0)
        rc = enc._lib.halo_bpe_encode_batch(
            enc._handle,
            raw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            doc_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            1,
            0,
            ctypes.byref(out_ids_ptr),
            ctypes.byref(out_total),
            out_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_fb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(out_nfb),
        )
        assert rc == 0
        assert out_nfb.value == 1
        assert int(out_fb[0]) == 1

        # Arrow truncation past doc_limit must still validate UTF-8 across the tail and return FALLBACK_HF.
        raw_trunc_bad = b"the the the the \xfftail"
        raw_tarr = np.frombuffer(raw_trunc_bad, dtype=np.uint8)
        t_doc_off = np.array([0, len(raw_trunc_bad)], dtype=np.int32)
        t_out_ids = np.zeros(8, dtype=np.int32)
        t_out_off = np.zeros(2, dtype=np.int64)
        t_kept = ctypes.c_uint32(0)
        t_fb_orig = np.zeros(1, dtype=np.uint32)
        t_fb_slot = np.zeros(1, dtype=np.uint32)
        t_fb_reason = np.zeros(1, dtype=np.uint8)
        t_nfb = ctypes.c_uint32(0)
        rc2 = enc._lib.halo_bpe_encode_arrow_batch(
            enc._handle,
            raw_tarr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_void_p(t_doc_off.ctypes.data),
            4,
            1,
            0,
            1,
            2,
            0,
            0,
            t_out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            8,
            t_out_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.byref(t_kept),
            t_fb_orig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            t_fb_slot.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            t_fb_reason.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(t_nfb),
        )
        assert rc2 == 0
        assert t_nfb.value == 1
        assert int(t_fb_reason[0]) == 1
    finally:
        enc.close()


def test_char_sp_json_builder_fail_closed_and_byte_level_unchanged(synthetic_qwen2_tokenizer):
    """Char-BPE shape check fails closed on any mutation, and byte-level modes keep rejecting char-BPE knobs."""
    char_base = json.loads(_make_char_sp_tokenizer().backend_tokenizer.to_str())
    qwen_base = json.loads(synthetic_qwen2_tokenizer.backend_tokenizer.to_str())

    def _mut(base, fn):
        c = copy.deepcopy(base)
        fn(c)
        return json.dumps(c).encode("utf-8")

    bad_payloads = [
        _mut(char_base, lambda c: c["normalizer"].update({"extra": 1})),
        _mut(char_base, lambda c: c["normalizer"]["pattern"].update({"extra": 1})),
        _mut(char_base, lambda c: c["normalizer"].update({"content": "_"})),
        _mut(char_base, lambda c: c["normalizer"].update({"pattern": {"Regex": " "}})),
        _mut(char_base, lambda c: c.update({"normalizer": None})),
        _mut(char_base, lambda c: c.update({"normalizer": {"type": "NFC"}})),
        _mut(char_base, lambda c: c["pre_tokenizer"].update({"extra": 1})),
        _mut(char_base, lambda c: c["pre_tokenizer"]["pattern"].update({"extra": 1})),
        _mut(char_base, lambda c: c["pre_tokenizer"].update({"behavior": "Isolated"})),
        _mut(char_base, lambda c: c["pre_tokenizer"].update({"invert": True})),
        _mut(char_base, lambda c: c["model"].update({"byte_fallback": False})),
        _mut(char_base, lambda c: c["model"].update({"ignore_merges": True})),
        _mut(char_base, lambda c: c["added_tokens"][0].update({"normalized": True})),
        _mut(char_base, lambda c: c["added_tokens"][0].pop("normalized")),
        _mut(char_base, lambda c: c["model"]["vocab"].pop("<0x0A>")),
        _mut(char_base, lambda c: c["model"]["vocab"].pop("\u2581")),
        # Byte-level modes must continue rejecting char-BPE knobs.
        _mut(qwen_base, lambda c: c["model"].update({"byte_fallback": True})),
        _mut(qwen_base, lambda c: c["model"].update({"unk_token": "<unk>"})),
        _mut(qwen_base, lambda c: c.update({"normalizer": char_base["normalizer"]})),
    ]
    for payload in bad_payloads:
        handle, _, reason = _create_from_json_bytes(payload)
        assert handle is None, payload[:160]
        assert reason


def test_char_sp_split_safeguards():
    """Char-BPE split set handles astral codepoints, disables past 8 unsafe left chars, and disables on <0xXX> left merges."""
    tok_astral = _make_char_sp_tokenizer([("\u2581", "a"), ("\U0001f602", "\u2581a")])
    enc_astral = try_build(tok_astral)
    assert isinstance(enc_astral, Encoder)
    try:
        assert _char_sp_split_info(enc_astral) == (True, {">", "\U0001f602"})
        _assert_batch_and_arrow_parity(
            tok_astral,
            enc_astral,
            ["\U0001f602 a", "\U0001f602\u2581a", "x \U0001f602 a > </"],
            expected_hf_fallbacks=0,
        )
    finally:
        enc_astral.close()

    # 8 unsafe left codepoints keeps splitting enabled; 9 disables it (whole-document fallback still matches HF).
    extra_7 = [(chr(ord("c") + i), "\u2581t") for i in range(7)]
    tok_8 = _make_char_sp_tokenizer(extra_7)
    enc_8 = try_build(tok_8)
    assert isinstance(enc_8, Encoder)
    try:
        enabled, unsafe_set = _char_sp_split_info(enc_8)
        assert enabled is True
        assert unsafe_set == {">", *(chr(ord("c") + i) for i in range(7))}
        _assert_batch_and_arrow_parity(tok_8, enc_8, ["c the d the > </", "a> </b"], expected_hf_fallbacks=0)
    finally:
        enc_8.close()

    tok_9 = _make_char_sp_tokenizer([*extra_7, ("z", "\u2581t")])
    enc_9 = try_build(tok_9)
    assert isinstance(enc_9, Encoder)
    try:
        assert _char_sp_split_info(enc_9) == (False, set())
        _assert_batch_and_arrow_parity(tok_9, enc_9, ["z the > </", "a> </b", "     "], expected_hf_fallbacks=0)
    finally:
        enc_9.close()

    # Any <0xXX> byte-fallback token as a merge left operand disables splitting.
    tok_bf = _make_char_sp_tokenizer([("<0xF0>", "<0x9F>")])
    enc_bf = try_build(tok_bf)
    assert isinstance(enc_bf, Encoder)
    try:
        assert _char_sp_split_info(enc_bf) == (False, set())
        _assert_batch_and_arrow_parity(
            tok_bf, enc_bf, ["fallback \U0001f63e the > </", "a> </b"], expected_hf_fallbacks=0
        )
    finally:
        enc_bf.close()


def test_gemma4_cached_char_sp_parity():
    """Cached Gemma 4 tokenizer derives L == {'>'} and matches HF across split edge cases and Arrow truncation."""
    try:
        tok = AutoTokenizer.from_pretrained("google/gemma-4-26B-A4B-it", local_files_only=True)
    except Exception as exc:
        pytest.skip(f"google/gemma-4-26B-A4B-it not present in local HF cache: {exc}")
    enc = try_build(tok)
    assert isinstance(enc, Encoder)
    try:
        assert _char_sp_split_info(enc) == (True, {">"})
        docs = [
            "",
            "> </",
            ">\u2581</",
            "\u2581 ",
            " \u2581",
            "     ",
            "a     b",
            "a> </b",
            "   >   </   ",
            "\u2581\u2581> \u2581</\u2581 ",
            "literal \u2581 here",
            "<0x41> and <0x00> literal",
            "astral \U0001f602\U0001f525 and fallback \U0001f63e\U00010fff",
            "ctrl \r \x00 \x0c end",
            "   spaces   everywhere   ",
            "CJK 日本語 한국어 and combining e\u0301",
            "long_unbroken_piece_" * 10,
            "a" * 200,
            "The quick brown fox jumps over the lazy dog. " * 20,
        ]
        _assert_batch_and_arrow_parity(tok, enc, docs, expected_hf_fallbacks=0)
        mixed = ["clean text", "with <eos> special", "with <|turn>user", "tail > </"]
        _assert_batch_and_arrow_parity(tok, enc, mixed, expected_hf_fallbacks=2)
    finally:
        enc.close()


def _read_exported_symbols(so_path: Path) -> set[str]:
    nm = subprocess.run(
        ["nm", "-D", "--defined-only", str(so_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return {
        line.split()[-1]
        for line in nm.stdout.splitlines()
        if len(line.split()) >= 3
        and line.split()[1] in {"T", "W", "B", "D", "R"}
        and not line.split()[-1].startswith("_")
    }


def test_native_bpe_exported_symbols_and_no_libstdcpp(tmp_path):
    """BPE (full and scanner-selective) and Parquet shared libraries keep -fvisibility=hidden and no libstdc++."""
    expected_bpe = {
        "halo_bpe_add_added_patterns",
        "halo_bpe_char_sp_split_info",
        "halo_bpe_clone_state",
        "halo_bpe_create_from_json",
        "halo_bpe_destroy",
        "halo_bpe_encode_arrow_batch",
        "halo_bpe_encode_batch",
        "halo_bpe_free",
        "halo_bpe_scan_debug",
        "halo_pack_bfd",
    }
    expected_parquet = {
        "halo_parquet_decode_batch",
        "halo_parquet_free",
        "halo_parquet_scan_column",
    }
    for so_path, expected in (
        (build_shared_library(cache_dir=tmp_path), expected_bpe),
        (build_shared_library(cache_dir=tmp_path, scanner=SCANNER_TEKKEN), expected_bpe),
        (build_parquet_library(cache_dir=tmp_path), expected_parquet),
    ):
        assert _read_exported_symbols(so_path) == expected
        ldd = subprocess.run(["ldd", str(so_path)], check=True, capture_output=True, text=True)
        assert "libstdc++" not in ldd.stdout


def test_resolve_compiler_version_missing_gxx_raises_loudly(monkeypatch):
    """Missing g++ raises NativeBuildError via g++ --version."""
    monkeypatch.setattr(bpe_encoder, "_compiler_version", None)
    orig_run = subprocess.run

    def _missing_gxx(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "g++":
            raise FileNotFoundError("No such file or directory: 'g++'")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _missing_gxx)
    with pytest.raises(bpe_encoder.NativeBuildError, match=r"g\+\+"):
        bpe_encoder._resolve_compiler_version()


def test_resolve_build_target_changes_digest_on_link_cmd_and_script_template(tmp_path, monkeypatch):
    """Changing the resolved link command or build script template invalidates the cached .so digest."""
    monkeypatch.setattr(bpe_encoder, "_link_cmd", ("gcc", "-shared"))
    _, _, d1, _ = bpe_encoder._resolve_build_target(tmp_path)
    monkeypatch.setattr(bpe_encoder, "_link_cmd", ("gcc", "-shared", "-fuse-ld=gold"))
    _, _, d2, _ = bpe_encoder._resolve_build_target(tmp_path)
    assert d1 != d2
    monkeypatch.setattr(bpe_encoder, "_BUILD_SCRIPT_TEMPLATE", bpe_encoder._BUILD_SCRIPT_TEMPLATE + "# v2\n")
    _, _, d3, _ = bpe_encoder._resolve_build_target(tmp_path)
    assert d3 != d2


def test_pending_build_spawn_oserror_raises_and_cleans_up(tmp_path, monkeypatch):
    """An OSError while spawning /bin/sh in _PendingBuild.start raises NativeBuildError and cleans up stage_dir."""
    orig_popen = subprocess.Popen

    def _flaky_popen(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "/bin/sh":
            raise OSError("simulated EAGAIN")
        return orig_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", _flaky_popen)
    with pytest.raises(NativeBuildError, match="simulated EAGAIN"):
        build_shared_library(cache_dir=tmp_path)

    assert not list(tmp_path.glob(".bpe_build_*"))
    assert not list(tmp_path.glob("*.so"))


def test_pending_build_broken_tu_surfaces_stderr_and_leaves_no_orphans(tmp_path):
    """A deliberately broken TU raises NativeBuildError containing g++ stderr and leaves zero process-group orphans."""
    src_copy = tmp_path / "src"
    src_copy.mkdir()
    orig_src_dir = Path(bpe_encoder.__file__).resolve().parent
    all_files = sorted({*bpe_encoder._HEADERS, *(s for s, _ in bpe_encoder._TRANSLATION_UNITS)})
    for fname in all_files:
        shutil.copy2(orig_src_dir / fname, src_copy / fname)
    broken_tu = src_copy / "bpe_batch.cpp"
    broken_tu.write_text('#error "halo_deliberate_broken_tu_stderr"\n', encoding="utf-8")

    cache_dir = tmp_path / "cache"
    target_so = cache_dir / "bpe_encoder_broken.so"
    pending = bpe_encoder._PendingBuild(src_copy, cache_dir, target_so, "broken_tu_test")
    pending.start()
    assert pending.proc is not None
    pgid = pending.proc.pid
    stage_dir = pending.stage_dir
    assert stage_dir is not None
    try:
        with pytest.raises(NativeBuildError, match="halo_deliberate_broken_tu_stderr"):
            pending.finish()
        assert pending.out_so is not None and not pending.out_so.exists()
        with pytest.raises(ProcessLookupError):
            os.killpg(pgid, 0)
    finally:
        pending.abort()

    assert not stage_dir.exists()
    assert not list(cache_dir.glob("*.so"))
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)


def test_pending_build_link_failure_surfaces_stderr_and_leaves_no_orphans(tmp_path, monkeypatch):
    """A failing link command raises NativeBuildError containing linker stderr and leaves zero orphans."""
    monkeypatch.setattr(bpe_encoder, "_link_cmd", ("gcc", "-shared", "-Wl,--halo-bad-link-flag"))
    started_pgids: list[int] = []
    orig_start = bpe_encoder._PendingBuild.start

    def _spy_start(self):
        orig_start(self)
        assert self.proc is not None
        started_pgids.append(self.proc.pid)

    monkeypatch.setattr(bpe_encoder._PendingBuild, "start", _spy_start)
    with pytest.raises(NativeBuildError, match="halo-bad-link-flag"):
        build_shared_library(cache_dir=tmp_path)

    assert len(started_pgids) == 1
    with pytest.raises(ProcessLookupError):
        os.killpg(started_pgids[0], 0)
    assert not list(tmp_path.glob(".bpe_build_*"))
    assert not list(tmp_path.glob("*.so"))


@pytest.mark.parametrize("ignore_sigterm", [False, True])
def test_pending_build_abort_kills_process_group_orphans(tmp_path, monkeypatch, ignore_sigterm):
    """abort() kills the runner and every background child in its process group, escalating to SIGKILL on timeout."""
    if ignore_sigterm:
        monkeypatch.setattr(bpe_encoder, "_ABORT_WAIT_TIMEOUT_S", 0.1)

    target_dir, target_so, digest, src_dir = bpe_encoder._resolve_build_target(tmp_path)
    pending = bpe_encoder._PendingBuild(src_dir, target_dir, target_so, digest)
    pids_file = tmp_path / "child_pids.txt"

    def _fake_write_script(self, stage_dir, out_so):
        trap_line = "trap '' TERM\n" if ignore_sigterm else ""
        child_cmd = "/bin/sh -c " + shlex.quote("trap '' TERM; sleep 60") if ignore_sigterm else "sleep 60"
        script = (
            f"{trap_line}"
            f"{child_cmd} & p0=$!\n"
            f"{child_cmd} & p1=$!\n"
            f'printf "%s %s\n" "$p0" "$p1" > {shlex.quote(str(pids_file))}\n'
            'wait "$p0"\n'
            'wait "$p1"\n'
        )
        script_path = stage_dir / "build.sh"
        script_path.write_text(script, encoding="utf-8")
        return script_path

    monkeypatch.setattr(bpe_encoder._PendingBuild, "_write_build_script", _fake_write_script)
    pending.start()
    assert pending.proc is not None
    pgid = pending.proc.pid
    stage_dir = pending.stage_dir
    assert stage_dir is not None

    child_pids: list[int] = []
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if pids_file.is_file():
                parts = pids_file.read_text(encoding="utf-8").split()
                if len(parts) == 2:
                    child_pids = [int(p) for p in parts]
                    break
            time.sleep(0.01)
        assert len(child_pids) == 2
        for cpid in child_pids:
            os.kill(cpid, 0)

        pending.abort()

        assert pending.proc.poll() is not None
        for cpid in child_pids:
            with pytest.raises(ProcessLookupError):
                os.kill(cpid, 0)
        with pytest.raises(ProcessLookupError):
            os.killpg(pgid, 0)
        assert not stage_dir.exists()
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, signal.SIGKILL)
        for cpid in child_pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(cpid, signal.SIGKILL)


@pytest.mark.parametrize("pattern", [O200K_PATTERN, TEKKEN_PATTERN])
def test_native_added_token_splitting_edges_and_flag_fallbacks(pattern: str):
    """Simple normalized=False added tokens split natively leftmost-longest with truncation parity;
    unimplemented flags (lstrip, rstrip, single_word, normalized=True) fall back cleanly to HF."""
    tok = _make_qwen2_tokenizer(use_nfc=False, pattern=pattern, with_added_tokens=True)
    tok.add_tokens(
        [
            AddedToken("[INST", normalized=False),
            AddedToken("[INST]", normalized=False),
            AddedToken("[INST]]", normalized=False),
            AddedToken("[/INST]", normalized=False),
            AddedToken("<|end|>", normalized=False),
            AddedToken("[[", normalized=False),
        ]
    )
    enc = try_build(tok)
    assert isinstance(enc, Encoder)
    try:
        edge_docs = [
            "[INST]",
            "[INST]]",
            "[INST",
            "[INST][INST]][/INST]<|end|>",
            "prefix [INST]] middle [INST] tail [INST",
            "[[INST]] and [[[INST]",
            "a[INST]b",
            " [INST] ",
            "[INST] ",
            " [INST]",
            "hello world [INST] foo bar [/INST] baz 12345",
        ]
        _assert_batch_and_arrow_parity(tok, enc, edge_docs, expected_hf_fallbacks=0)

        for max_len in (1, 2, 3, 4, 6):
            enc.reset_stats()
            expected_trunc = [ids[:max_len] for ids in _hf_ids(tok, edge_docs)]
            tbl = enc.encode_arrow_batch(
                pa.array(edge_docs, type=pa.string()),
                truncate=True,
                cap=max_len,
                add_eos=False,
                eos_id=None,
                include_attention_mask=True,
            )
            assert tbl.column("input_ids").to_pylist() == expected_trunc
            assert enc.fallback_docs == 0
    finally:
        enc.close()

    for flag_kw in (
        {"lstrip": True, "normalized": False},
        {"rstrip": True, "normalized": False},
        {"single_word": True, "normalized": False},
        {"normalized": True},
    ):
        flag_tok = _make_qwen2_tokenizer(use_nfc=False, pattern=pattern, with_added_tokens=True)
        flag_tok.add_tokens([AddedToken("<FLAG_TOK>", **flag_kw)])
        flag_enc = try_build(flag_tok)
        assert isinstance(flag_enc, Encoder)
        try:
            docs = ["clean text", "prefix <FLAG_TOK> suffix"]
            _assert_batch_and_arrow_parity(flag_tok, flag_enc, docs, expected_hf_fallbacks=1)
            if flag_kw.get("lstrip"):
                simple_docs = ["clean text", f"prefix {_SPECIAL} suffix"]
                _assert_batch_and_arrow_parity(flag_tok, flag_enc, simple_docs, expected_hf_fallbacks=1)
        finally:
            flag_enc.close()


def test_scanner_selective_build_rejects_wrong_scanner_and_isolates_two_tokenizers(tmp_path):
    """Scanner-selective .so fails loud with RuntimeError on an uncompiled scanner and isolates distinct scanners."""
    tekken_so = build_shared_library(cache_dir=tmp_path, scanner=SCANNER_TEKKEN)
    qwen2_so = build_shared_library(cache_dir=tmp_path, scanner=SCANNER_QWEN2)
    assert tekken_so != qwen2_so
    assert "_tekken_" in tekken_so.name
    assert "_qwen2_" in qwen2_so.name

    tekken_tok = _make_qwen2_tokenizer(use_nfc=False, pattern=TEKKEN_PATTERN, with_added_tokens=True)
    qwen2_tok = _make_qwen2_tokenizer(use_nfc=False, pattern=QWEN2_PATTERN, with_added_tokens=True)

    # Encoding a Qwen2 tokenizer through a Tekken-only .so must raise RuntimeError (never silent HF fallback).
    tekken_lib = load_shared_library(cache_dir=tmp_path, scanner=SCANNER_TEKKEN)
    qwen2_json = qwen2_tok.backend_tokenizer.to_str().encode("utf-8")
    err_buf = ctypes.create_string_buffer(512)
    meta_ptr = ctypes.POINTER(ctypes.c_uint8)()
    meta_len = ctypes.c_uint32(0)
    qwen2_buf = np.frombuffer(qwen2_json, dtype=np.uint8)
    handle = tekken_lib.halo_bpe_create_from_json(
        qwen2_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        len(qwen2_json),
        ctypes.byref(meta_ptr),
        ctypes.byref(meta_len),
        err_buf,
        len(err_buf),
    )
    assert handle != 0
    if meta_ptr:
        tekken_lib.halo_bpe_free(meta_ptr)
    wrong_enc = Encoder(qwen2_tok.backend_tokenizer, tekken_lib, handle)
    try:
        with pytest.raises(RuntimeError, match="halo_bpe_encode_batch failed with code -1"):
            wrong_enc.encode_batch(["hello world 123"])
        with pytest.raises(RuntimeError, match="halo_bpe_encode_arrow_batch failed with code -1"):
            wrong_enc.encode_arrow_batch(
                pa.array(["hello world 123"], type=pa.string()),
                truncate=False,
                cap=0,
                add_eos=False,
                eos_id=None,
                include_attention_mask=False,
            )
    finally:
        wrong_enc.close()

    # Two tokenizers with different scanners in the same process each build/load their own .so and match HF.
    tekken_tok.native_build_scanner = SCANNER_TEKKEN
    qwen2_tok.native_build_scanner = SCANNER_QWEN2
    enc_tekken = try_build(tekken_tok, cache_dir=tmp_path)
    enc_qwen2 = try_build(qwen2_tok, cache_dir=tmp_path)
    assert isinstance(enc_tekken, Encoder) and isinstance(enc_qwen2, Encoder)
    try:
        docs = ["The quick brown fox 12345!", "I'm sure they've got it.", "a\tb\nc   d"]
        _assert_batch_and_arrow_parity(tekken_tok, enc_tekken, docs, expected_hf_fallbacks=0)
        _assert_batch_and_arrow_parity(qwen2_tok, enc_qwen2, docs, expected_hf_fallbacks=0)
    finally:
        enc_tekken.close()
        enc_qwen2.close()


def test_pooled_arrow_buffer_reuse_safety_and_fallback_splicing(tmp_path, monkeypatch):
    """Pooled Arrow output buffers are never overwritten before write_table finishes and handle fallback splicing."""
    tok = _make_qwen2_tokenizer(use_nfc=False, pattern=TEKKEN_PATTERN, with_added_tokens=True)
    tok.add_tokens([AddedToken("<LSTRIP>", lstrip=True, normalized=False)])
    enc = try_build(tok)
    assert isinstance(enc, Encoder)
    try:
        # 24 blocks across 2 workers (pool size = 6 -> 4x reuse per slot).
        n_blocks, block_rows = 24, 16
        docs = [
            f"block_{b:02d}_row_{r:02d} The quick brown fox {b * 100 + r}!"
            for b in range(n_blocks)
            for r in range(block_rows)
        ]
        ds = Dataset.from_dict({"text": docs})
        expected_ids = [ids + [tok.eos_token_id] for ids in _hf_ids(tok, docs)]

        orig_write_table = ArrowWriter.write_table
        write_calls = 0

        def _checking_write_table(self, pa_table: pa.Table, *args, **kwargs):
            nonlocal write_calls
            before_ids = pa_table.column("input_ids").to_pylist()
            before_mask = pa_table.column("attention_mask").to_pylist()
            # Yield CPU so workers race to overwrite any prematurely returned buffer slot.
            time.sleep(0.002)
            assert pa_table.column("input_ids").to_pylist() == before_ids
            assert pa_table.column("attention_mask").to_pylist() == before_mask
            write_calls += 1
            return orig_write_table(self, pa_table, *args, **kwargs)

        monkeypatch.setattr(ArrowWriter, "write_table", _checking_write_table)

        cache_file = tmp_path / "pooled_text.arrow"
        features = Features({"input_ids": Sequence(Value("int32")), "attention_mask": Sequence(Value("int32"))})
        coordinated_map._write_native_text_cache(
            ds,
            "text",
            enc,
            str(cache_file),
            features=features,
            truncate=False,
            cap=0,
            add_eos=True,
            eos_id=tok.eos_token_id,
            include_attention_mask=True,
            num_proc=2,
            block_size=block_rows,
        )
        assert write_calls == n_blocks
        written = Dataset.from_file(str(cache_file))
        assert written["input_ids"] == expected_ids
        assert written["attention_mask"] == [[1] * len(row) for row in expected_ids]

        # Fallback splicing (n_fallbacks > 0) returns fresh buffers unaffected by subsequent slot reuse.
        slot = ArrowEncodeBufferSlot()
        fb_docs = ["clean first doc", "prefix   <LSTRIP> suffix", "clean third doc"]
        enc.reset_stats()
        fb_tbl = enc.encode_arrow_batch(
            pa.array(fb_docs, type=pa.string()),
            truncate=False,
            cap=0,
            add_eos=False,
            eos_id=None,
            include_attention_mask=True,
            buffer_slot=slot,
        )
        assert enc.fallback_docs == 1
        fb_expected = _hf_ids(tok, fb_docs)
        # Overwrite the same slot with a completely different batch.
        other_docs = ["completely different content 987654321 " * 4 for _ in range(8)]
        other_tbl = enc.encode_arrow_batch(
            pa.array(other_docs, type=pa.string()),
            truncate=False,
            cap=0,
            add_eos=False,
            eos_id=None,
            include_attention_mask=True,
            buffer_slot=slot,
        )
        assert fb_tbl.column("input_ids").to_pylist() == fb_expected
        assert other_tbl.column("input_ids").to_pylist() == _hf_ids(tok, other_docs)

        # Packed encode_and_pack_arrow_block reusing one slot across blocks matches unpooled output.
        pack_slot = ArrowEncodeBufferSlot()
        for b in range(4):
            blk = pa.array(docs[b * block_rows : (b + 1) * block_rows], type=pa.string())
            pooled_packed = enc.encode_and_pack_arrow_block(
                blk, eos_id=tok.eos_token_id, seq_length=64, strategy="bfd", buffer_slot=pack_slot
            )
            unpooled_packed = enc.encode_and_pack_arrow_block(
                blk, eos_id=tok.eos_token_id, seq_length=64, strategy="bfd"
            )
            assert pooled_packed.equals(unpooled_packed)
    finally:
        enc.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
