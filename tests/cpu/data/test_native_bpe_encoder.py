#!/usr/bin/env python
"""Tests for Halo's native C++ byte-level BPE encoder: parity on adversarial inputs, fallback triggers,
unsupported-pipeline rejections, parity-probe failure, and content-hashed build cache/locking."""

from __future__ import annotations

import concurrent.futures
import copy
import ctypes
import json
import logging
import os
import subprocess
import time
from pathlib import Path

import pyarrow as pa
import pytest
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from halo.data.bpe import encoder as bpe_encoder
from halo.data.bpe.encoder import (
    O200K_PATTERN,
    QWEN2_PATTERN,
    TEKKEN_PATTERN,
    Encoder,
    NativeBuildError,
    build_shared_library,
    load_shared_library,
    supports_fast_batch_encode,
    try_build,
    warm_native_bpe_build,
)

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


@pytest.mark.parametrize("bad_merge", [["", "a"], ["a", ""], " a", "a "])
def test_empty_merge_half_rejected(synthetic_qwen2_tokenizer, bad_merge):
    cfg = bpe_encoder.json.loads(synthetic_qwen2_tokenizer.backend_tokenizer.to_str())
    cfg["model"]["vocab"][""] = len(cfg["model"]["vocab"])
    cfg["model"]["merges"] = [bad_merge, *cfg["model"]["merges"]]
    parsed = bpe_encoder._parse_tables(cfg)
    assert isinstance(parsed, str)
    assert "empty BPE merge half" in parsed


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

    # Warm hit must not invoke g++.
    orig_run = subprocess.run

    def _forbid_compile(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "g++" and "-shared" in cmd:
            raise AssertionError("g++ should not run on a warm build cache")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _forbid_compile)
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

    # Added tokens across both '<' and '[' first bytes trigger per-document fallback and match HF.
    enc.reset_stats()
    mixed = [
        "clean fast doc",
        f"has {_SPECIAL} special",
        "has [INST] bracket added token",
        "has [not_added] and <not_added>",
        "ends with [/INST]",
    ]
    assert enc.encode_batch(mixed) == _hf_ids(tokenizer, mixed)
    assert enc.fallback_docs == 3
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
    reason = bpe_encoder._find_unsupported_pipeline_reason(cfg)
    assert reason is not None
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
        handle[0].wait(timeout=30)
        t1 = time.perf_counter()
        warm_so = build_shared_library(warm_dir)
        wait_s = time.perf_counter() - t1

    assert warm_so.name == cold_so.name and warm_so.is_file()
    assert not list(warm_dir.glob("*.tmp.so")) and bpe_encoder._warm_build is None
    assert wait_s < cold_s * 0.5, f"expected overlapped wait ({wait_s:.3f}s) << cold build ({cold_s:.3f}s)"
    assert any("overlapped" in rec.message and "waited" in rec.message for rec in caplog.records)
    assert load_shared_library(warm_dir) is not None


def test_warm_native_bpe_build_unused_cleans_child_and_temp(tmp_path):
    cache_dir = tmp_path / "unused"
    with warm_native_bpe_build(cache_dir):
        handle = bpe_encoder._warm_build
        assert handle is not None
        proc, tmp_so, _, _ = handle

    assert proc.poll() is not None
    with pytest.raises(ProcessLookupError):
        os.kill(proc.pid, 0)
    assert not tmp_so.exists() and not list(cache_dir.glob("*.so"))
    assert bpe_encoder._warm_build is None


def test_warm_native_bpe_build_failing_compile_raises_with_stderr(tmp_path, monkeypatch):
    cache_dir = tmp_path / "broken"
    monkeypatch.setattr(bpe_encoder, "_COMPILE_FLAGS", ("-O3", "-std=c++17", "-shared", "-fPIC", "-fhalo-bad-flag"))
    with warm_native_bpe_build(cache_dir):
        assert bpe_encoder._warm_build is not None
        with pytest.raises(NativeBuildError, match="fhalo-bad-flag"):
            build_shared_library(cache_dir)

    assert not list(cache_dir.glob("*.so")) and bpe_encoder._warm_build is None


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
    _, tok = nfc_parity_tokenizer
    enc = try_build(tok)
    assert isinstance(enc, Encoder)
    try:
        _assert_batch_and_arrow_parity(tok, enc, _NFC_CORPUS, expected_hf_fallbacks=0)
        nfc_edges = [_NFC_CORPUS[0], "clean", _NFC_CORPUS[2], "", "clean tail", _NFC_CORPUS[3]]
        _assert_batch_and_arrow_parity(tok, enc, nfc_edges, expected_hf_fallbacks=0)
        special = _SPECIAL if _SPECIAL in tok.get_vocab() else tok.eos_token
        mixed = [_NFC_CORPUS[0], "clean", f"hf {special} added", _NFC_CORPUS[3], _NFC_CORPUS[1]]
        _assert_batch_and_arrow_parity(tok, enc, mixed, expected_hf_fallbacks=1)
    finally:
        enc.close()


def test_nfc_and_non_nfc_added_tokens_route_to_hf(nfc_parity_tokenizer):
    """Raw non-NFC and post-NFC added tokens route to HF with original raw text across Qwen3 and o200k."""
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
        _assert_batch_and_arrow_parity(tok, enc, raw_docs, expected_hf_fallbacks=1)
        assert tok.convert_tokens_to_ids(raw_non_nfc) in enc.encode_batch(raw_docs)[1]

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
