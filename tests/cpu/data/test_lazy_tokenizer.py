#!/usr/bin/env python
"""Lazy fast-tokenizer proxy: equivalence guard, zero in-clock HF load, self-probe, key sensitivity, and parity."""

import hashlib
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from datasets import Dataset
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast

from halo.data.bpe import encoder as bpe_encoder
from halo.data.bpe.encoder import (
    O200K_PATTERN,
    QWEN2_PATTERN,
    TEKKEN_PATTERN,
    resolve_cached_encoder,
    resolve_cached_encoder_key,
    supports_fast_batch_encode,
    try_build,
)
from halo.data.bpe.lazy_tokenizer import LazyFastTokenizer, find_lazy_tokenizer, find_pre_tokenizer_scanner
from halo.data.pipeline import map_cache_key
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_and_pack_text_dataset, tokenize_dataset

_CORPUS = [
    "The quick brown fox jumps over the lazy dog. 12345",
    "Alpha beta gamma delta epsilon zeta eta theta.",
    "def compute(x, y):\n    return (x + y) * 2\n",
]

_CACHED_FAMILIES = (
    ("mistral4", "models--mistralai--Mistral-Small-4-119B-2603"),
    ("qwen3", "models--Qwen--Qwen3-4B-Instruct-2507"),
    ("gptoss", "models--openai--gpt-oss-20b"),
    ("gemma4", "models--google--gemma-4-26B-A4B-it"),
)


def _find_cached_snapshot(dirname: str) -> str | None:
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    snaps = sorted((hf_home / "hub" / dirname / "snapshots").glob("*"))
    return str(snaps[-1]) if snaps else None


def _save_synthetic_tokenizer(
    dest: Path,
    *,
    pattern: str = TEKKEN_PATTERN,
    use_nfc: bool = False,
) -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.BPE())
    if use_nfc:
        tok.normalizer = normalizers.NFC()
    tok.decoder = decoders.ByteLevel()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.train_from_iterator(
        _CORPUS,
        trainers.BpeTrainer(
            vocab_size=384,
            special_tokens=["<s>", "</s>", "<pad>", "[AUDIO]", "[INST]", "[/INST]"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>", pad_token="<pad>")
    fast.save_pretrained(dest)
    return fast


def _assert_proxy_matches_eager(proxy: LazyFastTokenizer, eager: PreTrainedTokenizerBase) -> None:
    for attr in (
        "name_or_path",
        "vocab_size",
        "eos_token",
        "eos_token_id",
        "pad_token",
        "pad_token_id",
        "bos_token",
        "bos_token_id",
        "padding_side",
        "truncation_side",
        "chat_template",
    ):
        assert getattr(proxy, attr) == getattr(eager, attr), attr
    assert len(proxy) == len(eager)


@pytest.mark.parametrize(
    ("pattern", "use_nfc"),
    [(TEKKEN_PATTERN, False), (O200K_PATTERN, False), (QWEN2_PATTERN, True)],
)
def test_find_lazy_tokenizer_parity_and_zero_hf_load(tmp_path: Path, pattern: str, use_nfc: bool):
    tok_dir = tmp_path / "tok"
    _save_synthetic_tokenizer(tok_dir, pattern=pattern, use_nfc=use_nfc)

    hf_calls = 0

    def _hf_loader() -> PreTrainedTokenizerBase:
        nonlocal hf_calls
        hf_calls += 1
        return AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)

    proxy = find_lazy_tokenizer(str(tok_dir), hf_loader=_hf_loader)
    assert isinstance(proxy, LazyFastTokenizer)
    assert not proxy.is_hf_loaded
    assert hf_calls == 0

    assert getattr(proxy, "tokenizer", None) is None
    assert supports_fast_batch_encode(proxy)
    assert proxy.fast_content_sig()
    key = resolve_cached_encoder_key(proxy)
    assert key is not None

    docs = [
        *_CORPUS,
        "decomposed cafe\u0301 re\u0301sume\u0301 nai\u0308ve",
        *(
            [
                "About CT School Shooting [AUDIO]\nThe Newtown, Connecticut",
                "differently.\n- <del> or <s> or <strike>\n- To add",
                "prefix <s> middle [INST] body [/INST] </s> tail",
            ]
            if not use_nfc
            else []
        ),
    ]
    ds = Dataset.from_dict({"text": docs})
    cfg = PreprocessingConfig(
        model_name_or_path=str(tok_dir), mode="text", max_length=32, pack_sequences=True, num_proc=1
    )
    assert map_cache_key.function_cache_id(
        build_text_row_processor(proxy, max_length=32, text_field="text", append_eos=True, truncate=False)
    )
    tok_ds = tokenize_dataset(ds, proxy, cfg, "train")
    packed_ds = tokenize_and_pack_text_dataset(ds, proxy, cfg, "train")
    unpacked_cfg = PreprocessingConfig(
        model_name_or_path=str(tok_dir), mode="text", max_length=32, pack_sequences=False, num_proc=1
    )
    unpacked_ds = tokenize_dataset(ds, proxy, unpacked_cfg, "train")

    assert not proxy.is_hf_loaded
    assert hf_calls == 0

    eager = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)
    _assert_proxy_matches_eager(proxy, eager)
    assert not proxy.is_hf_loaded

    assert tok_ds["input_ids"] == tokenize_dataset(ds, eager, cfg, "train")["input_ids"]
    assert packed_ds["input_ids"] == tokenize_and_pack_text_dataset(ds, eager, cfg, "train")["input_ids"]
    assert unpacked_ds["input_ids"] == tokenize_dataset(ds, eager, unpacked_cfg, "train")["input_ids"]

    # Concurrent post-clock backend_tokenizer access loads HF once and produces identical tokenizer_sha256.
    shas: list[str] = []
    barrier = threading.Barrier(4)

    def _worker() -> None:
        barrier.wait()
        shas.append(hashlib.sha256(proxy.backend_tokenizer.to_str().encode("utf-8")).hexdigest())

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert proxy.is_hf_loaded
    assert hf_calls == 1
    expected_sha = hashlib.sha256(eager.backend_tokenizer.to_str().encode("utf-8")).hexdigest()
    assert shas == [expected_sha] * 4
    # Unimplemented methods delegate transparently to the materialized HF tokenizer.
    assert (
        proxy("hello world", add_special_tokens=False)["input_ids"]
        == eager("hello world", add_special_tokens=False)["input_ids"]
    )
    assert proxy.convert_tokens_to_ids("[AUDIO]") == eager.convert_tokens_to_ids("[AUDIO]")


def test_lazy_tokenizer_delegates_unimplemented_attr_and_call_lazily(tmp_path: Path):
    tok_dir = tmp_path / "tok"
    _save_synthetic_tokenizer(tok_dir)
    hf_calls = 0

    def _hf_loader() -> PreTrainedTokenizerBase:
        nonlocal hf_calls
        hf_calls += 1
        return AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)

    proxy = find_lazy_tokenizer(str(tok_dir), hf_loader=_hf_loader)
    assert isinstance(proxy, LazyFastTokenizer)
    assert not proxy.is_hf_loaded
    eager = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)

    assert proxy.convert_tokens_to_ids("</s>") == eager.convert_tokens_to_ids("</s>")
    assert proxy.is_hf_loaded
    assert hf_calls == 1
    assert proxy.encode("The quick brown fox", add_special_tokens=False) == eager.encode(
        "The quick brown fox", add_special_tokens=False
    )
    assert hf_calls == 1


def test_lazy_tokenizer_overrides_and_key_sensitivity(tmp_path: Path):
    tok_dir = tmp_path / "tok"
    _save_synthetic_tokenizer(tok_dir)

    base_cfg = PreprocessingConfig(model_name_or_path=str(tok_dir), mode="text")
    ovr_eos_cfg = PreprocessingConfig(model_name_or_path=str(tok_dir), mode="text", eos_token="<s>")
    ovr_pad_cfg = PreprocessingConfig(model_name_or_path=str(tok_dir), mode="text", pad_token="</s>")
    ovr_bos_cfg = PreprocessingConfig(model_name_or_path=str(tok_dir), mode="text", bos_token="</s>")

    proxies = {
        name: prepare_dataset_tool.load_tokenizer(cfg)
        for name, cfg in (("base", base_cfg), ("eos", ovr_eos_cfg), ("pad", ovr_pad_cfg), ("bos", ovr_bos_cfg))
    }
    for name, cfg in (("base", base_cfg), ("eos", ovr_eos_cfg), ("pad", ovr_pad_cfg), ("bos", ovr_bos_cfg)):
        proxy = proxies[name]
        assert isinstance(proxy, LazyFastTokenizer)
        assert not proxy.is_hf_loaded
        eager = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)
        prepare_dataset_tool.apply_tokenizer_overrides(eager, cfg)
        _assert_proxy_matches_eager(proxy, eager)
        assert not proxy.is_hf_loaded

    # Keys are deterministic and change whenever any override changes.
    sample_ds = Dataset.from_dict({"text": ["hello"]})

    def _keys(tok: LazyFastTokenizer) -> tuple[str | None, str]:
        enc_key = resolve_cached_encoder_key(tok)
        proc = build_text_row_processor(tok, max_length=32, text_field="text", append_eos=True, truncate=False)
        map_key = map_cache_key.map_cache_file_name("map", proc, sample_ds, None, {})
        return enc_key, map_key

    base_enc, base_map = _keys(proxies["base"])
    assert _keys(prepare_dataset_tool.load_tokenizer(base_cfg)) == (base_enc, base_map)
    for name in ("eos", "pad", "bos"):
        k_enc, k_map = _keys(proxies[name])
        assert k_enc != base_enc, f"encoder key did not change on {name} override"
        assert k_map != base_map, f"map-cache key did not change on {name} override"
        assert not proxies[name].is_hf_loaded

    # Editing tokenizer.json bytes changes both keys.
    tj_path = tok_dir / "tokenizer.json"
    tj = json.loads(tj_path.read_text(encoding="utf-8"))
    tj["added_tokens"].append(
        {
            "id": 9999,
            "content": "<|extra|>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
    )
    tj_path.write_text(json.dumps(tj), encoding="utf-8")
    edited_proxy = prepare_dataset_tool.load_tokenizer(base_cfg)
    assert isinstance(edited_proxy, LazyFastTokenizer)
    edit_enc, edit_map = _keys(edited_proxy)
    assert edit_enc != base_enc
    assert edit_map != base_map
    assert not edited_proxy.is_hf_loaded


@pytest.mark.parametrize(("family", "dirname"), _CACHED_FAMILIES)
def test_cached_real_families_parity_with_and_without_overrides(family: str, dirname: str):
    snap = _find_cached_snapshot(dirname)
    if snap is None:
        pytest.skip(f"{family} snapshot not cached locally")

    base_cfg = PreprocessingConfig(
        model_name_or_path=snap, mode="text", max_length=64, pack_sequences=True, num_proc=1
    )
    bpe_encoder._encoder_cache.clear()
    proxy = prepare_dataset_tool.load_tokenizer(base_cfg)
    assert isinstance(proxy, LazyFastTokenizer)
    assert not proxy.is_hf_loaded
    key = resolve_cached_encoder_key(proxy)
    assert key is not None and not proxy.is_hf_loaded

    eager = AutoTokenizer.from_pretrained(snap, local_files_only=True, trust_remote_code=False)
    prepare_dataset_tool.apply_tokenizer_overrides(eager, base_cfg)
    _assert_proxy_matches_eager(proxy, eager)
    assert not proxy.is_hf_loaded

    # Mistral-4's 2 FineWeb-Edu added-token docs must encode natively with 0 HF fallbacks and no HF load.
    if family == "mistral4":
        two_docs = [
            "About CT School Shooting [AUDIO]\nThe Newtown, Connecticut",
            "differently.\n- <del> or <s> or <strike>\n- To add str",
        ]
        enc = resolve_cached_encoder(key, proxy)
        assert enc is not None
        enc.reset_stats()
        got = enc.encode_batch(two_docs)
        exp = [e.ids for e in eager.backend_tokenizer.encode_batch_fast(two_docs, add_special_tokens=False)]
        assert got == exp
        assert enc.fallback_docs == 0
        assert not proxy.is_hf_loaded

    # Post-clock kit-style to_str() is byte-identical.
    assert proxy.backend_tokenizer.to_str() == eager.backend_tokenizer.to_str()
    assert proxy.is_hf_loaded

    # Override eos_token to another existing special token (bos_token or pad_token) and verify parity.
    alt_eos = eager.bos_token if eager.bos_token and eager.bos_token != eager.eos_token else eager.pad_token
    if alt_eos and alt_eos != eager.eos_token:
        ovr_cfg = PreprocessingConfig(
            model_name_or_path=snap, mode="text", eos_token=alt_eos, pad_token=eager.eos_token
        )
        ovr_proxy = prepare_dataset_tool.load_tokenizer(ovr_cfg)
        assert isinstance(ovr_proxy, LazyFastTokenizer)
        assert not ovr_proxy.is_hf_loaded
        ovr_eager = AutoTokenizer.from_pretrained(snap, local_files_only=True, trust_remote_code=False)
        prepare_dataset_tool.apply_tokenizer_overrides(ovr_eager, ovr_cfg)
        _assert_proxy_matches_eager(ovr_proxy, ovr_eager)
        assert not ovr_proxy.is_hf_loaded
        assert ovr_proxy.backend_tokenizer.to_str() == ovr_eager.backend_tokenizer.to_str()


@pytest.mark.parametrize(
    "mutation",
    [
        "auto_map",
        "unknown_class",
        "split_special_tokens",
        "add_bos_token",
        "add_eos_token",
        "fix_mistral_regex",
        "add_prefix_space",
        "padding_non_null",
        "padding_after_model",
        "truncation_non_null",
        "decoder_missing_token",
        "decoder_id_mismatch",
        "decoder_flag_mismatch",
        "extra_special_absent",
        "additional_special_absent",
        "special_map_absent",
        "special_map_flag_mismatch",
        "eos_token_list",
        "eos_override_absent",
        "chat_template_override",
        "trust_remote_code",
        "unsupported_pipeline",
    ],
)
def test_find_lazy_tokenizer_rejects_unverified_or_mutating_configs(tmp_path: Path, mutation: str):
    tok_dir = tmp_path / mutation
    _save_synthetic_tokenizer(tok_dir)
    tc_path, tj_path = tok_dir / "tokenizer_config.json", tok_dir / "tokenizer.json"
    tc = json.loads(tc_path.read_text(encoding="utf-8"))
    tj = json.loads(tj_path.read_text(encoding="utf-8"))
    kwargs: dict[str, object] = {}

    if mutation == "auto_map":
        tc["auto_map"] = {"AutoTokenizer": ["custom.CustomTokenizer", None]}
    elif mutation == "unknown_class":
        tc["tokenizer_class"] = "CustomVendorTokenizerFast"
    elif mutation in (
        "split_special_tokens",
        "add_bos_token",
        "add_eos_token",
        "fix_mistral_regex",
        "add_prefix_space",
    ):
        tc[mutation] = True
    elif mutation == "padding_non_null":
        tj["padding"] = {"strategy": "BatchLongest"}
    elif mutation == "padding_after_model":
        # Place a non-null padding object ending in `]` AFTER `model` so the merges-skipper cannot drop it.
        model_val = tj.pop("model")
        tj["model"] = model_val
        tj["padding"] = {"strategy": [1]}
    elif mutation == "truncation_non_null":
        tj["truncation"] = {"max_length": 128}
    elif mutation == "decoder_missing_token":
        tc.setdefault("added_tokens_decoder", {})["9999"] = {
            "content": "<|missing|>",
            "lstrip": False,
            "rstrip": False,
            "single_word": False,
            "normalized": False,
            "special": True,
        }
    elif mutation == "decoder_id_mismatch":
        first = tj["added_tokens"][0]
        tc.setdefault("added_tokens_decoder", {})[str(first["id"] + 50)] = {
            k: first[k] for k in ("content", "lstrip", "rstrip", "single_word", "normalized", "special")
        }
    elif mutation == "decoder_flag_mismatch":
        first = tj["added_tokens"][0]
        tc.setdefault("added_tokens_decoder", {})[str(first["id"])] = {
            **{k: first[k] for k in ("content", "rstrip", "single_word", "normalized", "special")},
            "lstrip": not first["lstrip"],
        }
    elif mutation == "extra_special_absent":
        tc["extra_special_tokens"] = ["<|brand_new_special|>"]
    elif mutation == "additional_special_absent":
        tc["additional_special_tokens"] = ["<|brand_new_additional|>"]
    elif mutation == "special_map_absent":
        (tok_dir / "special_tokens_map.json").write_text(
            json.dumps({"eos_token": "<|not_in_json|>"}), encoding="utf-8"
        )
    elif mutation == "special_map_flag_mismatch":
        first = tj["added_tokens"][0]
        (tok_dir / "special_tokens_map.json").write_text(
            json.dumps({"eos_token": {"content": first["content"], "lstrip": True}}), encoding="utf-8"
        )
    elif mutation == "eos_token_list":
        tc["eos_token"] = ["</s>", "<s>"]
    elif mutation == "eos_override_absent":
        kwargs["eos_token"] = "<|unregistered_override|>"
    elif mutation == "chat_template_override":
        kwargs["chat_template"] = "{{ bos_token }}"
    elif mutation == "trust_remote_code":
        kwargs["trust_remote_code"] = True
    elif mutation == "unsupported_pipeline":
        tj["pre_tokenizer"] = {"type": "Whitespace"}

    tc_path.write_text(json.dumps(tc), encoding="utf-8")
    tj_path.write_text(json.dumps(tj), encoding="utf-8")

    result = find_lazy_tokenizer(
        str(tok_dir),
        hf_loader=lambda: (_ for _ in ()).throw(AssertionError("hf_loader must not be called")),
        **kwargs,
    )
    assert result is None


def test_lazy_self_probe_catches_eos_id_and_vocab_size_mismatch(tmp_path: Path):
    tok_dir = tmp_path / "tok"
    _save_synthetic_tokenizer(tok_dir)

    proxy = find_lazy_tokenizer(
        str(tok_dir),
        hf_loader=lambda: (_ for _ in ()).throw(AssertionError("self-probe must not load HF")),
    )
    assert isinstance(proxy, LazyFastTokenizer)
    proxy.eos_token_id = (proxy.eos_token_id or 0) + 1
    with pytest.raises(ValueError, match="Native BPE self-probe"):
        try_build(proxy)
    assert not proxy.is_hf_loaded

    proxy2 = find_lazy_tokenizer(
        str(tok_dir),
        hf_loader=lambda: (_ for _ in ()).throw(AssertionError("self-probe must not load HF")),
    )
    assert isinstance(proxy2, LazyFastTokenizer)
    proxy2.vocab_size += 1
    with pytest.raises(ValueError, match="vocab size mismatch"):
        try_build(proxy2)
    assert not proxy2.is_hf_loaded


def test_load_tokenizer_uses_lazy_proxy_only_for_eligible_text_mode(tmp_path: Path):
    tok_dir = tmp_path / "tok"
    _save_synthetic_tokenizer(tok_dir)

    text_cfg = PreprocessingConfig(model_name_or_path=str(tok_dir), mode="text")
    tok = prepare_dataset_tool.load_tokenizer(text_cfg)
    assert isinstance(tok, LazyFastTokenizer)
    assert not tok.is_hf_loaded

    for cfg in (
        PreprocessingConfig(model_name_or_path=str(tok_dir), mode="chat"),
        PreprocessingConfig(
            model_name_or_path=str(tok_dir),
            mode="chat",
            train_on_completions_only=True,
            assistant_message_template="[INST]",
        ),
        PreprocessingConfig(model_name_or_path=str(tok_dir), mode="chat", chat_template="{{ bos_token }}"),
        PreprocessingConfig(model_name_or_path=str(tok_dir), mode="text", is_vlm=True, pack_sequences=False),
        PreprocessingConfig(model_name_or_path=str(tok_dir), mode="text", trust_remote_code=True),
        PreprocessingConfig(model_name_or_path=str(tok_dir), mode="text", tokenizer_backend="gigatoken"),
    ):
        eager = prepare_dataset_tool.load_tokenizer(cfg)
        assert not isinstance(eager, LazyFastTokenizer)
        assert isinstance(eager, PreTrainedTokenizerBase)

    # Missing tokenizer.json falls back eagerly to AutoTokenizer (or None from find_lazy_tokenizer).
    no_json_dir = tmp_path / "no_json"
    no_json_dir.mkdir()
    assert (
        find_lazy_tokenizer(
            str(no_json_dir),
            hf_loader=lambda: (_ for _ in ()).throw(AssertionError("should not call")),
        )
        is None
    )


def test_lazy_tokenizer_handles_added_token_with_non_simple_flags_via_hf(tmp_path: Path):
    tok_dir = tmp_path / "tok_lstrip"
    fast = _save_synthetic_tokenizer(tok_dir)
    fast.add_tokens([AddedToken("<LSTRIP>", lstrip=True, normalized=False)])
    fast.save_pretrained(tok_dir)

    hf_calls = 0

    def _hf_loader() -> PreTrainedTokenizerBase:
        nonlocal hf_calls
        hf_calls += 1
        return AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)

    proxy = find_lazy_tokenizer(str(tok_dir), hf_loader=_hf_loader)
    assert isinstance(proxy, LazyFastTokenizer)
    enc = try_build(proxy)
    assert enc is not None
    try:
        clean = ["The quick brown fox"]
        assert enc.encode_batch(clean) == [
            e.ids
            for e in AutoTokenizer.from_pretrained(str(tok_dir)).backend_tokenizer.encode_batch_fast(
                clean, add_special_tokens=False
            )
        ]
        assert not proxy.is_hf_loaded
        assert hf_calls == 0

        tricky = ["prefix   <LSTRIP> suffix"]
        expected = [
            e.ids
            for e in AutoTokenizer.from_pretrained(str(tok_dir)).backend_tokenizer.encode_batch_fast(
                tricky, add_special_tokens=False
            )
        ]
        assert enc.encode_batch(tricky) == expected
        assert proxy.is_hf_loaded
        assert hf_calls == 1
    finally:
        enc.close()
        bpe_encoder._encoder_cache.clear()


def test_find_pre_tokenizer_scanner_handles_valid_nested_and_ambiguous_inputs(tmp_path: Path):
    """Top-level pre_tokenizer probe resolves all 4 native scanners and returns None on any doubt."""

    def seq(pat: str) -> dict[str, object]:
        return {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": pat}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
            ],
        }

    char_sp = {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False}

    for pre, expected in (
        (seq(QWEN2_PATTERN), bpe_encoder.SCANNER_QWEN2),
        (seq(O200K_PATTERN), bpe_encoder.SCANNER_O200K),
        (seq(TEKKEN_PATTERN), bpe_encoder.SCANNER_TEKKEN),
        (char_sp, bpe_encoder.SCANNER_CHAR_SP),
    ):
        # Nested keys named "pre_tokenizer" and string values must not confuse the top-level probe.
        doc = {
            "version": "1.0",
            "note": "pre_tokenizer",
            "model": {"pre_tokenizer": {"type": "Whitespace"}},
            "pre_tokenizer": pre,
            "added_tokens": [{"content": "pre_tokenizer"}],
        }
        assert find_pre_tokenizer_scanner(json.dumps(doc).encode("utf-8")) == expected

    # Missing, nested-only, ambiguous duplicate, unknown regex/type, malformed JSON, non-dict root -> None.
    assert find_pre_tokenizer_scanner(b'{"version":"1.0"}') is None
    assert find_pre_tokenizer_scanner(json.dumps({"model": {"pre_tokenizer": seq(TEKKEN_PATTERN)}}).encode()) is None
    dup_bytes = (
        b'{"pre_tokenizer":'
        + json.dumps(seq(TEKKEN_PATTERN)).encode()
        + b',"pre_tokenizer":'
        + json.dumps(seq(QWEN2_PATTERN)).encode()
        + b"}"
    )
    assert find_pre_tokenizer_scanner(dup_bytes) is None
    assert find_pre_tokenizer_scanner(json.dumps({"pre_tokenizer": seq("[a-z]+")}).encode()) is None
    assert find_pre_tokenizer_scanner(json.dumps({"pre_tokenizer": {"type": "Whitespace"}}).encode()) is None
    assert find_pre_tokenizer_scanner(b"[1, 2, 3]") is None
    assert find_pre_tokenizer_scanner(b'{"pre_tokenizer": {broken') is None

    # Escaped key falls back to None in the probe, so find_lazy_tokenizer falls back to the full build.
    tok_dir = tmp_path / "escaped_key"
    _save_synthetic_tokenizer(tok_dir)
    tj_path = tok_dir / "tokenizer.json"
    raw = tj_path.read_bytes().replace(b'"pre_tokenizer"', b'"pre\\u005ftokenizer"', 1)
    assert find_pre_tokenizer_scanner(raw) is None
    tj_path.write_bytes(raw)
    try:
        proxy = find_lazy_tokenizer(
            str(tok_dir),
            hf_loader=lambda: (_ for _ in ()).throw(AssertionError("should not load HF")),
        )
        assert isinstance(proxy, LazyFastTokenizer)
        assert proxy.native_build_scanner is None
    finally:
        bpe_encoder.abort_warm_native_bpe_build()


def test_warm_build_lifecycle_no_orphans_on_exit_abort_or_none(tmp_path: Path, monkeypatch):
    """Detached warm builds leave zero orphan processes or staging dirs after exit, abort, or None return."""
    tok_dir = tmp_path / "tok"
    _save_synthetic_tokenizer(tok_dir)

    # 1. Explicit start + abort cleans up process group and staging directory.
    abort_cache = tmp_path / "abort_cache"
    pending, eff_scanner = bpe_encoder.start_warm_native_bpe_build(
        cache_dir=abort_cache, scanner=bpe_encoder.SCANNER_TEKKEN, include_parquet=True
    )
    assert pending is not None and pending.proc is not None
    assert eff_scanner == bpe_encoder.SCANNER_TEKKEN
    pgid = pending.proc.pid
    bpe_encoder.abort_warm_native_bpe_build(pending)
    assert bpe_encoder._warm_build is None
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)
    assert not list(abort_cache.glob(".bpe_build_*"))

    # 2. find_lazy_tokenizer returning None after probing a valid pre_tokenizer aborts its warm build.
    none_dir = tmp_path / "tok_none"
    _save_synthetic_tokenizer(none_dir)
    tj_path = none_dir / "tokenizer.json"
    tj = json.loads(tj_path.read_text(encoding="utf-8"))
    tj["padding"] = {"strategy": "BatchLongest"}
    tj_path.write_text(json.dumps(tj), encoding="utf-8")
    none_xdg = tmp_path / "none_xdg"
    none_cache = none_xdg / "halo_bpe_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(none_xdg))
    started_pgids: list[int] = []
    orig_start = bpe_encoder._PendingBuild.start

    def _spy_start(self):
        orig_start(self)
        assert self.proc is not None
        started_pgids.append(self.proc.pid)

    monkeypatch.setattr(bpe_encoder._PendingBuild, "start", _spy_start)
    assert (
        find_lazy_tokenizer(
            str(none_dir),
            hf_loader=lambda: (_ for _ in ()).throw(AssertionError("should not call")),
        )
        is None
    )
    assert len(started_pgids) == 1
    assert bpe_encoder._warm_build is None
    with pytest.raises(ProcessLookupError):
        os.killpg(started_pgids[0], 0)
    assert not list(none_cache.glob(".bpe_build_*"))

    # 3. Standalone cold load_tokenizer in a subprocess that exits immediately leaves zero orphans.
    sub_xdg = tmp_path / "sub_xdg"
    sub_cache = sub_xdg / "halo_bpe_cache"
    pgid_file = tmp_path / "sub_pgid.txt"
    sub_code = (
        "from pathlib import Path\n"
        "from halo.data.bpe import encoder as bpe_encoder\n"
        "from halo.data.preprocessed import prepare_dataset_tool\n"
        "from halo.data.preprocessed.metadata import PreprocessingConfig\n"
        f"cfg = PreprocessingConfig(model_name_or_path={str(tok_dir)!r}, mode='text')\n"
        "tok = prepare_dataset_tool.load_tokenizer(cfg)\n"
        "assert tok.native_build_scanner == bpe_encoder.SCANNER_TEKKEN\n"
        "w = bpe_encoder._warm_build\n"
        "assert w is not None and w.proc is not None\n"
        f"Path({str(pgid_file)!r}).write_text(str(w.proc.pid), encoding='utf-8')\n"
    )
    env = {**os.environ, "XDG_CACHE_HOME": str(sub_xdg)}
    proc = subprocess.run([sys.executable, "-c", sub_code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    sub_pgid = int(pgid_file.read_text(encoding="utf-8").strip())
    with pytest.raises(ProcessLookupError):
        os.killpg(sub_pgid, 0)
    assert not list(sub_cache.glob(".bpe_build_*"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
