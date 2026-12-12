"""Lazy local fast-tokenizer proxy that defers ``AutoTokenizer.from_pretrained`` off native text-mode bakes
while keeping full attribute/backend delegation on first HF access."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import transformers
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

from halo.data.bpe import encoder as bpe_encoder

_SPLIT_PATTERN_SCANNERS: dict[str, int] = {
    bpe_encoder.QWEN2_PATTERN: bpe_encoder.SCANNER_QWEN2,
    bpe_encoder.O200K_PATTERN: bpe_encoder.SCANNER_O200K,
    bpe_encoder.TEKKEN_PATTERN: bpe_encoder.SCANNER_TEKKEN,
}
_SUPPORTED_SPLIT_PATTERNS = frozenset(_SPLIT_PATTERN_SCANNERS)
_ALLOWLISTED_FAST_CLASSES = frozenset(
    {
        "PreTrainedTokenizerFast",
        "TokenizersBackend",
        "Qwen2Tokenizer",
        "Qwen2TokenizerFast",
        "GemmaTokenizer",
        "GemmaTokenizerFast",
        "GPT2TokenizerFast",
        "LlamaTokenizerFast",
    }
)
_DISALLOWED_FLAGS = ("split_special_tokens", "add_bos_token", "add_eos_token", "fix_mistral_regex", "add_prefix_space")
_ADDED_FLAGS = ("lstrip", "rstrip", "single_word", "normalized", "special")
_SIMPLE_ADDED_FLAGS = ("lstrip", "rstrip", "single_word", "normalized")
_JSON_KEY_AFTER_RE = re.compile(rb'"[ \t\r\n]*:')
_JSON_SCAN_RE = re.compile(rb'"(?:\\.|[^"\\])*"|[{}\[\]:,]')


def _extract_token_str(val: Any) -> tuple[bool, str | None]:
    if val is None or isinstance(val, str):
        return True, val
    if isinstance(val, dict) and isinstance(val.get("content"), str):
        return True, val["content"]
    return False, None


def _collect_token_refs(val: Any, out: list[str | dict[str, Any]]) -> bool:
    if val is None:
        return True
    if isinstance(val, list):
        return all(_collect_token_refs(item, out) for item in val)
    if isinstance(val, dict) and "content" not in val:
        return all(_collect_token_refs(item, out) for item in val.values())
    ok, tok = _extract_token_str(val)
    if ok and tok is not None:
        out.append(val if isinstance(val, dict) else tok)
    return ok


def _is_allowlisted_fast_class(cls_name: Any) -> bool:
    cls = (
        getattr(transformers, cls_name, None)
        if isinstance(cls_name, str) and cls_name in _ALLOWLISTED_FAST_CLASSES
        else None
    )
    return (
        isinstance(cls, type)
        and issubclass(cls, PreTrainedTokenizerFast)
        and cls.__call__ is PreTrainedTokenizerBase.__call__
        and cls._encode_plus is PreTrainedTokenizerFast._encode_plus
    )


def _has_unescaped_key_after(buf: bytes, start: int) -> bool:
    for match in _JSON_KEY_AFTER_RE.finditer(buf, start):
        pos, bs = match.start() - 1, 0
        while pos >= start and buf[pos] == 0x5C:
            bs += 1
            pos -= 1
        if (bs & 1) == 0:
            return True
    return False


def _parse_tokenizer_json_without_merges(raw_bytes: bytes) -> dict[str, Any] | None:
    """Parse ``tokenizer.json`` skipping the trailing ``model.merges`` array only when no JSON key follows it."""
    idx = raw_bytes.rfind(b'"merges"')
    if idx > 0:
        before, colon = raw_bytes[:idx].rstrip(), raw_bytes.find(b":", idx + 8)
        if (
            before.endswith(b",")
            and colon > 0
            and not raw_bytes[idx + 8 : colon].strip()
            and raw_bytes[colon + 1 :].lstrip().startswith(b"[")
            and not _has_unescaped_key_after(raw_bytes, colon + 1)
        ):
            try:
                doc = json.loads(before[:-1].decode("utf-8") + "}}")
                if (
                    isinstance(doc, dict)
                    and isinstance(doc.get("model"), dict)
                    and isinstance(doc["model"].get("vocab"), dict)
                ):
                    return doc
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return doc if isinstance(doc, dict) else None


def _resolve_pre_tokenizer_scanner(pre: Any) -> int | None:
    if not isinstance(pre, dict):
        return None
    if pre.get("type") == "Split":
        ok = (
            pre.get("pattern") == {"String": " "}
            and pre.get("behavior") == "MergedWithPrevious"
            and pre.get("invert") is False
        )
        return bpe_encoder.SCANNER_CHAR_SP if ok else None
    steps = pre.get("pretokenizers") if pre.get("type") == "Sequence" else None
    if not isinstance(steps, list) or len(steps) != 2 or not all(isinstance(s, dict) for s in steps):
        return None
    split, bl = steps
    pat = split.get("pattern")
    if (
        split.get("type") == "Split"
        and split.get("behavior") == "Isolated"
        and split.get("invert") is False
        and isinstance(pat, dict)
        and set(pat) == {"Regex"}
        and bl.get("type") == "ByteLevel"
        and bl.get("add_prefix_space") is False
        and bl.get("use_regex") is False
    ):
        return _SPLIT_PATTERN_SCANNERS.get(pat["Regex"]) if isinstance(pat["Regex"], str) else None
    return None


def find_pre_tokenizer_scanner(raw_bytes: bytes) -> int | None:
    """Probe the top-level ``pre_tokenizer`` value in ``tokenizer.json`` bytes and map it to a native scanner."""
    first = len(raw_bytes) - len(raw_bytes.lstrip(b" \t\r\n"))
    if first >= len(raw_bytes) or raw_bytes[first] != 0x7B:
        return None
    depth, state, val_start, found = 1, 0, -1, None  # state: 0=key, 1=colon, 2=value, 3=capture
    for m in _JSON_SCAN_RE.finditer(raw_bytes, first + 1):
        tok = m.group(0)
        b0 = tok[0]
        if depth == 1:
            if b0 in (0x2C, 0x7D):  # ',' or '}'
                if state == 3:
                    found = raw_bytes[val_start : m.start()]
                    if raw_bytes.find(b'"pre_tokenizer"', m.end()) == -1:
                        break
                if b0 == 0x7D:
                    break
                state = 0
                continue
            if state == 0:
                if b0 != 0x22:
                    return None
                if tok == b'"pre_tokenizer"':
                    if found is not None:
                        return None
                    state = 1
                else:
                    state = 2
                continue
            if state == 1:
                if b0 != 0x3A:
                    return None
                val_start, state = m.end(), 3
                continue
        if b0 in (0x7B, 0x5B):
            depth += 1
        elif b0 in (0x7D, 0x5D):
            depth -= 1
            if depth < 1:
                return None
    if found is None:
        return None
    try:
        val = json.loads(found.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return _resolve_pre_tokenizer_scanner(val)


def _is_native_bpe_pipeline(doc: dict[str, Any], added_list: list[dict[str, Any]]) -> bool:
    """Mirror ``bpe_tables.cpp`` eligibility so unsupported tokenizers fall back eagerly to ``AutoTokenizer``."""
    model, pre, norm = doc.get("model"), doc.get("pre_tokenizer"), doc.get("normalizer")
    if (
        not isinstance(model, dict)
        or model.get("type") != "BPE"
        or model.get("dropout") is not None
        or model.get("continuing_subword_prefix") not in (None, "")
        or model.get("end_of_word_suffix") not in (None, "")
    ):
        return False
    scanner = _resolve_pre_tokenizer_scanner(pre)
    if scanner is None:
        return False
    if scanner == bpe_encoder.SCANNER_CHAR_SP:
        return (
            norm == {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"}
            and model.get("byte_fallback") is True
            and not model.get("ignore_merges", False)
            and all(entry.get("normalized") is False for entry in added_list)
        )
    return norm in (None, {"type": "NFC"}) and not model.get("byte_fallback", False) and model.get("unk_token") is None


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _added_entries_match_config(
    tc: dict[str, Any],
    special_map: dict[str, Any],
    vocab: dict[str, Any],
    added_by_content: dict[str, dict[str, Any]],
    overrides: tuple[str | None, ...],
) -> bool:
    decoder_map = tc.get("added_tokens_decoder")
    if decoder_map is not None:
        if not isinstance(decoder_map, dict):
            return False
        for id_str, entry in decoder_map.items():
            if not isinstance(entry, dict) or not isinstance(entry.get("content"), str) or not id_str.isdigit():
                return False
            je = added_by_content.get(entry["content"])
            if (
                je is None
                or je.get("id") != int(id_str)
                or any(bool(entry.get(k, False)) != bool(je.get(k, False)) for k in _ADDED_FLAGS)
            ):
                return False
    referenced: list[str | dict[str, Any]] = []
    for src in (
        tc.get("extra_special_tokens"),
        tc.get("additional_special_tokens"),
        special_map,
        *(tc.get(k) for k in ("eos_token", "pad_token", "bos_token", "unk_token")),
        *overrides,
    ):
        if not _collect_token_refs(src, referenced):
            return False
    for ref in referenced:
        if isinstance(ref, dict):
            je = added_by_content.get(ref["content"])
            if je is None or any(k in ref and bool(ref[k]) != bool(je.get(k, False)) for k in _ADDED_FLAGS):
                return False
        elif ref not in vocab and ref not in added_by_content:
            return False
    return True


class LazyFastTokenizer:
    """Lightweight proxy for an unmodified local fast tokenizer; loads ``AutoTokenizer`` once on first HF access."""

    def __init__(
        self, json_bytes: bytes, identity_digest: str, hf_loader: Callable[[], PreTrainedTokenizerBase], **fields: Any
    ) -> None:
        self.native_build_scanner: int | None = None
        self.__dict__.update(fields)
        self.split_special_tokens = False
        self._json_bytes = json_bytes
        self._encoder_key = f"lazy:{identity_digest}"
        self._content_sig = identity_digest[:16]
        self._hf_loader = hf_loader
        self._lock = threading.Lock()
        self._hf: PreTrainedTokenizerBase | None = None

    def __len__(self) -> int:
        return len(self._hf) if self._hf is not None else self._length

    def fast_content_sig(self) -> str:
        """Content fingerprint derived from ``tokenizer.json`` bytes and overrides without loading ``AutoTokenizer``."""
        return self._content_sig

    def native_json_key_and_bytes(self) -> tuple[str, bytes]:
        """Return ``(key, tokenizer_json_bytes)`` for the native C++ BPE builder."""
        return self._encoder_key, self._json_bytes

    @property
    def is_hf_loaded(self) -> bool:
        return self._hf is not None

    @property
    def backend_tokenizer(self) -> Any:
        return self._ensure_hf().backend_tokenizer

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._ensure_hf()(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        # Processor probes (``getattr(tok, "tokenizer", ...)``) and dunders must not trigger lazy HF loading.
        if name == "tokenizer" or (name.startswith("__") and name.endswith("__")):
            raise AttributeError(name)
        return getattr(self._ensure_hf(), name)

    def _ensure_hf(self) -> PreTrainedTokenizerBase:
        if self._hf is not None:
            return self._hf
        with self._lock:
            if self._hf is None:
                self._hf = self._hf_loader()
            return self._hf


def find_lazy_tokenizer(
    model_name_or_path: str,
    *,
    eos_token: str | None = None,
    pad_token: str | None = None,
    bos_token: str | None = None,
    chat_template: str | None = None,
    trust_remote_code: bool = False,
    hf_loader: Callable[[], PreTrainedTokenizerBase],
) -> LazyFastTokenizer | None:
    """Return a :class:`LazyFastTokenizer` when local files prove equivalence with unmodified ``AutoTokenizer``,
    else ``None`` so the caller runs ``AutoTokenizer.from_pretrained`` eagerly."""
    if trust_remote_code or chat_template is not None or not os.path.isdir(model_name_or_path):
        return None
    base = Path(model_name_or_path)
    tok_json_path, tok_cfg_path = base / "tokenizer.json", base / "tokenizer_config.json"
    if not (tok_json_path.is_file() and tok_cfg_path.is_file()):
        return None
    tc = _read_json_dict(tok_cfg_path)
    if (
        tc is None
        or tc.get("auto_map")
        or not _is_allowlisted_fast_class(tc.get("tokenizer_class"))
        or any(bool(tc.get(flag, False)) for flag in _DISALLOWED_FLAGS)
    ):
        return None
    special_map: dict[str, Any] = {}
    if (base / "special_tokens_map.json").is_file():
        loaded_map = _read_json_dict(base / "special_tokens_map.json")
        if loaded_map is None:
            return None
        special_map = loaded_map
    try:
        raw_bytes = tok_json_path.read_bytes()
    except OSError:
        return None
    probed_scanner = find_pre_tokenizer_scanner(raw_bytes)
    owned_build, build_scanner = (
        bpe_encoder.start_warm_native_bpe_build(scanner=probed_scanner, include_parquet=True)
        if probed_scanner is not None
        else (None, None)
    )
    ok = False
    try:
        doc = _parse_tokenizer_json_without_merges(raw_bytes)
        if doc is None or doc.get("padding") is not None or doc.get("truncation") is not None:
            return None
        vocab = doc.get("model", {}).get("vocab") if isinstance(doc.get("model"), dict) else None
        added_raw = doc.get("added_tokens") or []
        if (
            not isinstance(vocab, dict)
            or not isinstance(added_raw, list)
            or not _is_native_bpe_pipeline(doc, added_raw)
        ):
            return None
        if build_scanner is not None and build_scanner != _resolve_pre_tokenizer_scanner(doc.get("pre_tokenizer")):
            return None

        added_by_content: dict[str, dict[str, Any]] = {}
        extra_added = 0
        for entry in added_raw:
            if not isinstance(entry, dict):
                return None
            content, tid = entry.get("content"), entry.get("id")
            if (
                not isinstance(content, str)
                or not content
                or not isinstance(tid, int)
                or isinstance(tid, bool)
                or tid < 0
                or content in added_by_content
                or (content in vocab and vocab[content] != tid)
            ):
                return None
            extra_added += content not in vocab
            added_by_content[content] = entry
        if not _added_entries_match_config(
            tc, special_map, vocab, added_by_content, (eos_token, pad_token, bos_token)
        ):
            return None

        specials: dict[str, str | None] = {}
        for key, override in (("eos_token", eos_token), ("pad_token", pad_token), ("bos_token", bos_token)):
            if override:
                specials[key] = override
                continue
            ok_tc, tok_tc = _extract_token_str(tc.get(key))
            ok_sm, tok_sm = _extract_token_str(special_map.get(key))
            if not (ok_tc and ok_sm):
                return None
            specials[key] = tok_tc if tok_tc is not None else tok_sm
        resolved_eos, resolved_bos = specials["eos_token"], specials["bos_token"]
        resolved_pad = specials["pad_token"] or resolved_eos

        def _lookup_id(tok: str | None) -> int | None:
            if tok is None:
                return None
            tid = added_by_content[tok]["id"] if tok in added_by_content else vocab[tok]
            return int(tid) if isinstance(tid, int) and not isinstance(tid, bool) else None

        eos_id, pad_id, bos_id = _lookup_id(resolved_eos), _lookup_id(resolved_pad), _lookup_id(resolved_bos)
        if any(
            tok is not None and tid is None
            for tok, tid in ((resolved_eos, eos_id), (resolved_pad, pad_id), (resolved_bos, bos_id))
        ):
            return None

        resolved_template = tc.get("chat_template")
        if resolved_template is None and (base / "chat_template.jinja").is_file():
            try:
                resolved_template = (base / "chat_template.jinja").read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                return None

        padding_side, truncation_side = tc.get("padding_side") or "right", tc.get("truncation_side") or "right"
        is_simple_byte = (
            isinstance(doc.get("pre_tokenizer"), dict)
            and doc["pre_tokenizer"].get("type") == "Sequence"
            and doc.get("normalizer") is None
            and not any(bool(entry.get("lstrip", False)) for entry in added_raw)
        )
        simple_specials = frozenset(
            tok
            for tok in (resolved_eos, resolved_pad, resolved_bos)
            if tok is not None
            and is_simple_byte
            and (entry := added_by_content.get(tok)) is not None
            and not any(bool(entry.get(k, False)) for k in _SIMPLE_ADDED_FLAGS)
        )
        h = hashlib.sha256(b"lazy-v1\0")
        h.update(
            json.dumps(
                [
                    resolved_eos,
                    eos_id,
                    resolved_pad,
                    pad_id,
                    resolved_bos,
                    bos_id,
                    padding_side,
                    truncation_side,
                    resolved_template,
                ],
                separators=(",", ":"),
            ).encode("utf-8")
        )
        h.update(b"\0")
        h.update(raw_bytes)
        if probed_scanner is None:
            bpe_encoder.start_warm_native_bpe_build(scanner=None, include_parquet=True)
        ok = True
        return LazyFastTokenizer(
            raw_bytes,
            h.hexdigest(),
            hf_loader,
            name_or_path=model_name_or_path,
            vocab_size=len(vocab),
            _length=len(vocab) + extra_added,
            eos_token=resolved_eos,
            eos_token_id=eos_id,
            pad_token=resolved_pad,
            pad_token_id=pad_id,
            bos_token=resolved_bos,
            bos_token_id=bos_id,
            padding_side=padding_side,
            truncation_side=truncation_side,
            chat_template=resolved_template,
            simple_special_tokens=simple_specials,
            native_build_scanner=build_scanner,
        )
    finally:
        if not ok and owned_build is not None:
            bpe_encoder.abort_warm_native_bpe_build(owned_build)
