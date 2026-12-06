"""Native C++ byte-level BPE encoder for allowlisted HuggingFace fast tokenizers, compiled lazily
into a content-hashed cache with per-document NFC re-encoding and HF fallback for added tokens."""

from __future__ import annotations

import array
import contextlib
import ctypes
import fcntl
import hashlib
import json
import logging
import os
import subprocess
import tempfile
import threading
import time
import unicodedata
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

from halo.data.tokenizer_memo import tokenizer_backend_str
from halo.log import warn_once

logger = logging.getLogger(__name__)

SCANNER_QWEN2 = 0
SCANNER_O200K = 1
SCANNER_TEKKEN = 2

QWEN2_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
O200K_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
TEKKEN_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_PATTERN_TO_SCANNER_MODE: dict[str, int] = {
    QWEN2_PATTERN: SCANNER_QWEN2,
    O200K_PATTERN: SCANNER_O200K,
    TEKKEN_PATTERN: SCANNER_TEKKEN,
}

_COMPILE_FLAGS: tuple[str, ...] = ("-O3", "-std=c++17", "-shared", "-fPIC")
_MAX_SPECIAL_PROBES = 8
_INT32_MAX = 0x7FFFFFFF
_UINT32_MAX = 0xFFFFFFFF
_FALLBACK_NFC = 2
_PACK_STRATEGIES = frozenset({"bfd", "bfd_split"})
_PACKED_SCHEMA = pa.schema(
    [pa.field("input_ids", pa.list_(pa.int32())), pa.field("seq_lengths", pa.list_(pa.int32()))]
)
_PROBE_TEXTS: tuple[str, ...] = (
    "",
    "The quick brown fox jumps over the lazy dog. 12345",
    "I'm sure you'll see he's got what we've and they're doing, it'd be I'M YOU'LL HE'S WE'VE THEY'RE IT'D 's't're've'm'll'd",
    " 's ''a 'r1 'l 'a 'sa 'reabc 'ſ foo's FOO'S foo'ſ FOO'ſ foo'RE 'ſ'ſ",
    "ABcDef GHIjkl UPPER ONLY ǅTitle ǅabc AʰBC 中文ABC ABC中文",
    "A\u0301BC A\u0301B\u0301c \u0301ABC \u0301a \u0301's \u0301'ſ !!\u0301! !!\u0301/\r\n/!",
    "a1b23c 0 1 12 123 1234 12345 123456 1234567 9999999999 0.12345",
    " !? !! !?\r\n\n  !? \t!? !\n/ !\r\n//\n/! https://example.com/a/b\n/c \r\n \n \r\n\r\n   trailing   spaces   ",
    "  a   b\t\tc\n\nd\r\re   ",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥 日本語 한국어 العربية",
    "e\u0301 combining mark and \u1100\u1161 hangul jamo",
    "longword" * 20 + " " + "x" * 150,
    "def f(x):\n\treturn x * 2  # comment\n\n\n   ",
    "embedded\x00nul\x00bytes",
)

# Process-local caches: lowercase per Halo mutable-module-state convention.
_loaded_libs: dict[str, ctypes.CDLL] = {}
_encoder_cache: dict[str, Encoder] = {}
_compiler_version: str | None = None
_build_failure_warned: set[str] = set()
_warm_build: tuple[subprocess.Popen[str], Path, Path, int] | None = None


class NativeBuildError(RuntimeError):
    """Raised when compiling or loading the native BPE shared library fails."""


def _gpt2_byte_to_unicode() -> list[str]:
    """GPT-2 invertible byte-to-Unicode table mapping each byte 0..255 to a single char."""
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
    table = [""] * 256
    for byte, codepoint in zip(direct, chars, strict=True):
        table[byte] = chr(codepoint)
    return table


def _gpt2_unicode_to_latin1_table(byte_to_unicode: tuple[str, ...]) -> dict[int, int]:
    """Translation table mapping the 256 GPT-2 ByteLevel chars to Latin-1 bytes and all other 0..255 chars past 255."""
    table: dict[int, int] = {cp: 0x200 for cp in range(256)}
    for byte, ch in enumerate(byte_to_unicode):
        table[ord(ch)] = byte
    return table


_GPT2_BYTE_TO_UNICODE: tuple[str, ...] = tuple(_gpt2_byte_to_unicode())
_GPT2_TO_LATIN1_TABLE: dict[int, int] = _gpt2_unicode_to_latin1_table(_GPT2_BYTE_TO_UNICODE)


def _resolve_cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.environ.get("TMPDIR") or tempfile.gettempdir()
    return Path(base) / "halo_bpe_cache"


def _resolve_compiler_version() -> str:
    global _compiler_version
    if _compiler_version is None:
        try:
            proc = subprocess.run(
                ["g++", "--version"],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise NativeBuildError(f"g++ compiler unavailable: {exc}") from exc
        _compiler_version = proc.stdout.strip()
    return _compiler_version


def _configure_lib_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.halo_bpe_create.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.halo_bpe_create.restype = ctypes.c_void_p

    lib.halo_bpe_destroy.argtypes = [ctypes.c_void_p]
    lib.halo_bpe_destroy.restype = None

    lib.halo_bpe_encode_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.halo_bpe_encode_batch.restype = ctypes.c_int

    lib.halo_bpe_encode_arrow_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_uint64,
        ctypes.c_uint8,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.halo_bpe_encode_arrow_batch.restype = ctypes.c_int

    lib.halo_bpe_scan_debug.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.halo_bpe_scan_debug.restype = ctypes.c_int

    lib.halo_bpe_clone_state.argtypes = [ctypes.c_void_p]
    lib.halo_bpe_clone_state.restype = ctypes.c_void_p

    lib.halo_pack_bfd.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.halo_pack_bfd.restype = ctypes.c_int
    return lib


def _resolve_build_target(cache_dir: Path | None) -> tuple[Path, Path, str, list[str]]:
    src_dir = Path(__file__).resolve().parent
    src_cpp = src_dir / "bpe_encoder.cpp"
    src_hdr = src_dir / "unicode_tables.h"

    compiler_ver = _resolve_compiler_version()
    hasher = hashlib.sha256()
    hasher.update(src_cpp.read_bytes())
    hasher.update(b"\x00")
    hasher.update(src_hdr.read_bytes())
    hasher.update(b"\x00")
    hasher.update(" ".join(_COMPILE_FLAGS).encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(compiler_ver.encode("utf-8"))
    digest = hasher.hexdigest()[:24]

    target_dir = Path(os.path.abspath(cache_dir if cache_dir is not None else _resolve_cache_dir()))
    target_so = target_dir / f"bpe_encoder_{digest}.so"
    cmd_prefix = ["g++", *_COMPILE_FLAGS, "-I", str(src_dir), str(src_cpp), "-o"]
    return target_dir, target_so, digest, cmd_prefix


@contextlib.contextmanager
def warm_native_bpe_build(cache_dir: Path | None = None) -> Iterator[None]:
    """Start compiling the native BPE shared library in a child process to overlap with I/O.

    Does nothing when a warm build is already pending, the target exists, or ``g++`` cannot start. On exit, waits for
    an unconsumed child and removes its temporary file.
    """
    global _warm_build
    if _warm_build is not None:
        yield
        return
    try:
        target_dir, target_so, digest, cmd_prefix = _resolve_build_target(cache_dir)
    except (NativeBuildError, OSError) as exc:
        logger.debug("Skipping native BPE warm build: %s", exc)
        yield
        return
    if target_so.is_file():
        yield
        return

    pid = os.getpid()
    tmp_so = target_dir / f"bpe_encoder_{digest}.{pid}.warm.tmp.so"
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen([*cmd_prefix, str(tmp_so)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except OSError as exc:
        logger.debug("Skipping native BPE warm build: %s", exc)
        tmp_so.unlink(missing_ok=True)
        yield
        return

    handle = (proc, tmp_so, target_so, pid)
    _warm_build = handle
    try:
        yield
    finally:
        if _warm_build is handle and pid == os.getpid():
            _warm_build = None
            try:
                proc.communicate()
            finally:
                tmp_so.unlink(missing_ok=True)


def build_shared_library(cache_dir: Path | None = None) -> Path:
    """Compile the native BPE shared library lazily into ``cache_dir`` using a content-addressed key and file lock."""
    global _warm_build
    target_dir, target_so, digest, cmd_prefix = _resolve_build_target(cache_dir)
    if target_so.is_file():
        return target_so

    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        lock_path = target_dir / f"bpe_encoder_{digest}.lock"
        with open(lock_path, "a+b") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                if target_so.is_file():
                    return target_so
                if _warm_build is not None and _warm_build[2] == target_so and _warm_build[3] == os.getpid():
                    warm_proc, tmp_so, _, _ = _warm_build
                    _warm_build = None
                else:
                    warm_proc = None
                    tmp_so = target_dir / f"bpe_encoder_{digest}.{os.getpid()}.tmp.so"
                try:
                    t0 = time.perf_counter()
                    if warm_proc is not None:
                        stdout, stderr = warm_proc.communicate()
                        returncode = warm_proc.returncode
                    else:
                        proc = subprocess.run([*cmd_prefix, str(tmp_so)], capture_output=True, text=True)
                        stdout, stderr, returncode = proc.stdout, proc.stderr, proc.returncode
                    if returncode != 0:
                        raise NativeBuildError(
                            f"Native BPE compilation failed (exit {returncode}):\n{stderr or stdout}"
                        )
                    os.replace(tmp_so, target_so)
                    if warm_proc is not None:
                        logger.info(
                            "Compiled native BPE shared library (overlapped; waited %.2fs).",
                            time.perf_counter() - t0,
                        )
                    else:
                        logger.info("Compiled native BPE shared library in %.2fs.", time.perf_counter() - t0)
                except BaseException:
                    tmp_so.unlink(missing_ok=True)
                    raise
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    except OSError as exc:
        raise NativeBuildError(f"Native BPE build failed: {exc}") from exc
    return target_so


def load_shared_library(cache_dir: Path | None = None) -> ctypes.CDLL:
    """Build (if absent) and load the native BPE shared library for the current process."""
    so_path = build_shared_library(cache_dir=cache_dir)
    key = str(so_path)
    lib = _loaded_libs.get(key)
    if lib is None:
        try:
            lib = _configure_lib_signatures(ctypes.CDLL(key))
        except OSError as exc:
            raise NativeBuildError(f"Failed to load native BPE shared library {key}: {exc}") from exc
        _loaded_libs[key] = lib
    return lib


def _find_unsupported_pipeline_reason(cfg: dict[str, Any]) -> str | None:
    """Return an error reason if ``cfg`` falls outside the exact supported allowlist, else None."""
    if cfg.get("padding") is not None:
        return "backend padding is enabled"
    if cfg.get("truncation") is not None:
        return "backend truncation is enabled"

    normalizer = cfg.get("normalizer")
    if normalizer is not None and normalizer != {"type": "NFC"}:
        return f"unsupported normalizer {normalizer!r}"

    pre = cfg.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "Sequence":
        return f"unsupported pre_tokenizer {pre!r}"
    pretokenizers = pre.get("pretokenizers")
    if not isinstance(pretokenizers, list) or len(pretokenizers) != 2:
        return f"expected 2 pretokenizers in Sequence, got {pretokenizers!r}"

    split_cfg, byte_cfg = pretokenizers
    pattern = split_cfg.get("pattern") if isinstance(split_cfg, dict) else None
    regex_str = pattern.get("Regex") if isinstance(pattern, dict) and set(pattern) == {"Regex"} else None
    if (
        not isinstance(split_cfg, dict)
        or split_cfg.get("type") != "Split"
        or regex_str not in _PATTERN_TO_SCANNER_MODE
        or split_cfg.get("behavior") != "Isolated"
        or split_cfg.get("invert") is not False
    ):
        return f"unsupported Split pre_tokenizer {split_cfg!r}"

    if (
        not isinstance(byte_cfg, dict)
        or byte_cfg.get("type") != "ByteLevel"
        or byte_cfg.get("add_prefix_space") is not False
        or byte_cfg.get("use_regex") is not False
    ):
        return f"unsupported ByteLevel pre_tokenizer {byte_cfg!r}"

    model = cfg.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        return f"unsupported model type {model.get('type') if isinstance(model, dict) else model!r}"
    if model.get("dropout") is not None:
        return f"non-null BPE dropout {model.get('dropout')!r}"
    if model.get("byte_fallback", False) is not False:
        return "BPE byte_fallback is enabled"
    if model.get("continuing_subword_prefix") not in ("", None):
        return f"non-empty continuing_subword_prefix {model.get('continuing_subword_prefix')!r}"
    if model.get("end_of_word_suffix") not in ("", None):
        return f"non-empty end_of_word_suffix {model.get('end_of_word_suffix')!r}"
    ignore_merges = model.get("ignore_merges", False)
    if not isinstance(ignore_merges, bool):
        return f"malformed BPE ignore_merges {ignore_merges!r}"
    if model.get("unk_token") is not None:
        return f"non-null BPE unk_token {model.get('unk_token')!r}"

    vocab = model.get("vocab")
    merges = model.get("merges")
    if not isinstance(vocab, dict) or not isinstance(merges, list):
        return "missing BPE vocab or merges"

    for ch in _GPT2_BYTE_TO_UNICODE:
        if ch not in vocab:
            return f"vocab missing ByteLevel base symbol {ch!r}"

    added_tokens = cfg.get("added_tokens") or []
    if not isinstance(added_tokens, list):
        return "malformed added_tokens"
    for entry in added_tokens:
        if not isinstance(entry, dict) or not isinstance(entry.get("content"), str) or not entry["content"]:
            return f"malformed added_tokens entry {entry!r}"
    return None


def _parse_tables(
    cfg: dict[str, Any],
) -> (
    tuple[
        int,
        bool,
        bool,
        array.array,
        array.array,
        array.array,
        array.array,
        bytes,
        array.array,
        array.array,
        bytes,
        array.array,
    ]
    | str
):
    """Extract scanner config, byte IDs, BPE merge triples, ignore-merges vocab table, and added-token patterns."""
    regex_str = cfg["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
    scanner_mode = _PATTERN_TO_SCANNER_MODE[regex_str]
    has_nfc = cfg.get("normalizer") == {"type": "NFC"}

    model = cfg["model"]
    ignore_merges = bool(model.get("ignore_merges", False))
    vocab: dict[str, int] = model["vocab"]
    vocab_get = vocab.get
    byte_ids = array.array("i", (vocab[ch] for ch in _GPT2_BYTE_TO_UNICODE))

    merge_left = array.array("i")
    merge_right = array.array("i")
    merge_out = array.array("i")
    append_left = merge_left.append
    append_right = merge_right.append
    append_out = merge_out.append
    for entry in model["merges"]:
        if isinstance(entry, str):
            parts = entry.split(" ")
            if len(parts) != 2:
                return f"malformed BPE merge string {entry!r}"
            left, right = parts
        elif isinstance(entry, list) and len(entry) == 2 and type(entry[0]) is str and type(entry[1]) is str:
            left, right = entry
        else:
            return f"malformed BPE merge entry {entry!r}"
        if not left or not right:
            return f"empty BPE merge half in {entry!r}"
        lid = vocab_get(left)
        rid = vocab_get(right)
        mid = vocab_get(left + right)
        if lid is None or rid is None or mid is None:
            return f"merge ({left!r}, {right!r}) references token absent from vocab"
        append_left(lid)
        append_right(rid)
        append_out(mid)

    vocab_offsets = array.array("I", [0])
    vocab_ids = array.array("i")
    vocab_chunks: list[bytes] = []
    if ignore_merges:
        to_latin1 = _GPT2_TO_LATIN1_TABLE
        append_voff = vocab_offsets.append
        append_vid = vocab_ids.append
        append_vchunk = vocab_chunks.append
        vocab_total = 0
        for key, tok_id in vocab.items():
            # Skip empty and 1-byte entries (byte_token_ids handles 1-byte pieces directly) and non-ByteLevel keys.
            if len(key) <= 1:
                continue
            try:
                raw = key.translate(to_latin1).encode("latin-1")
            except UnicodeEncodeError:
                continue
            vocab_total += len(raw)
            if vocab_total > _UINT32_MAX:
                return "vocab byte payload exceeds uint32 offset limit"
            append_vchunk(raw)
            append_voff(vocab_total)
            append_vid(tok_id)
    vocab_data = b"".join(vocab_chunks)

    patterns: set[bytes] = set()
    for entry in cfg.get("added_tokens") or ():
        content = entry["content"]
        patterns.add(content.encode("utf-8"))
        if has_nfc and entry.get("normalized"):
            nfc_content = unicodedata.normalize("NFC", content)
            if nfc_content:
                patterns.add(nfc_content.encode("utf-8"))

    sorted_patterns = sorted(patterns)
    added_offsets = array.array("I", [0])
    chunks: list[bytes] = []
    total = 0
    for pat in sorted_patterns:
        chunks.append(pat)
        total += len(pat)
        added_offsets.append(total)
    return (
        scanner_mode,
        has_nfc,
        ignore_merges,
        byte_ids,
        merge_left,
        merge_right,
        merge_out,
        vocab_data,
        vocab_offsets,
        vocab_ids,
        b"".join(chunks),
        added_offsets,
    )


def _build_arrow_output_table(
    offsets: np.ndarray,
    values: np.ndarray,
    *,
    include_attention_mask: bool,
) -> pa.Table:
    """Build a PyArrow table of ``list<item: int32>`` (or ``large_list`` past int32) columns zero-copy."""
    offsets_arr = pa.array(offsets)
    values_arr = pa.array(values)
    list_cls = pa.ListArray if offsets.dtype == np.int32 else pa.LargeListArray
    input_ids = list_cls.from_arrays(offsets_arr, values_arr)
    if include_attention_mask:
        mask_values = pa.array(np.ones(len(values), dtype=np.int32))
        return pa.table({"input_ids": input_ids, "attention_mask": list_cls.from_arrays(offsets_arr, mask_values)})
    return pa.table({"input_ids": input_ids})


def _pack_bfd_arrays(
    lib: ctypes.CDLL,
    ids: np.ndarray,
    offsets: np.ndarray,
    *,
    seq_length: int,
    strategy: str,
    state_handle: int | None = None,
) -> pa.Table:
    """Pack token sequences described by ``(offsets, ids)`` with TRL-exact BFD into ``(input_ids, seq_lengths)``."""
    if strategy not in _PACK_STRATEGIES:
        raise ValueError(f"Native BFD packer supports only {sorted(_PACK_STRATEGIES)}, got {strategy!r}.")
    if seq_length <= 0:
        raise ValueError(f"seq_length must be positive, got {seq_length}.")
    num_rows = len(offsets) - 1
    if num_rows <= 0:
        return _PACKED_SCHEMA.empty_table()
    total_in_tokens = int(offsets[num_rows]) - int(offsets[0])
    if total_in_tokens <= 0:
        return _PACKED_SCHEMA.empty_table()

    ids = np.ascontiguousarray(ids, dtype=np.int32)
    if offsets.dtype == np.int32:
        offset_width = 4
        offsets = np.ascontiguousarray(offsets, dtype=np.int32)
    else:
        offset_width = 8
        offsets = np.ascontiguousarray(offsets, dtype=np.int64)

    split_overflow = 1 if strategy == "bfd_split" else 0
    if split_overflow:
        max_items = min(total_in_tokens, num_rows + total_in_tokens // seq_length)
        max_tokens = total_in_tokens
    else:
        max_items = num_rows
        max_tokens = min(total_in_tokens, num_rows * seq_length)

    out_ids = np.empty(max_tokens, dtype=np.int32)
    out_input_offsets = np.empty(max_items + 1, dtype=np.int64)
    out_seq_lengths = np.empty(max_items, dtype=np.int32)
    out_seq_offsets = np.empty(max_items + 1, dtype=np.int32)
    out_num_bins = ctypes.c_uint32(0)
    out_total_tokens = ctypes.c_uint64(0)
    out_total_items = ctypes.c_uint32(0)

    c_in_ids = ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if len(ids) > 0 else None
    c_in_offsets = ctypes.c_void_p(offsets.ctypes.data)
    c_out_ids = out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if max_tokens > 0 else None

    rc = lib.halo_pack_bfd(
        state_handle,
        c_in_ids,
        c_in_offsets,
        offset_width,
        num_rows,
        seq_length,
        split_overflow,
        c_out_ids,
        max_tokens,
        out_input_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        max_items,
        out_seq_lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        max_items,
        out_seq_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(out_num_bins),
        ctypes.byref(out_total_tokens),
        ctypes.byref(out_total_items),
    )
    if rc != 0:
        raise RuntimeError(f"halo_pack_bfd failed with code {rc} (invalid arguments or out of memory).")

    num_bins = out_num_bins.value
    total_tokens = out_total_tokens.value
    total_items = out_total_items.value
    if num_bins == 0:
        return _PACKED_SCHEMA.empty_table()

    in_off = out_input_offsets[: num_bins + 1]
    final_in_off = in_off.astype(np.int32) if total_tokens <= _INT32_MAX else in_off.copy()
    in_list_cls = pa.ListArray if final_in_off.dtype == np.int32 else pa.LargeListArray
    final_ids = out_ids[:total_tokens].copy() if total_tokens < len(out_ids) else out_ids
    final_seq_off = out_seq_offsets[: num_bins + 1].copy() if num_bins + 1 < len(out_seq_offsets) else out_seq_offsets
    final_seq_len = out_seq_lengths[:total_items].copy() if total_items < len(out_seq_lengths) else out_seq_lengths
    return pa.table(
        {
            "input_ids": in_list_cls.from_arrays(pa.array(final_in_off), pa.array(final_ids)),
            "seq_lengths": pa.ListArray.from_arrays(pa.array(final_seq_off), pa.array(final_seq_len)),
        }
    )


def pack_bfd_table(
    table: pa.Table, seq_length: int, strategy: str = "bfd", *, cache_dir: Path | None = None
) -> pa.Table:
    """Pack an Arrow table carrying ``input_ids`` with the native C++ TRL-exact BFD packer."""
    if strategy not in _PACK_STRATEGIES:
        raise ValueError(f"Native BFD packer supports only {sorted(_PACK_STRATEGIES)}, got {strategy!r}.")
    if seq_length <= 0:
        raise ValueError(f"seq_length must be positive, got {seq_length}.")
    if table.num_rows == 0:
        return _PACKED_SCHEMA.empty_table()
    col = table.column("input_ids").combine_chunks()
    if col.null_count > 0:
        raise ValueError("pack_bfd_table does not accept null input_ids rows.")
    if not (pa.types.is_list(col.type) or pa.types.is_large_list(col.type)):
        raise TypeError(f"pack_bfd_table requires list or large_list input_ids, got {col.type}.")
    offsets = col.offsets.to_numpy(zero_copy_only=False)
    values = col.values.to_numpy(zero_copy_only=False)
    lib = load_shared_library(cache_dir=cache_dir)
    return _pack_bfd_arrays(lib, values, offsets, seq_length=seq_length, strategy=strategy)


class Encoder:
    """Native byte-level BPE encoder with shared read-only tables, per-thread worker state, and HF fallback."""

    def __init__(
        self,
        backend_tokenizer: Any,
        lib: ctypes.CDLL,
        scanner_mode: int,
        has_nfc: bool,
        ignore_merges: bool,
        byte_ids: array.array,
        merge_left: array.array,
        merge_right: array.array,
        merge_out: array.array,
        vocab_data: bytes,
        vocab_offsets: array.array,
        vocab_ids: array.array,
        added_data: bytes,
        added_offsets: array.array,
    ) -> None:
        self._backend = backend_tokenizer
        self._lib = lib
        self._handle: int | None = None
        self._fallback_lock = threading.Lock()
        self.total_docs = 0
        self.fallback_docs = 0

        c_byte_ids = (ctypes.c_int32 * 256).from_buffer(byte_ids)
        n_merges = len(merge_left)
        c_left = (ctypes.c_int32 * n_merges).from_buffer(merge_left) if n_merges else None
        c_right = (ctypes.c_int32 * n_merges).from_buffer(merge_right) if n_merges else None
        c_out = (ctypes.c_int32 * n_merges).from_buffer(merge_out) if n_merges else None

        n_vocab = len(vocab_ids)
        c_vocab_data = ctypes.cast(ctypes.c_char_p(vocab_data), ctypes.POINTER(ctypes.c_uint8)) if vocab_data else None
        c_vocab_offsets = (ctypes.c_uint32 * len(vocab_offsets)).from_buffer(vocab_offsets) if n_vocab else None
        c_vocab_ids = (ctypes.c_int32 * n_vocab).from_buffer(vocab_ids) if n_vocab else None

        n_added = len(added_offsets) - 1
        c_added_data = ctypes.cast(ctypes.c_char_p(added_data), ctypes.POINTER(ctypes.c_uint8)) if added_data else None
        c_added_offsets = (ctypes.c_uint32 * len(added_offsets)).from_buffer(added_offsets) if n_added else None

        handle = lib.halo_bpe_create(
            scanner_mode,
            int(has_nfc),
            int(ignore_merges),
            c_byte_ids,
            n_merges,
            c_left,
            c_right,
            c_out,
            n_vocab,
            c_vocab_data,
            c_vocab_offsets,
            c_vocab_ids,
            n_added,
            c_added_data,
            c_added_offsets,
        )
        if not handle:
            raise RuntimeError("halo_bpe_create failed to initialize native BPE encoder.")
        self._handle = handle

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        """Encode ``texts`` matching ``backend_tokenizer.encode_batch_fast(texts, add_special_tokens=False)``."""
        n_docs = len(texts)
        if n_docs == 0:
            return []
        if self._handle is None:
            raise RuntimeError("Encoder has been closed.")

        ids_arr, token_offsets, fallback_flags, n_fallbacks = self._encode_native_batch(texts, check_nfc=True)
        with self._fallback_lock:
            self.total_docs += n_docs

        if len(ids_arr) > 0:
            result = [ids_arr[token_offsets[i] : token_offsets[i + 1]].tolist() for i in range(n_docs)]
        else:
            result = [[] for _ in range(n_docs)]

        if n_fallbacks > 0:
            fb_indices = [i for i, flag in enumerate(fallback_flags) if flag]
            fb_texts = [texts[i] for i in fb_indices]
            fb_reasons = [fallback_flags[i] for i in fb_indices]
            resolved = self._resolve_fallback_docs(fb_texts, fb_reasons)
            for idx, ids in zip(fb_indices, resolved, strict=True):
                result[idx] = ids.tolist()

        return result

    @contextlib.contextmanager
    def worker_state(self) -> Iterator[int]:
        """Clone per-thread mutable encoder state sharing this encoder's immutable BPE tables."""
        if self._handle is None:
            raise RuntimeError("Encoder has been closed.")
        state = self._lib.halo_bpe_clone_state(self._handle)
        if not state:
            raise RuntimeError("halo_bpe_clone_state failed to allocate per-thread BPE worker state.")
        try:
            yield state
        finally:
            self._lib.halo_bpe_destroy(state)

    def encode_arrow_batch(
        self,
        arr: pa.Array,
        *,
        truncate: bool,
        cap: int,
        add_eos: bool,
        eos_id: int | None,
        include_attention_mask: bool,
    ) -> pa.Table:
        """Encode a non-null ``string`` or ``large_string`` Arrow array directly into a ``pa.Table`` of ``input_ids``
        (and ``attention_mask`` when requested), dropping empty strings and empty post-truncation rows."""
        offsets, ids, _kept, needs_shrink = self._encode_arrow_arrays(
            arr,
            truncate=truncate,
            cap=cap,
            add_eos=add_eos,
            eos_id=eos_id,
            handle=self._handle,
        )
        if needs_shrink:
            total_tokens = int(offsets[-1])
            offsets = offsets.astype(np.int32) if total_tokens <= _INT32_MAX else offsets.copy()
            ids = ids[:total_tokens].copy() if total_tokens < len(ids) else ids
        return _build_arrow_output_table(offsets, ids, include_attention_mask=include_attention_mask)

    def encode_and_pack_arrow_block(
        self,
        arr: pa.Array,
        *,
        eos_id: int,
        seq_length: int,
        strategy: str,
        expected_kept: int | None = None,
        state_handle: int | None = None,
    ) -> pa.Table:
        """Encode a non-null Arrow string block with ``truncate=False, add_eos=True`` and pack it with C++ BFD."""
        handle = self._handle if state_handle is None else state_handle
        offsets, ids, kept, _ = self._encode_arrow_arrays(
            arr,
            truncate=False,
            cap=0,
            add_eos=True,
            eos_id=eos_id,
            handle=handle,
        )
        if expected_kept is not None and kept != expected_kept:
            raise RuntimeError(
                f"Native fused tokenize+pack block kept {kept} rows, expected {expected_kept} "
                "from the parent's kept-row mask: pack batch boundaries would diverge."
            )
        return _pack_bfd_arrays(self._lib, ids, offsets, seq_length=seq_length, strategy=strategy, state_handle=handle)

    def reset_stats(self) -> None:
        """Reset document and fallback counters."""
        with self._fallback_lock:
            self.total_docs = 0
            self.fallback_docs = 0

    def close(self) -> None:
        """Release the underlying native encoder handle."""
        if self._handle is not None:
            self._lib.halo_bpe_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def _encode_arrow_arrays(
        self,
        arr: pa.Array,
        *,
        truncate: bool,
        cap: int,
        add_eos: bool,
        eos_id: int | None,
        handle: int | None,
    ) -> tuple[np.ndarray, np.ndarray, int, bool]:
        """Encode ``arr`` into ``(offsets, ids, kept, needs_shrink)`` using ``handle``."""
        if handle is None:
            raise RuntimeError("Encoder has been closed.")
        if arr.null_count > 0:
            raise ValueError("encode_arrow_batch requires a non-null Arrow string array.")
        if not (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type)):
            raise TypeError(f"encode_arrow_batch requires a string or large_string array, got {arr.type}.")
        if truncate and cap < 0:
            raise ValueError(f"cap must be non-negative when truncate is True, got {cap}.")
        if add_eos and eos_id is None:
            raise ValueError("eos_id must be provided when add_eos is True.")

        n_docs = len(arr)
        is_large = pa.types.is_large_string(arr.type)
        offset_width = 8 if is_large else 4
        offset_dtype = np.int64 if is_large else np.int32
        arr_offset = arr.offset
        if n_docs > 0:
            _, offsets_buf, values_buf = arr.buffers()
            offsets_np = np.frombuffer(offsets_buf, dtype=offset_dtype)
            total_bytes = int(offsets_np[arr_offset + n_docs]) - int(offsets_np[arr_offset])
        else:
            offsets_buf = values_buf = None
            total_bytes = 0
        if total_bytes == 0:
            with self._fallback_lock:
                self.total_docs += n_docs
            return np.zeros(1, dtype=np.int32), np.empty(0, dtype=np.int32), 0, False

        if truncate:
            max_tokens = min(total_bytes, n_docs * cap) + (n_docs if add_eos else 0)
        else:
            max_tokens = total_bytes + (n_docs if add_eos else 0)

        out_ids = np.empty(max_tokens, dtype=np.int32)
        out_offsets = np.empty(n_docs + 1, dtype=np.int64)
        fb_orig_indices = np.empty(n_docs, dtype=np.uint32)
        fb_out_slots = np.empty(n_docs, dtype=np.uint32)
        fb_reasons = np.empty(n_docs, dtype=np.uint8)
        out_kept = ctypes.c_uint32(0)
        out_num_fallbacks = ctypes.c_uint32(0)

        c_data = (
            ctypes.cast(ctypes.c_void_p(values_buf.address), ctypes.POINTER(ctypes.c_uint8))
            if (values_buf is not None and values_buf.size > 0)
            else None
        )
        c_doc_offsets = ctypes.c_void_p(offsets_buf.address + arr_offset * offset_width)
        c_out_ids = out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if max_tokens > 0 else None

        rc = self._lib.halo_bpe_encode_arrow_batch(
            handle,
            c_data,
            c_doc_offsets,
            offset_width,
            n_docs,
            1,
            int(truncate),
            cap if truncate else 0,
            int(add_eos),
            int(eos_id) if add_eos else 0,
            c_out_ids,
            max_tokens,
            out_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.byref(out_kept),
            fb_orig_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            fb_out_slots.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            fb_reasons.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(out_num_fallbacks),
        )
        if rc != 0:
            raise RuntimeError(
                f"halo_bpe_encode_arrow_batch failed with code {rc} "
                "(native BPE encoder out of memory or invalid batch arguments)."
            )

        kept = out_kept.value
        n_fallbacks = out_num_fallbacks.value
        with self._fallback_lock:
            self.total_docs += n_docs

        if n_fallbacks == 0:
            return out_offsets[: kept + 1], out_ids, kept, True

        spliced_offsets, spliced_ids = self._splice_fallbacks(
            arr,
            out_ids,
            out_offsets,
            kept,
            fb_orig_indices[:n_fallbacks],
            fb_out_slots[:n_fallbacks],
            fb_reasons[:n_fallbacks],
            truncate=truncate,
            cap=cap,
            add_eos=add_eos,
            eos_id=eos_id,
            handle=handle,
        )
        return spliced_offsets, spliced_ids, len(spliced_offsets) - 1, False

    def _encode_native_batch(
        self, texts: list[str], *, check_nfc: bool, handle: int | None = None
    ) -> tuple[np.ndarray, array.array, bytearray, int]:
        n_docs = len(texts)
        encoded_docs = [t.encode("utf-8", "surrogatepass") for t in texts]
        doc_offsets = array.array("Q", [0]) * (n_docs + 1)
        pos = 0
        for i, raw in enumerate(encoded_docs):
            pos += len(raw)
            doc_offsets[i + 1] = pos
        joined = b"".join(encoded_docs)

        token_offsets = array.array("Q", [0]) * (n_docs + 1)
        fallback_flags = bytearray(n_docs)
        out_ids_ptr = ctypes.POINTER(ctypes.c_int32)()
        out_total_ids = ctypes.c_uint64(0)
        out_num_fallbacks = ctypes.c_uint32(0)

        c_data = ctypes.cast(ctypes.c_char_p(joined), ctypes.POINTER(ctypes.c_uint8)) if joined else None
        c_doc_offsets = (ctypes.c_uint64 * (n_docs + 1)).from_buffer(doc_offsets)
        c_tok_offsets = (ctypes.c_uint64 * (n_docs + 1)).from_buffer(token_offsets)
        c_fb_flags = (ctypes.c_uint8 * n_docs).from_buffer(fallback_flags)

        rc = self._lib.halo_bpe_encode_batch(
            self._handle if handle is None else handle,
            c_data,
            c_doc_offsets,
            n_docs,
            int(check_nfc),
            ctypes.byref(out_ids_ptr),
            ctypes.byref(out_total_ids),
            c_tok_offsets,
            c_fb_flags,
            ctypes.byref(out_num_fallbacks),
        )
        if rc != 0:
            raise RuntimeError(
                f"halo_bpe_encode_batch failed with code {rc} "
                "(native BPE encoder out of memory or invalid batch arguments)."
            )

        total_ids = out_total_ids.value
        if total_ids > 0:
            ptr_addr = ctypes.cast(out_ids_ptr, ctypes.c_void_p).value
            if ptr_addr is None:
                raise RuntimeError("halo_bpe_encode_batch returned null output buffer with non-zero tokens.")
            raw_mv = memoryview((ctypes.c_uint8 * (total_ids * 4)).from_address(ptr_addr))
            try:
                ids_arr = np.frombuffer(raw_mv, dtype=np.int32).copy()
            finally:
                raw_mv.release()
        else:
            ids_arr = np.empty(0, dtype=np.int32)
        return ids_arr, token_offsets, fallback_flags, out_num_fallbacks.value

    def _resolve_fallback_docs(
        self, fb_texts: list[str], fb_reasons: list[int] | np.ndarray, *, handle: int | None = None
    ) -> list[np.ndarray]:
        """Re-encode NFC-only fallbacks natively after Rust normalization, sending remaining docs to HF."""
        nfc_positions = [k for k, reason in enumerate(fb_reasons) if reason == _FALLBACK_NFC]
        hf_positions = [k for k, reason in enumerate(fb_reasons) if reason != _FALLBACK_NFC]

        empty = np.empty(0, dtype=np.int32)
        resolved: list[np.ndarray] = [empty] * len(fb_texts)
        if nfc_positions:
            with self._fallback_lock:
                normalize_str = self._backend.normalizer.normalize_str
                norm_texts = [normalize_str(fb_texts[k]) for k in nfc_positions]
            norm_ids, norm_offsets, norm_fb_flags, _ = self._encode_native_batch(
                norm_texts, check_nfc=False, handle=handle
            )
            for j, k in enumerate(nfc_positions):
                if norm_fb_flags[j]:
                    # Route the original raw text to HF so normalized/non-normalized added-token rules hold.
                    hf_positions.append(k)
                else:
                    resolved[k] = norm_ids[norm_offsets[j] : norm_offsets[j + 1]]

        if hf_positions:
            hf_texts = [fb_texts[k] for k in hf_positions]
            with self._fallback_lock:
                hf_encodings = self._backend.encode_batch_fast(hf_texts, add_special_tokens=False)
                self.fallback_docs += len(hf_positions)
            for k, enc in zip(hf_positions, hf_encodings, strict=True):
                resolved[k] = np.asarray(enc.ids, dtype=np.int32)

        return resolved

    def _splice_fallbacks(
        self,
        arr: pa.Array,
        native_ids: np.ndarray,
        native_offsets: np.ndarray,
        kept: int,
        fb_orig_indices: np.ndarray,
        fb_out_slots: np.ndarray,
        fb_reasons: np.ndarray,
        *,
        truncate: bool,
        cap: int,
        add_eos: bool,
        eos_id: int | None,
        handle: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        fb_texts = [arr[int(idx)].as_py() for idx in fb_orig_indices]
        resolved = self._resolve_fallback_docs(fb_texts, fb_reasons, handle=handle)

        lengths = np.diff(native_offsets[: kept + 1])
        segments: list[np.ndarray] = []
        eos_segment = np.array([eos_id], dtype=np.int32) if add_eos else None
        src_slot = 0
        for fb_slot_val, ids in zip(fb_out_slots, resolved, strict=True):
            fb_slot = int(fb_slot_val)
            span_start, span_end = int(native_offsets[src_slot]), int(native_offsets[fb_slot])
            if span_end > span_start:
                segments.append(native_ids[span_start:span_end])
            doc_ids = ids[:cap] if truncate else ids
            doc_len = len(doc_ids)
            if doc_len > 0:
                segments.append(doc_ids)
            if eos_segment is not None:
                segments.append(eos_segment)
                doc_len += 1
            lengths[fb_slot] = doc_len
            src_slot = fb_slot + 1

        tail_start, tail_end = int(native_offsets[src_slot]), int(native_offsets[kept])
        if tail_end > tail_start:
            segments.append(native_ids[tail_start:tail_end])

        lengths = lengths[lengths > 0]
        spliced_total = int(lengths.sum())
        out_dtype = np.int32 if spliced_total <= _INT32_MAX else np.int64
        spliced_offsets = np.empty(len(lengths) + 1, dtype=out_dtype)
        spliced_offsets[0] = 0
        np.cumsum(lengths, dtype=out_dtype, out=spliced_offsets[1:])
        spliced_ids = np.concatenate(segments) if segments else np.empty(0, dtype=np.int32)
        return spliced_offsets, spliced_ids


def _build_probe_texts(cfg: dict[str, Any]) -> list[str]:
    probes = list(_PROBE_TEXTS)
    added = [entry["content"] for entry in (cfg.get("added_tokens") or ()) if isinstance(entry.get("content"), str)]
    if added:
        probes.append(" text between ".join(added[:_MAX_SPECIAL_PROBES]))
        probes.append(added[0])
    return probes


def _verify_parity_probe(encoder: Encoder, backend_tokenizer: Any, probes: list[str], name: str) -> None:
    """Raise ValueError if ``encoder`` disagrees with ``backend_tokenizer.encode_batch_fast`` on any probe."""
    expected = [enc.ids for enc in backend_tokenizer.encode_batch_fast(probes, add_special_tokens=False)]
    actual = encoder.encode_batch(probes)
    for text, exp_ids, act_ids in zip(probes, expected, actual, strict=True):
        if exp_ids != act_ids:
            raise ValueError(
                f"Native BPE Encoder diverges from backend_tokenizer.encode_batch_fast ({name}) "
                f"on probe {text[:60]!r}: expected {exp_ids[:12]} (len {len(exp_ids)}), "
                f"got {act_ids[:12]} (len {len(act_ids)})."
            )
    encoder.reset_stats()


def supports_fast_batch_encode(tokenizer: Any) -> bool:
    """True when ``tokenizer`` routes plain batch calls straight to Rust ``encode_batch_fast`` without changing ids."""
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        return False
    cls = type(tokenizer)
    if cls.__call__ is not PreTrainedTokenizerBase.__call__:
        return False
    if cls._encode_plus is not PreTrainedTokenizerFast._encode_plus:
        return False
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not callable(getattr(backend, "encode_batch_fast", None)):
        return False
    return (
        backend.padding is None
        and backend.truncation is None
        and not getattr(tokenizer, "split_special_tokens", False)
        and not getattr(backend, "encode_special_tokens", False)
    )


def _resolve_tokenizer_key(tokenizer: Any) -> tuple[str, str] | None:
    """Return ``(sha256_key, serialized_json)`` for an eligible fast tokenizer, or None."""
    if not supports_fast_batch_encode(tokenizer):
        logger.debug(
            "Native BPE encoder unsupported for tokenizer: ineligible for fast batch encode (%s)",
            type(tokenizer).__name__,
        )
        return None
    backend = tokenizer.backend_tokenizer
    if not callable(getattr(backend, "to_str", None)):
        logger.debug("Native BPE encoder unsupported for tokenizer: backend_tokenizer missing to_str")
        return None
    serialized = tokenizer_backend_str(backend)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest(), serialized


def _build_verified_encoder(tokenizer: Any, serialized: str, *, cache_dir: Path | None = None) -> Encoder | None:
    cfg = json.loads(serialized)
    reason = _find_unsupported_pipeline_reason(cfg)
    if reason is not None:
        logger.debug("Native BPE encoder unsupported for tokenizer: %s", reason)
        return None

    parsed = _parse_tables(cfg)
    if isinstance(parsed, str):
        logger.debug("Native BPE encoder unsupported for tokenizer: %s", parsed)
        return None

    lib = load_shared_library(cache_dir=cache_dir)
    backend = tokenizer.backend_tokenizer
    encoder = Encoder(backend, lib, *parsed)
    probes = _build_probe_texts(cfg)
    name = getattr(tokenizer, "name_or_path", type(tokenizer).__name__)
    _verify_parity_probe(encoder, backend, probes, name)
    return encoder


def try_build(tokenizer: Any, *, cache_dir: Path | None = None) -> Encoder | None:
    """Build a verified native BPE :class:`Encoder` for ``tokenizer``, or return None if its pipeline is unsupported."""
    resolved = _resolve_tokenizer_key(tokenizer)
    if resolved is None:
        return None
    _, serialized = resolved
    return _build_verified_encoder(tokenizer, serialized, cache_dir=cache_dir)


def resolve_cached_encoder_key(tokenizer: Any, *, cache_dir: Path | None = None) -> str | None:
    """Build, probe, and cache a native BPE :class:`Encoder` for ``tokenizer``, returning its sha256 cache key or None.

    Unsupported tokenizers return None at DEBUG. A missing compiler or shared-library build/load failure logs one
    warning naming the cause and returns None so callers stay on the HF path. Parity-probe mismatches still raise.
    """
    resolved = _resolve_tokenizer_key(tokenizer)
    if resolved is None:
        return None
    key, serialized = resolved
    if key in _encoder_cache:
        return key
    t0 = time.perf_counter()
    try:
        encoder = _build_verified_encoder(tokenizer, serialized, cache_dir=cache_dir)
    except NativeBuildError as exc:
        warn_once(
            logger,
            _build_failure_warned,
            str(exc),
            "Native BPE encoder unavailable (%s); falling back to the HuggingFace tokenizer.",
            exc,
        )
        return None
    if encoder is None:
        return None
    _encoder_cache[key] = encoder
    name = getattr(tokenizer, "name_or_path", type(tokenizer).__name__)
    logger.info("Using native BPE encoder for %s (ready in %.2fs).", name, time.perf_counter() - t0)
    return key


def resolve_cached_encoder(key: str, tokenizer: Any, *, cache_dir: Path | None = None) -> Encoder | None:
    """Return the cached native BPE :class:`Encoder` for ``key``, building lazily on a miss (e.g. spawn worker)."""
    encoder = _encoder_cache.get(key)
    if encoder is not None:
        return encoder
    built_key = resolve_cached_encoder_key(tokenizer, cache_dir=cache_dir)
    if built_key is None:
        return None
    return _encoder_cache.get(built_key)
