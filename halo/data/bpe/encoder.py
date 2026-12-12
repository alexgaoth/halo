"""Native C++ BPE encoder for allowlisted HuggingFace fast tokenizers (byte-level and char-BPE), compiled
lazily into a content-hashed cache with per-document NFC re-encoding and HF fallback for added tokens."""

from __future__ import annotations

import array
import atexit
import contextlib
import ctypes
import fcntl
import hashlib
import logging
import os
import shlex
import shutil
import signal
import struct
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from tokenizers import normalizers as hf_normalizers
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

from halo.data.tokenizer_memo import tokenizer_backend_utf8_and_sha256
from halo.log import warn_once

logger = logging.getLogger(__name__)

SCANNER_QWEN2 = 0
SCANNER_O200K = 1
SCANNER_TEKKEN = 2
SCANNER_CHAR_SP = 3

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

# Exact Rust NFC normalizer matching ``tokenizers`` without materializing a lazy ``AutoTokenizer``.
_NFC_NORMALIZER = hf_normalizers.NFC()
_SELF_PROBE_TEXTS: tuple[str, ...] = ("Hello, world! 12345", "a\tb\n  c", "caf\u00e9 \u65e5\u672c\u8a9e \U0001f680")

_BASE_COMPILE_FLAGS: tuple[str, ...] = (
    "-std=c++17",
    "-fPIC",
    "-fvisibility=hidden",
    "-fno-exceptions",
    "-fno-rtti",
    "-fno-asynchronous-unwind-tables",
    "-pipe",
)
_LINK_FLAGS: tuple[str, ...] = ("-shared",)
_BUILD_SCRIPT_TEMPLATE = (
    "rc=0\n"
    "{parquet_launch}"
    "{compile_lines}\n"
    "for pid in {pid_vars}; do\n"
    '  wait "$pid" || rc=$?\n'
    "done\n"
    'if [ "$rc" -eq 0 ]; then\n'
    "  {link_cmd} >{link_log} 2>&1 && mv {tmp_so} {out_so} || rc=$?\n"
    "fi\n"
    "{parquet_wait}"
    'exit "$rc"\n'
)
_PARQUET_STEP_TEMPLATE = (
    "{pq_compile_cmd} >{pq_log} 2>&1 && {pq_link_cmd} >{pq_link_log} 2>&1 && mv {pq_tmp} {pq_out}"
    ' || {{ pq_rc=$?; : >{pq_fail}; exit "$pq_rc"; }}'
)
_ABORT_WAIT_TIMEOUT_S = 2.0
_PGID_POLL_INTERVAL_S = 0.01
_PARQUET_POLL_INTERVAL_S = 0.002
_HEADERS: tuple[str, ...] = (
    "bpe_internal.h",
    "bpe_json_internal.h",
    "bpe_o200k_internal.h",
    "unicode_tables.h",
)
_PARQUET_TRANSLATION_UNIT: tuple[str, tuple[str, ...]] = ("bpe_parquet.cpp", ("-O1", *_BASE_COMPILE_FLAGS))
_TRANSLATION_UNITS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("bpe_char.cpp", ("-O3", *_BASE_COMPILE_FLAGS)),
    ("bpe_encoder.cpp", ("-O3", *_BASE_COMPILE_FLAGS)),
    ("bpe_scanner_o200k.cpp", ("-O3", *_BASE_COMPILE_FLAGS)),
    ("bpe_json_builder.cpp", ("-O1", *_BASE_COMPILE_FLAGS)),
    ("bpe_pack_bfd.cpp", ("-O3", *_BASE_COMPILE_FLAGS)),
    ("bpe_scanner_tekken.cpp", ("-O3", *_BASE_COMPILE_FLAGS)),
    ("bpe_scanner_qwen2.cpp", ("-O3", *_BASE_COMPILE_FLAGS)),
    ("bpe_tables.cpp", ("-O0", *_BASE_COMPILE_FLAGS)),
    ("bpe_batch.cpp", ("-O3", *_BASE_COMPILE_FLAGS)),
)
_SCANNER_SPECS: dict[int, tuple[str, str, str]] = {
    SCANNER_QWEN2: ("qwen2", "bpe_scanner_qwen2.cpp", "-DHALO_SCANNER_QWEN2"),
    SCANNER_O200K: ("o200k", "bpe_scanner_o200k.cpp", "-DHALO_SCANNER_O200K"),
    SCANNER_TEKKEN: ("tekken", "bpe_scanner_tekken.cpp", "-DHALO_SCANNER_TEKKEN"),
    SCANNER_CHAR_SP: ("char_sp", "bpe_char.cpp", "-DHALO_SCANNER_CHAR_SP"),
}
_ALL_SCANNER_SRCS: frozenset[str] = frozenset(spec[1] for spec in _SCANNER_SPECS.values())
_ERR_BUF_LEN = 512
_INT32_MAX = 0x7FFFFFFF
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
    "> </",
    ">\u2581</",
    "\u2581 ",
    " \u2581",
    "     ",
    "a> </b",
    "> </ literal \u2581 <0x41> <0x00> \x0c",
    "astral in-vocab \U0001f602\U0001f525 and byte-fallback \U0001f63e\U00010fff",
)

# Process-local caches: lowercase per Halo mutable-module-state convention.
_loaded_libs: dict[str, ctypes.CDLL] = {}
_encoder_cache: dict[str, Encoder] = {}
_compiler_version: str | None = None
_link_cmd: tuple[str, ...] | None = None
_build_failure_warned: set[str] = set()
_warm_build: _PendingBuild | None = None
_warm_lock = threading.Lock()


class NativeBuildError(RuntimeError):
    """Raised when compiling or loading the native BPE shared library fails."""


def _resolve_link_cmd() -> tuple[str, ...]:
    global _link_cmd
    if _link_cmd is None:
        linker = "gcc" if shutil.which("gcc") is not None else "g++"
        flags = list(_LINK_FLAGS)
        if linker == "g++":
            flags.append("-nostdlib++")
        if shutil.which("ld.gold") is not None:
            flags.append("-fuse-ld=gold")
        _link_cmd = (linker, *flags)
    return _link_cmd


def _select_translation_units(scanner: int | None) -> tuple[tuple[str, tuple[str, ...]], ...]:
    if scanner is None:
        return _TRANSLATION_UNITS
    spec = _SCANNER_SPECS.get(scanner)
    if spec is None:
        raise ValueError(f"Unknown native BPE scanner mode: {scanner!r}.")
    _, keep_src, macro_flag = spec
    return tuple(
        (src_name, (*flags, macro_flag))
        for src_name, flags in _TRANSLATION_UNITS
        if src_name not in _ALL_SCANNER_SRCS or src_name == keep_src
    )


class _PendingBuild:
    """Parallel per-TU compile and link running under one session-isolated ``/bin/sh`` process group."""

    def __init__(
        self,
        src_dir: Path,
        target_dir: Path,
        target_so: Path | None,
        digest: str,
        *,
        scanner: int | None = None,
        parquet_so: Path | None = None,
        detached: bool = False,
    ) -> None:
        self.src_dir, self.target_dir, self.target_so, self.digest = src_dir, target_dir, target_so, digest
        self.scanner, self.parquet_so, self.detached, self.pid = scanner, parquet_so, detached, os.getpid()
        self.stage_dir: Path | None = None
        self.out_so: Path | None = None
        self.out_parquet_so: Path | None = None
        self._parquet_fail_marker: Path | None = None
        self._parquet_consumed = False
        self.proc: subprocess.Popen[bytes] | None = None
        self._pgid: int | None = None
        self._log_paths: list[Path] = []
        self._parquet_log_paths: list[Path] = []

    def start(self) -> None:
        """Create a unique staging dir, write ``build.sh``, and launch ``/bin/sh`` in its own session."""
        self.target_dir.mkdir(parents=True, exist_ok=True)
        stage_dir = Path(tempfile.mkdtemp(prefix=f".bpe_build_{self.digest}_{self.pid}_", dir=self.target_dir))
        self.stage_dir = stage_dir
        self.out_so = stage_dir / "bpe_encoder.so" if self.target_so is not None else None
        self.out_parquet_so = stage_dir / "bpe_parquet.so" if self.parquet_so is not None else None
        self._parquet_fail_marker = stage_dir / "bpe_parquet.failed" if self.parquet_so is not None else None
        try:
            script_path = self._write_build_script(stage_dir, self.out_so)
            try:
                self.proc = subprocess.Popen(
                    ["/bin/sh", str(script_path)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            except OSError as exc:
                raise NativeBuildError(f"Native BPE build failed to start: {exc}") from exc
            self._pgid = self.proc.pid
        except BaseException:
            self.cleanup()
            raise

    def wait(self) -> None:
        """Block until the compile-and-link runner process exits."""
        if self.proc is not None:
            self.proc.wait()

    def wait_parquet(self) -> Path:
        """Wait for the Parquet ``.so`` produced in this build wave, raising immediately on failure."""
        if self.proc is None or self.out_parquet_so is None:
            raise NativeBuildError("Native Parquet build was not started.")
        while not self.out_parquet_so.is_file():
            rc = self.proc.poll()
            if (self._parquet_fail_marker is not None and self._parquet_fail_marker.is_file()) or rc is not None:
                if self.out_parquet_so.is_file():
                    break
                details = self._read_logs(self._parquet_log_paths or self._log_paths)
                raise NativeBuildError(f"Native Parquet build failed:\n{details}")
            time.sleep(_PARQUET_POLL_INTERVAL_S)
        self._parquet_consumed = True
        return self.out_parquet_so

    def finish(self) -> Path:
        """Wait for completion and return the staged ``.so`` path, or raise :class:`NativeBuildError`."""
        if self.proc is None:
            raise NativeBuildError("Native BPE build was not started.")
        rc = self.proc.wait()
        if rc != 0:
            details = self._read_logs(self._log_paths)
            raise NativeBuildError(f"Native BPE build failed (exit {rc}):\n{details}")
        if self.out_so is None or not self.out_so.is_file():
            raise NativeBuildError("Native BPE compilation produced no shared library.")
        return self.out_so

    def abort(self) -> None:
        """Terminate the build process group, reap the runner, and remove the staging directory."""
        proc = self.proc
        pgid = self._pgid
        self._pgid = None
        if proc is not None and pgid is not None:
            if proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(pgid, signal.SIGTERM)
                try:
                    proc.wait(timeout=_ABORT_WAIT_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(pgid, signal.SIGKILL)
                    proc.wait()
            self._drain_process_group(pgid)
        self.cleanup()

    def cleanup(self) -> None:
        """Delete the staging directory and all intermediate files."""
        if self.stage_dir is not None:
            shutil.rmtree(self.stage_dir, ignore_errors=True)

    def _write_build_script(self, stage_dir: Path, out_so: Path | None) -> Path:
        self._log_paths, self._parquet_log_paths = [], []
        link_base = _resolve_link_cmd()
        parquet_launch, parquet_wait = "", ""
        if self.out_parquet_so is not None and self._parquet_fail_marker is not None:
            pq_src_name, pq_flags = _PARQUET_TRANSLATION_UNIT
            pq_src = self.src_dir / pq_src_name
            pq_obj, pq_log, pq_link_log = (stage_dir / f"{pq_src.stem}{s}" for s in (".o", ".log", "_link.log"))
            pq_tmp = stage_dir / f"{self.out_parquet_so.name}.tmp"
            self._parquet_log_paths.extend((pq_log, pq_link_log))
            pq_step = _PARQUET_STEP_TEMPLATE.format(
                pq_compile_cmd=shlex.join(
                    ("g++", *pq_flags, "-I", str(self.src_dir), "-c", str(pq_src), "-o", str(pq_obj))
                ),
                pq_log=shlex.quote(str(pq_log)),
                pq_link_cmd=shlex.join((*link_base, str(pq_obj), "-o", str(pq_tmp))),
                pq_link_log=shlex.quote(str(pq_link_log)),
                pq_tmp=shlex.quote(str(pq_tmp)),
                pq_out=shlex.quote(str(self.out_parquet_so)),
                pq_fail=shlex.quote(str(self._parquet_fail_marker)),
            )
            if out_so is None:
                (script_path := stage_dir / "build.sh").write_text(f"{pq_step}\n", encoding="utf-8")
                return script_path
            parquet_launch, parquet_wait = f"({pq_step}) &\nppq=$!\n", 'wait "$ppq" || true\n'

        assert out_so is not None
        compile_lines: list[str] = []
        pid_vars: list[str] = []
        obj_paths: list[Path] = []
        for idx, (src_name, flags) in enumerate(_select_translation_units(self.scanner)):
            src_path = self.src_dir / src_name
            obj_path = stage_dir / f"{src_path.stem}.o"
            log_path = stage_dir / f"{src_path.stem}.log"
            cmd = ["g++", *flags, "-I", str(self.src_dir), "-c", str(src_path), "-o", str(obj_path)]
            quoted_cmd = " ".join(shlex.quote(arg) for arg in cmd)
            quoted_log = shlex.quote(str(log_path))
            compile_lines.append(f"{quoted_cmd} >{quoted_log} 2>&1 &\np{idx}=$!")
            pid_vars.append(f'"$p{idx}"')
            obj_paths.append(obj_path)
            self._log_paths.append(log_path)

        link_log = stage_dir / "link.log"
        self._log_paths.append(link_log)
        tmp_so = stage_dir / f"{out_so.name}.tmp"
        link_cmd = [*link_base, *(str(p) for p in obj_paths), "-o", str(tmp_so)]
        script_body = _BUILD_SCRIPT_TEMPLATE.format(
            parquet_launch=parquet_launch,
            compile_lines="\n".join(compile_lines),
            pid_vars=" ".join(pid_vars),
            link_cmd=" ".join(shlex.quote(arg) for arg in link_cmd),
            link_log=shlex.quote(str(link_log)),
            tmp_so=shlex.quote(str(tmp_so)),
            out_so=shlex.quote(str(out_so)),
            parquet_wait=parquet_wait,
        )
        script_path = stage_dir / "build.sh"
        script_path.write_text(script_body, encoding="utf-8")
        return script_path

    @staticmethod
    def _read_logs(log_paths: list[Path]) -> str:
        chunks: list[str] = []
        for log_path in log_paths:
            with contextlib.suppress(OSError):
                output = log_path.read_text(encoding="utf-8", errors="replace").strip()
                if output:
                    chunks.append(f"[{log_path.name}]\n{output}")
        return "\n".join(chunks) if chunks else "(no compiler or linker output captured)"

    @staticmethod
    def _drain_process_group(pgid: int) -> None:
        try:
            os.killpg(pgid, 0)
        except (ProcessLookupError, PermissionError):
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGTERM)
        deadline = time.monotonic() + _ABORT_WAIT_TIMEOUT_S
        while time.monotonic() < deadline:
            try:
                os.killpg(pgid, 0)
            except (ProcessLookupError, PermissionError):
                return
            time.sleep(_PGID_POLL_INTERVAL_S)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGKILL)
        kill_deadline = time.monotonic() + _ABORT_WAIT_TIMEOUT_S
        while time.monotonic() < kill_deadline:
            try:
                os.killpg(pgid, 0)
            except (ProcessLookupError, PermissionError):
                return
            time.sleep(_PGID_POLL_INTERVAL_S)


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
    lib.halo_bpe_create_from_json.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_char_p,
        ctypes.c_uint32,
    ]
    lib.halo_bpe_create_from_json.restype = ctypes.c_void_p

    lib.halo_bpe_destroy.argtypes = [ctypes.c_void_p]
    lib.halo_bpe_destroy.restype = None

    lib.halo_bpe_free.argtypes = [ctypes.c_void_p]
    lib.halo_bpe_free.restype = None

    lib.halo_bpe_add_added_patterns.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.halo_bpe_add_added_patterns.restype = ctypes.c_int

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

    lib.halo_bpe_char_sp_split_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.halo_bpe_char_sp_split_info.restype = ctypes.c_int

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


def _configure_parquet_lib_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.halo_parquet_scan_column.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint8,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.halo_parquet_scan_column.restype = ctypes.c_int

    lib.halo_parquet_decode_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.halo_parquet_decode_batch.restype = ctypes.c_int

    lib.halo_parquet_free.argtypes = [ctypes.c_void_p]
    lib.halo_parquet_free.restype = None
    return lib


def _resolve_build_target(
    cache_dir: Path | None, scanner: int | None = None, *, parquet: bool = False
) -> tuple[Path, Path, str, Path]:
    src_dir = Path(__file__).resolve().parent
    tus = (_PARQUET_TRANSLATION_UNIT,) if parquet else _select_translation_units(scanner)
    headers = () if parquet else _HEADERS
    tag = "parquet" if parquet else (_SCANNER_SPECS[scanner][0] if scanner is not None else "all")
    hasher = hashlib.sha256(tag.encode("utf-8") + b"\x00")
    for name in sorted({*headers, *(s for s, _ in tus)}):
        hasher.update(name.encode("utf-8") + b"\x00" + (src_dir / name).read_bytes() + b"\x00")
    for src_name, flags in sorted(tus):
        hasher.update(f"{src_name}\x00{' '.join(flags)}\x00".encode())
    tpl = _PARQUET_STEP_TEMPLATE if parquet else _BUILD_SCRIPT_TEMPLATE
    hasher.update(f"{tpl}\x00{' '.join(_resolve_link_cmd())}\x00{_resolve_compiler_version()}".encode())
    digest = hasher.hexdigest()[:24]
    target_dir = Path(os.path.abspath(cache_dir if cache_dir is not None else _resolve_cache_dir()))
    if parquet:
        so_name = f"bpe_parquet_{digest}.so"
    elif scanner is not None:
        so_name = f"bpe_encoder_{tag}_{digest}.so"
    else:
        so_name = f"bpe_encoder_{digest}.so"
    return target_dir, target_dir / so_name, digest, src_dir


def abort_warm_native_bpe_build(pending: _PendingBuild | None = None) -> None:
    """Abort ``pending`` (or any active warm build in this PID) and clean up its process group and staging dir."""
    global _warm_build
    with _warm_lock:
        if _warm_build is None or _warm_build.pid != os.getpid():
            return
        if pending is not None and _warm_build is not pending:
            return
        target, _warm_build = _warm_build, None
    target.abort()


atexit.register(abort_warm_native_bpe_build)


def start_warm_native_bpe_build(
    cache_dir: Path | None = None, *, scanner: int | None = None, include_parquet: bool = True, detached: bool = True
) -> tuple[_PendingBuild | None, int | None]:
    """Start a warm native build (drained on exit when detached) and return ``(owned_build, effective_scanner)``."""
    global _warm_build
    try:
        target_dir, target_so, digest, src_dir = _resolve_build_target(cache_dir, scanner=scanner)
        pq_so, pq_digest = _resolve_build_target(cache_dir, parquet=True)[1:3] if include_parquet else (None, None)
    except (NativeBuildError, OSError) as exc:
        logger.debug("Skipping native BPE warm build: %s", exc)
        return None, scanner
    need_bpe, need_pq = not target_so.is_file(), pq_so is not None and not pq_so.is_file()
    stale: _PendingBuild | None = None
    with _warm_lock:
        cur = _warm_build
        if cur is not None and cur.pid == os.getpid():
            pq_covered = not need_pq or cur.parquet_so == pq_so
            same_target = cur.target_so == target_so and pq_covered
            same_dir_any_scanner = not detached and scanner is None and cur.target_dir == target_dir and pq_covered
            if same_target or same_dir_any_scanner or not cur.detached:
                return None, cur.scanner
            stale, _warm_build = cur, None
    if stale is not None:
        stale.abort()
    if not need_bpe and not need_pq:
        return None, scanner
    pending = _PendingBuild(
        src_dir,
        target_dir,
        target_so if need_bpe else None,
        digest if need_bpe else (pq_digest or digest),
        scanner=scanner,
        parquet_so=pq_so if need_pq else None,
        detached=detached,
    )
    try:
        pending.start()
    except (NativeBuildError, OSError) as exc:
        logger.debug("Skipping native BPE warm build: %s", exc)
        return None, scanner
    with _warm_lock:
        if _warm_build is None or _warm_build.pid != os.getpid():
            _warm_build = pending
            return pending, scanner
        existing_scanner = _warm_build.scanner
    pending.abort()
    return None, existing_scanner


@contextlib.contextmanager
def warm_native_bpe_build(
    cache_dir: Path | None = None,
    *,
    scanner: int | None = None,
    include_parquet: bool = False,
    keep_after_parquet: bool = False,
) -> Iterator[None]:
    """Start compiling the native BPE (and optionally Parquet) library in parallel child processes to overlap with I/O."""
    pending, _ = start_warm_native_bpe_build(
        cache_dir=cache_dir, scanner=scanner, include_parquet=include_parquet, detached=False
    )
    if pending is None:
        yield
        return
    try:
        yield
    except BaseException:
        abort_warm_native_bpe_build(pending)
        raise
    else:
        if keep_after_parquet and pending._parquet_consumed and pending.target_so is not None:
            with _warm_lock:
                if _warm_build is pending and pending.pid == os.getpid():
                    pending.detached = True
                    return
        abort_warm_native_bpe_build(pending)


def _detach_matching_warm_build(target_so: Path) -> _PendingBuild | None:
    global _warm_build
    with _warm_lock:
        if _warm_build is not None and _warm_build.target_so == target_so and _warm_build.pid == os.getpid():
            pending, _warm_build = _warm_build, None
            return pending
    return None


def _load_cached_cdll(so_path: Path, configure: Callable[[ctypes.CDLL], ctypes.CDLL], label: str) -> ctypes.CDLL:
    key = str(so_path)
    lib = _loaded_libs.get(key)
    if lib is None:
        try:
            lib = configure(ctypes.CDLL(key))
        except OSError as exc:
            raise NativeBuildError(f"Failed to load native {label} shared library {key}: {exc}") from exc
        _loaded_libs[key] = lib
    return lib


def _build_cached_library(cache_dir: Path | None, *, scanner: int | None = None, parquet: bool = False) -> Path:
    label = "Parquet" if parquet else "BPE"
    target_dir, target_so, digest, src_dir = _resolve_build_target(cache_dir, scanner=scanner, parquet=parquet)
    if target_so.is_file():
        if not parquet and (stale := _detach_matching_warm_build(target_so)) is not None:
            stale.abort()
        return target_so
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        with open(target_so.with_suffix(".lock"), "a+b") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                if target_so.is_file():
                    if not parquet and (stale := _detach_matching_warm_build(target_so)) is not None:
                        stale.abort()
                    return target_so
                if parquet:
                    with _warm_lock:
                        w = _warm_build
                        pending = w if w is not None and w.parquet_so == target_so and w.pid == os.getpid() else None
                else:
                    pending = _detach_matching_warm_build(target_so)
                overlapped, t0 = pending is not None, time.perf_counter()
                if pending is None:
                    pending = (
                        _PendingBuild(src_dir, target_dir, None, digest, parquet_so=target_so)
                        if parquet
                        else _PendingBuild(src_dir, target_dir, target_so, digest, scanner=scanner)
                    )
                    pending.start()
                try:
                    out_so = pending.wait_parquet() if parquet else pending.finish()
                    os.replace(out_so, target_so)
                    if overlapped:
                        logger.info(
                            "Compiled native %s shared library (overlapped; waited %.2fs).",
                            label,
                            time.perf_counter() - t0,
                        )
                    else:
                        logger.info("Compiled native %s shared library in %.2fs.", label, time.perf_counter() - t0)
                finally:
                    if not parquet or not overlapped:
                        pending.abort()
                    elif pending.target_so is None:
                        abort_warm_native_bpe_build(pending)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    except OSError as exc:
        raise NativeBuildError(f"Native {label} build failed: {exc}") from exc
    return target_so


def build_parquet_library(cache_dir: Path | None = None) -> Path:
    """Compile the standalone native Parquet shared library lazily into ``cache_dir`` under a file lock."""
    return _build_cached_library(cache_dir, parquet=True)


def load_parquet_library(cache_dir: Path | None = None) -> ctypes.CDLL:
    """Build (if absent) and load the native Parquet shared library for the current process."""
    return _load_cached_cdll(build_parquet_library(cache_dir=cache_dir), _configure_parquet_lib_signatures, "Parquet")


def build_shared_library(cache_dir: Path | None = None, *, scanner: int | None = None) -> Path:
    """Compile the native BPE shared library lazily into ``cache_dir`` using a content-addressed key and file lock."""
    return _build_cached_library(cache_dir, scanner=scanner)


def load_shared_library(cache_dir: Path | None = None, *, scanner: int | None = None) -> ctypes.CDLL:
    """Build (if absent) and load the native BPE shared library for the current process."""
    return _load_cached_cdll(
        build_shared_library(cache_dir=cache_dir, scanner=scanner), _configure_lib_signatures, "BPE"
    )


def _unpack_json_meta_full(
    meta: bytes,
) -> tuple[bool, list[str], list[str], int, int, list[tuple[int, str]]]:
    """Decode the full metadata buffer returned by ``halo_bpe_create_from_json``."""
    has_nfc_u32, num_probes = struct.unpack_from("<II", meta, 0)
    pos = 8
    probes: list[str] = []
    for _ in range(num_probes):
        (slen,) = struct.unpack_from("<I", meta, pos)
        pos += 4
        probes.append(meta[pos : pos + slen].decode("utf-8"))
        pos += slen
    (num_nfc_cands,) = struct.unpack_from("<I", meta, pos)
    pos += 4
    nfc_cands: list[str] = []
    for _ in range(num_nfc_cands):
        (slen,) = struct.unpack_from("<I", meta, pos)
        pos += 4
        nfc_cands.append(meta[pos : pos + slen].decode("utf-8"))
        pos += slen
    vocab_count, extra_added, num_simple = struct.unpack_from("<III", meta, pos)
    pos += 12
    simple_probes: list[tuple[int, str]] = []
    for _ in range(num_simple):
        tid, slen = struct.unpack_from("<iI", meta, pos)
        pos += 8
        simple_probes.append((tid, meta[pos : pos + slen].decode("utf-8")))
        pos += slen
    return bool(has_nfc_u32), probes, nfc_cands, vocab_count, extra_added, simple_probes


def _unpack_json_meta(meta: bytes) -> tuple[bool, list[str], list[str]]:
    """Decode the core ``(has_nfc, probes, nfc_cands)`` metadata returned by ``halo_bpe_create_from_json``."""
    has_nfc, probes, nfc_cands, _, _, _ = _unpack_json_meta_full(meta)
    return has_nfc, probes, nfc_cands


def _apply_nfc_added_patterns(lib: ctypes.CDLL, handle: int, nfc_cands: list[str]) -> None:
    """Add NFC-normalized variants of non-ASCII ``normalized: true`` added tokens to the C++ trie."""
    extra_bytes: list[bytes] = []
    for content in nfc_cands:
        nfc_content = _NFC_NORMALIZER.normalize_str(content)
        if nfc_content and nfc_content != content:
            extra_bytes.append(nfc_content.encode("utf-8"))
    if not extra_bytes:
        return
    offsets = array.array("I", [0])
    total = 0
    for pat in extra_bytes:
        total += len(pat)
        offsets.append(total)
    joined = b"".join(extra_bytes)
    joined_arr = np.frombuffer(joined, dtype=np.uint8)
    c_data = joined_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    c_offsets = (ctypes.c_uint32 * len(offsets)).from_buffer(offsets)
    rc = lib.halo_bpe_add_added_patterns(handle, len(extra_bytes), c_data, c_offsets)
    if rc != 0:
        raise RuntimeError(f"halo_bpe_add_added_patterns failed with code {rc}.")


class ArrowEncodeBufferSlot:
    """Reusable NumPy output/scratch buffers for one in-flight pooled ``encode_arrow_batch`` call."""

    def __init__(self) -> None:
        self.ids, self.attention_mask = np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        self.offsets, self.offsets32 = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32)
        self.fb_orig_indices, self.fb_out_slots = np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32)
        self.fb_reasons = np.empty(0, dtype=np.uint8)

    def ensure_ids(self, min_len: int) -> np.ndarray:
        if len(self.ids) < min_len:
            self.ids = np.empty(max(min_len, len(self.ids) + (len(self.ids) >> 2)), dtype=np.int32)
        return self.ids

    def ensure_docs(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if len(self.offsets) < n + 1:
            self.offsets, self.offsets32 = np.empty(n + 1, dtype=np.int64), np.empty(n + 1, dtype=np.int32)
        if len(self.fb_orig_indices) < n:
            self.fb_orig_indices, self.fb_out_slots = np.empty(n, dtype=np.uint32), np.empty(n, dtype=np.uint32)
            self.fb_reasons = np.empty(n, dtype=np.uint8)
        return self.offsets[: n + 1], self.fb_orig_indices[:n], self.fb_out_slots[:n], self.fb_reasons[:n]

    def ensure_attention_mask(self, min_len: int) -> np.ndarray:
        if len(self.attention_mask) < min_len:
            cap = max(min_len, len(self.attention_mask) + (len(self.attention_mask) >> 2))
            self.attention_mask = np.ones(cap, dtype=np.int32)
        return self.attention_mask[:min_len]


def _build_arrow_output_table(
    offsets: np.ndarray,
    values: np.ndarray,
    *,
    include_attention_mask: bool,
    buffer_slot: ArrowEncodeBufferSlot | None = None,
) -> pa.Table:
    """Build a PyArrow table of ``list<item: int32>`` (or ``large_list`` past int32) columns zero-copy."""
    offsets_arr = pa.array(offsets)
    values_arr = pa.array(values)
    list_cls = pa.ListArray if offsets.dtype == np.int32 else pa.LargeListArray
    input_ids = list_cls.from_arrays(offsets_arr, values_arr)
    if include_attention_mask:
        mask_np = (
            buffer_slot.ensure_attention_mask(len(values))
            if buffer_slot is not None
            else np.ones(len(values), dtype=np.int32)
        )
        mask_values = pa.array(mask_np)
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
        handle: int,
        *,
        backend_getter: Callable[[], Any] | None = None,
    ) -> None:
        self._backend = backend_tokenizer
        self._backend_getter = backend_getter
        self._lib = lib
        self._handle: int | None = handle
        self._fallback_lock = threading.Lock()
        self.total_docs = 0
        self.fallback_docs = 0

    def _resolve_backend(self) -> Any:
        if self._backend is None and self._backend_getter is not None:
            self._backend = self._backend_getter()
        return self._backend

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
        state_handle: int | None = None,
        buffer_slot: ArrowEncodeBufferSlot | None = None,
    ) -> pa.Table:
        """Encode a non-null ``string`` or ``large_string`` Arrow array directly into a ``pa.Table`` of ``input_ids``
        (and ``attention_mask`` when requested), dropping empty strings and empty post-truncation rows."""
        handle = self._handle if state_handle is None else state_handle
        offsets, ids, _kept, needs_shrink = self._encode_arrow_arrays(
            arr,
            truncate=truncate,
            cap=cap,
            add_eos=add_eos,
            eos_id=eos_id,
            handle=handle,
            buffer_slot=buffer_slot,
        )
        if needs_shrink:
            total_tokens = int(offsets[-1])
            if buffer_slot is not None:
                if total_tokens <= _INT32_MAX:
                    off32 = buffer_slot.offsets32[: len(offsets)]
                    np.copyto(off32, offsets, casting="unsafe")
                    offsets = off32
                ids = ids[:total_tokens]
            else:
                offsets = offsets.astype(np.int32) if total_tokens <= _INT32_MAX else offsets.copy()
                ids = ids[:total_tokens].copy() if total_tokens < len(ids) else ids
        return _build_arrow_output_table(
            offsets, ids, include_attention_mask=include_attention_mask, buffer_slot=buffer_slot
        )

    def encode_and_pack_arrow_block(
        self,
        arr: pa.Array,
        *,
        eos_id: int,
        seq_length: int,
        strategy: str,
        expected_kept: int | None = None,
        state_handle: int | None = None,
        buffer_slot: ArrowEncodeBufferSlot | None = None,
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
            buffer_slot=buffer_slot,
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
        buffer_slot: ArrowEncodeBufferSlot | None = None,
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

        if buffer_slot is not None:
            out_ids = buffer_slot.ensure_ids(max_tokens)
            out_offsets, fb_orig_indices, fb_out_slots, fb_reasons = buffer_slot.ensure_docs(n_docs)
        else:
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
            normalize_str = _NFC_NORMALIZER.normalize_str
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
                backend = self._resolve_backend()
                hf_encodings = backend.encode_batch_fast(hf_texts, add_special_tokens=False)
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


def _build_probe_texts(added_tokens: list[str]) -> list[str]:
    probes = list(_PROBE_TEXTS)
    if added_tokens:
        probes.append(" text between ".join(added_tokens))
        probes.append(added_tokens[0])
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


def _is_lazy_tokenizer(tokenizer: Any) -> bool:
    return callable(getattr(tokenizer, "native_json_key_and_bytes", None))


def _verify_lazy_self_probe(
    encoder: Encoder,
    tokenizer: Any,
    vocab_count: int,
    extra_added: int,
    simple_probes: list[tuple[int, str]],
    name: str,
) -> None:
    """HF-free self-probe verifying C++ table sizes, ASCII/UTF-8 encoding, and native added/special token IDs."""
    total_len = vocab_count + extra_added
    if tokenizer.vocab_size != vocab_count or len(tokenizer) != total_len:
        raise ValueError(
            f"Native BPE self-probe vocab size mismatch ({name}): proxy=({tokenizer.vocab_size}, {len(tokenizer)}), "
            f"native=({vocab_count}, {total_len})."
        )
    text_ids = encoder.encode_batch(list(_SELF_PROBE_TEXTS))
    if encoder.fallback_docs != 0 or any(
        not ids or any(tid < 0 or tid >= total_len for tid in ids) for ids in text_ids
    ):
        raise ValueError(f"Native BPE self-probe failed on base text ({name}): fallbacks={encoder.fallback_docs}.")
    expected_pairs = [(tok, tid) for tid, tok in simple_probes]
    simple_specials = getattr(tokenizer, "simple_special_tokens", frozenset())
    for tok, tid in (
        (tokenizer.eos_token, tokenizer.eos_token_id),
        (tokenizer.pad_token, tokenizer.pad_token_id),
        (tokenizer.bos_token, tokenizer.bos_token_id),
    ):
        if tok is not None and tid is not None:
            if tid < 0 or tid >= total_len:
                raise ValueError(f"Native BPE self-probe special token {tok!r} id {tid} out of range ({name}).")
            if tok in simple_specials:
                expected_pairs.append((tok, tid))
    if expected_pairs:
        deduped = list(dict.fromkeys(expected_pairs))
        got_ids = encoder.encode_batch([tok for tok, _ in deduped])
        if encoder.fallback_docs != 0 or any(got != [exp] for (_, exp), got in zip(deduped, got_ids, strict=True)):
            raise ValueError(f"Native BPE self-probe failed on added/special tokens ({name}).")
    encoder.reset_stats()


def supports_fast_batch_encode(tokenizer: Any) -> bool:
    """True when ``tokenizer`` routes plain batch calls straight to Rust ``encode_batch_fast`` without changing ids."""
    if _is_lazy_tokenizer(tokenizer):
        return True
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


def _resolve_tokenizer_key(tokenizer: Any) -> tuple[str, bytes] | None:
    """Return ``(sha256_key, serialized_utf8)`` for an eligible fast tokenizer, or None."""
    if _is_lazy_tokenizer(tokenizer):
        return tokenizer.native_json_key_and_bytes()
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
    serialized_bytes, digest = tokenizer_backend_utf8_and_sha256(backend)
    return digest, serialized_bytes


def _build_verified_encoder(
    tokenizer: Any, serialized: bytes | str, *, cache_dir: Path | None = None
) -> Encoder | None:
    json_bytes = serialized.encode("utf-8") if isinstance(serialized, str) else serialized
    scanner = getattr(tokenizer, "native_build_scanner", None) if _is_lazy_tokenizer(tokenizer) else None
    lib = load_shared_library(cache_dir=cache_dir, scanner=scanner)

    json_arr = np.frombuffer(json_bytes, dtype=np.uint8)
    c_json = json_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if len(json_arr) else None
    meta_ptr = ctypes.POINTER(ctypes.c_uint8)()
    meta_len = ctypes.c_uint32(0)
    err_buf = ctypes.create_string_buffer(_ERR_BUF_LEN)

    handle = lib.halo_bpe_create_from_json(
        c_json,
        len(json_bytes),
        ctypes.byref(meta_ptr),
        ctypes.byref(meta_len),
        err_buf,
        _ERR_BUF_LEN,
    )
    if not handle:
        reason = err_buf.value.decode("utf-8", errors="replace") or "rejected by native BPE builder"
        logger.debug("Native BPE encoder unsupported for tokenizer: %s", reason)
        return None

    try:
        meta_addr = ctypes.cast(meta_ptr, ctypes.c_void_p).value
        if meta_addr is None:
            raise RuntimeError("halo_bpe_create_from_json returned null metadata buffer.")
        meta_bytes = ctypes.string_at(meta_addr, meta_len.value)
    finally:
        lib.halo_bpe_free(meta_ptr)

    try:
        has_nfc, probe_tokens, nfc_cands, vocab_count, extra_added, simple_probes = _unpack_json_meta_full(meta_bytes)
        if has_nfc and nfc_cands:
            _apply_nfc_added_patterns(lib, handle, nfc_cands)
    except BaseException:
        lib.halo_bpe_destroy(handle)
        raise

    name = getattr(tokenizer, "name_or_path", type(tokenizer).__name__)
    if _is_lazy_tokenizer(tokenizer):
        encoder = Encoder(None, lib, handle, backend_getter=lambda: tokenizer.backend_tokenizer)
        try:
            _verify_lazy_self_probe(encoder, tokenizer, vocab_count, extra_added, simple_probes, name)
        except BaseException:
            encoder.close()
            raise
        return encoder

    backend = tokenizer.backend_tokenizer
    encoder = Encoder(backend, lib, handle)
    try:
        probes = _build_probe_texts(probe_tokens)
        _verify_parity_probe(encoder, backend, probes, name)
    except BaseException:
        encoder.close()
        raise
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
