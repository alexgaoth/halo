#!/usr/bin/env python
"""Generate and exhaustively verify compact Unicode tables for Halo's native Qwen2 BPE scanner."""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
import unicodedata
from pathlib import Path

import tokenizers
from tokenizers import normalizers, pre_tokenizers

import halo.data.bpe as bpe_pkg
from halo.data.bpe.encoder import QWEN2_PATTERN, load_shared_library

CP_FALLBACK = 0
CP_LETTER = 1
CP_NUMBER = 2
CP_SPACE = 3
CP_OTHER = 4

_CLASS_NAMES = {
    CP_FALLBACK: "CP_FALLBACK",
    CP_LETTER: "CP_LETTER",
    CP_NUMBER: "CP_NUMBER",
    CP_SPACE: "CP_SPACE",
    CP_OTHER: "CP_OTHER",
}

_ALL_SCALARS: tuple[int, ...] = tuple(cp for cp in range(0x110000) if not (0xD800 <= cp <= 0xDFFF))
_CHUNK_SIZE = 4096


def _probe_regex_class(pattern: str, sep: str = "!") -> set[int]:
    """Find every Unicode scalar value matching single-char regex ``pattern`` in ``tokenizers``."""
    splitter = pre_tokenizers.Split(tokenizers.Regex(pattern), "isolated", False)
    sep_ord = ord(sep)
    matched: set[int] = set()
    for start in range(0, len(_ALL_SCALARS), _CHUNK_SIZE):
        chunk = _ALL_SCALARS[start : start + _CHUNK_SIZE]
        s = sep + sep.join(chr(cp) for cp in chunk if cp != sep_ord) + sep
        for piece, _ in splitter.pre_tokenize_str(s):
            if len(piece) == 1 and piece != sep:
                matched.add(ord(piece))
    # Verify separator itself independently
    sep_res = splitter.pre_tokenize_str(sep + sep)
    if len(sep_res) == 2 and sep_res[0][0] == sep and sep_res[1][0] == sep:
        matched.add(sep_ord)
    return matched


def _find_non_ascii_contraction_fold_cps() -> set[int]:
    """Find any non-ASCII codepoint that matches inside (?i:'s|'t|'re|'ve|'m|'ll|'d)."""
    splitter = pre_tokenizers.Split(tokenizers.Regex(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"), "isolated", False)
    found: set[int] = set()
    sep = "!"
    sep_ord = ord(sep)
    templates = ("'{}", "'{}e", "'r{}", "'v{}", "'{}l", "'l{}")
    for tmpl in templates:
        for start in range(0, len(_ALL_SCALARS), _CHUNK_SIZE):
            chunk = _ALL_SCALARS[start : start + _CHUNK_SIZE]
            s = sep.join(tmpl.format(chr(cp)) for cp in chunk if cp != sep_ord)
            for piece, _ in splitter.pre_tokenize_str(s):
                if piece.startswith("'") and sep not in piece and len(piece) in (2, 3):
                    for ch in piece[1:]:
                        if ord(ch) >= 0x80 and [p for p, _ in splitter.pre_tokenize_str(piece)] == [piece]:
                            found.add(ord(ch))
    return found


def _compute_nfc_inert_set() -> set[int]:
    """Codepoints guaranteed NFC-inert under both Python's UCD and ``tokenizers.normalizers.NFC``.

    A string of codepoints from this set satisfies ``NFC(s) == s`` for any concatenation.
    """
    nfc_norm = normalizers.NFC()

    # 1. Every codepoint that can appear as the 2nd element of a canonical decomposition
    #    (potential composition trailing character) or Hangul Jamo.
    composable_second: set[int] = set()
    for cp in _ALL_SCALARS:
        decomp = unicodedata.decomposition(chr(cp))
        if decomp and not decomp.startswith("<"):
            parts = [int(tok, 16) for tok in decomp.split()]
            if len(parts) == 2:
                composable_second.add(parts[1])
    # Hangul V and T jamo compose with a preceding L or LV; leading L jamo never compose with what precedes them.
    for cp in (*range(0x1161, 0x1176), *range(0x11A8, 0x11C3)):
        composable_second.add(cp)
    raw_hangul_jamo = frozenset((*range(0x1100, 0x1200), *range(0xA960, 0xA980), *range(0xD7B0, 0xD800)))

    # 2. Check tokenizers.normalizers.NFC on every scalar value in batched chunks using '!' as starter barrier.
    tok_nfc_changed: set[int] = set()
    sep = "!"
    sep_ord = ord(sep)
    for start in range(0, len(_ALL_SCALARS), _CHUNK_SIZE):
        chunk = [cp for cp in _ALL_SCALARS[start : start + _CHUNK_SIZE] if cp != sep_ord]
        out = nfc_norm.normalize_str("".join(chr(cp) + sep for cp in chunk))
        parts = out.split(sep)
        if len(parts) != len(chunk) + 1:
            for cp in chunk:
                ch = chr(cp)
                if nfc_norm.normalize_str(ch) != ch:
                    tok_nfc_changed.add(cp)
        else:
            for cp, norm in zip(chunk, parts[:-1], strict=True):
                if norm != chr(cp):
                    tok_nfc_changed.add(cp)
    if nfc_norm.normalize_str(sep) != sep:
        tok_nfc_changed.add(sep_ord)

    inert: set[int] = set()
    for cp in _ALL_SCALARS:
        ch = chr(cp)
        cat = unicodedata.category(ch)
        if cat == "Cn":
            continue
        if unicodedata.combining(ch) != 0:
            continue
        if cp in composable_second or cp in raw_hangul_jamo or cp in tok_nfc_changed:
            continue
        if unicodedata.normalize("NFC", ch) != ch:
            continue
        nfd = unicodedata.normalize("NFD", ch)
        first = nfd[0]
        if unicodedata.combining(first) != 0 or ord(first) in composable_second:
            continue
        inert.add(cp)
    return inert


def _reference_scan_piece(s: str, pos: int, cls_table: list[int]) -> int | None:
    """Exact Python mirror of C++ ``scan_next_piece``; returns end index or None on fallback."""
    n = len(s)
    ch0 = s[pos]
    cp0 = ord(ch0)
    cls0 = cls_table[cp0]
    if cls0 == CP_FALLBACK:
        return None

    # Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) for ASCII
    if cp0 == 0x27 and pos + 2 <= n:
        c1 = s[pos + 1].lower()
        if ord(s[pos + 1]) < 0x80 and c1 in ("s", "t", "m", "d"):
            return pos + 2
        if pos + 3 <= n and ord(s[pos + 1]) < 0x80 and ord(s[pos + 2]) < 0x80:
            two = c1 + s[pos + 2].lower()
            if two in ("re", "ve", "ll"):
                return pos + 3

    # Alt 2a: \p{L}+
    if cls0 == CP_LETTER:
        p = pos + 1
        while p < n:
            c = cls_table[ord(s[p])]
            if c == CP_FALLBACK:
                return None
            if c != CP_LETTER:
                break
            p += 1
        return p

    # Alt 3: \p{N}
    if cls0 == CP_NUMBER:
        return pos + 1

    # Alt 2b: [^\r\n\p{L}\p{N}]\p{L}+
    p1 = pos + 1
    cls1 = CP_FALLBACK
    have_c1 = False
    if cp0 not in (0x0D, 0x0A) and p1 < n:
        cls1 = cls_table[ord(s[p1])]
        if cls1 == CP_FALLBACK:
            return None
        have_c1 = True
        if cls1 == CP_LETTER:
            p = p1 + 1
            while p < n:
                c = cls_table[ord(s[p])]
                if c == CP_FALLBACK:
                    return None
                if c != CP_LETTER:
                    break
                p += 1
            return p

    # Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
    if cls0 == CP_OTHER or (cp0 == 0x20 and have_c1 and cls1 == CP_OTHER):
        p = p1 if cls0 == CP_OTHER else p1 + 1
        while p < n:
            c = cls_table[ord(s[p])]
            if c == CP_FALLBACK:
                return None
            if c != CP_OTHER:
                break
            p += 1
        while p < n and s[p] in ("\r", "\n"):
            p += 1
        return p

    # Alt 5/6/7: whitespace
    ws_end = p1
    prev_ws_start = pos
    last_rn_end = p1 if cp0 in (0x0D, 0x0A) else 0
    if have_c1:
        if cls1 == CP_SPACE:
            prev_ws_start = p1
            ws_end = p1 + 1
            if s[p1] in ("\r", "\n"):
                last_rn_end = ws_end
            while ws_end < n:
                c = cls_table[ord(s[ws_end])]
                if c == CP_FALLBACK:
                    return None
                if c != CP_SPACE:
                    break
                prev_ws_start = ws_end
                ws_end += 1
                if s[prev_ws_start] in ("\r", "\n"):
                    last_rn_end = ws_end
    else:
        while ws_end < n:
            c = cls_table[ord(s[ws_end])]
            if c == CP_FALLBACK:
                return None
            if c != CP_SPACE:
                break
            prev_ws_start = ws_end
            ws_end += 1
            if s[prev_ws_start] in ("\r", "\n"):
                last_rn_end = ws_end

    if last_rn_end > pos:
        return last_rn_end
    if ws_end == n:
        return ws_end
    if prev_ws_start > pos:
        return prev_ws_start
    return ws_end


def _reference_scan(s: str, cls_table: list[int]) -> list[str] | None:
    out: list[str] = []
    pos = 0
    n = len(s)
    while pos < n:
        nxt = _reference_scan_piece(s, pos, cls_table)
        if nxt is None:
            return None
        out.append(s[pos:nxt])
        pos = nxt
    return out


def _verify_all_codepoints(
    cls_table: list[int],
    *,
    cpp_lib: ctypes.CDLL | None = None,
) -> tuple[int, list[tuple[int, str, list[str], list[str]]]]:
    """Verify every fast-set codepoint in contexts covering all 7 Qwen2 regex alternatives.

    Returns ``(checked_count, disagreements)``. Uses ``"0"`` (\\p{N}) as an exact isolation barrier
    between snippets to batch over all 1,112,064 scalar values in seconds, plus individual EOF
    checks for all whitespace codepoints.
    """
    splitter = pre_tokenizers.Split(tokenizers.Regex(QWEN2_PATTERN), "isolated", False)
    disagreements: list[tuple[int, str, list[str], list[str]]] = []

    def _cpp_scan(s: str) -> list[str] | None:
        assert cpp_lib is not None
        raw = s.encode("utf-8")
        c_data = ctypes.cast(ctypes.c_char_p(raw), ctypes.POINTER(ctypes.c_uint8)) if raw else None
        out_offsets = ctypes.POINTER(ctypes.c_uint32)()
        out_num = ctypes.c_uint32(0)
        out_fb = ctypes.c_uint8(0)
        rc = cpp_lib.halo_bpe_scan_debug(
            c_data,
            len(raw),
            ctypes.byref(out_offsets),
            ctypes.byref(out_num),
            ctypes.byref(out_fb),
        )
        if rc != 0:
            raise RuntimeError(f"halo_bpe_scan_debug failed with rc={rc}")
        if out_fb.value:
            return None
        n = out_num.value
        offs = [out_offsets[i] for i in range(n + 1)]
        return [raw[offs[i] : offs[i + 1]].decode("utf-8") for i in range(n)]

    # Context templates exercising all 7 alternatives for every codepoint `c`:
    #   Alt 1 (contractions): 'c, 'ca, 'ce, 'rc, 'vc, 'cl, 'lc
    #   Alt 2 (letters + optional prefix): !ca, ca, ac, \rc, \nc, " ca"
    #   Alt 3 (single digits): cc
    #   Alt 4 (punct runs + optional space + trailing \r\n): " c!\r\n", !c!\n, "  c!"
    #   Alt 5/6/7 (whitespace runs): " ca", "c a", "c\n", "  c  a"
    context_builders = (
        ("standalone", lambda ch: ch),
        ("apos_1", lambda ch: "'" + ch),
        ("apos_1a", lambda ch: "'" + ch + "a"),
        ("apos_2e", lambda ch: "'" + ch + "e"),
        ("apos_r2", lambda ch: "'r" + ch),
        ("apos_v2", lambda ch: "'v" + ch),
        ("apos_2l", lambda ch: "'" + ch + "l"),
        ("apos_l2", lambda ch: "'l" + ch),
        ("letter_prefix", lambda ch: "!" + ch + "a"),
        ("letter_pair", lambda ch: "a" + ch + "a"),
        ("cr_prefix", lambda ch: "\r" + ch),
        ("lf_prefix", lambda ch: "\n" + ch),
        ("double", lambda ch: ch + ch),
        ("punct_space_rn", lambda ch: " " + ch + "!\r\n"),
        ("punct_2sp", lambda ch: "  " + ch + "!"),
        ("ws_before_a", lambda ch: " " + ch + "a"),
        ("ws_after_sp", lambda ch: ch + " a"),
        ("ws_nl", lambda ch: ch + "\n"),
        ("ws_double", lambda ch: "  " + ch + "  a"),
    )

    fast_cps = [cp for cp in _ALL_SCALARS if cls_table[cp] != CP_FALLBACK]
    bad_cps: set[int] = set()

    # Batch test using "0" (\p{N}) as isolation barrier: "0" never merges with left or right.
    batch_size = 512
    for ctx_name, builder in context_builders:
        for start in range(0, len(fast_cps), batch_size):
            chunk = [cp for cp in fast_cps[start : start + batch_size] if cp != ord("0")]
            if not chunk:
                continue
            joined = "0" + "0".join(builder(chr(cp)) for cp in chunk) + "0"
            hf_pieces = [p for p, _ in splitter.pre_tokenize_str(joined)]
            ref_pieces = _reference_scan(joined, cls_table)
            cpp_pieces = _cpp_scan(joined) if cpp_lib is not None else ref_pieces
            if ref_pieces != hf_pieces or cpp_pieces != hf_pieces:
                # Narrow down to exact disagreeing codepoint(s) in this chunk
                for cp in chunk:
                    if cp in bad_cps:
                        continue
                    sample = builder(chr(cp))
                    hf_one = [p for p, _ in splitter.pre_tokenize_str(sample)]
                    ref_one = _reference_scan(sample, cls_table)
                    cpp_one = _cpp_scan(sample) if cpp_lib is not None else ref_one
                    if ref_one != hf_one or cpp_one != hf_one:
                        bad_cps.add(cp)
                        disagreements.append((cp, ctx_name, hf_one, cpp_one or []))

    # Also test '0' itself and EOF whitespace behavior individually for all space codepoints + ASCII
    individual_cps = sorted({ord("0"), *range(128), *(cp for cp in fast_cps if cls_table[cp] == CP_SPACE)})
    for cp in individual_cps:
        if cp in bad_cps or cls_table[cp] == CP_FALLBACK:
            continue
        ch = chr(cp)
        for ctx_name, sample in (
            ("eof_single", ch),
            ("eof_double", ch + ch),
            ("eof_sp_ch", " " + ch),
            ("eof_ch_sp", ch + " "),
            ("eof_after_a", "a" + ch + ch),
            ("eof_after_punct", "!" + ch),
            *((name, fn(ch)) for name, fn in context_builders),
        ):
            hf_one = [p for p, _ in splitter.pre_tokenize_str(sample)]
            ref_one = _reference_scan(sample, cls_table)
            cpp_one = _cpp_scan(sample) if cpp_lib is not None else ref_one
            if ref_one != hf_one or cpp_one != hf_one:
                bad_cps.add(cp)
                disagreements.append((cp, ctx_name, hf_one, cpp_one or []))
                break

    return len(_ALL_SCALARS), disagreements


def _compress_ranges(cls_table: list[int]) -> list[tuple[int, int, int]]:
    """Compress non-fallback codepoints into sorted disjoint ``(lo, hi, cls)`` intervals."""
    ranges: list[tuple[int, int, int]] = []
    cur_lo = -1
    cur_hi = -1
    cur_cls = CP_FALLBACK
    for cp in range(0x110000):
        cls = cls_table[cp]
        if cls == CP_FALLBACK:
            if cur_cls != CP_FALLBACK:
                ranges.append((cur_lo, cur_hi, cur_cls))
                cur_cls = CP_FALLBACK
        elif cls == cur_cls and cp == cur_hi + 1:
            cur_hi = cp
        else:
            if cur_cls != CP_FALLBACK:
                ranges.append((cur_lo, cur_hi, cur_cls))
            cur_lo = cp
            cur_hi = cp
            cur_cls = cls
    if cur_cls != CP_FALLBACK:
        ranges.append((cur_lo, cur_hi, cur_cls))
    return ranges


def _render_header(ranges: list[tuple[int, int, int]], tok_version: str, fast_count: int) -> str:
    lines = [
        "// Auto-generated by scripts/before_training/generate_bpe_unicode_tables.py.",
        f"// Verified against tokenizers {tok_version} over all {len(_ALL_SCALARS)} Unicode scalar values.",
        f"// Fast-set codepoints: {fast_count}; compressed ranges: {len(ranges)}.",
        "#pragma once",
        "",
        "#include <cstdint>",
        "",
        "enum : uint8_t {",
        "    CP_FALLBACK = 0,",
        "    CP_LETTER = 1,",
        "    CP_NUMBER = 2,",
        "    CP_SPACE = 3,",
        "    CP_OTHER = 4,",
        "};",
        "",
        "struct UnicodeRange {",
        "    uint32_t lo;",
        "    uint32_t hi;",
        "    uint8_t cls;",
        "};",
        "",
        f"static constexpr uint32_t UNICODE_FAST_RANGE_COUNT = {len(ranges)}u;",
        "static constexpr UnicodeRange UNICODE_FAST_RANGES[] = {",
    ]
    row: list[str] = []
    for lo, hi, cls in ranges:
        row.append(f"{{0x{lo:X}u, 0x{hi:X}u, {_CLASS_NAMES[cls]}}}")
        if len(row) == 3:
            lines.append("    " + ", ".join(row) + ",")
            row = []
    if row:
        lines.append("    " + ", ".join(row) + ",")
    lines.append("};")
    lines.append("")
    return "\n".join(lines)


def build_classification_table() -> tuple[list[int], dict[str, int]]:
    """Build the full 0..0x10FFFF classification table from ``tokenizers`` and UCD NFC-inert rules."""
    tok_l = _probe_regex_class(r"\p{L}")
    tok_n = _probe_regex_class(r"\p{N}")
    tok_s = _probe_regex_class(r"\s")
    fold_cps = _find_non_ascii_contraction_fold_cps()
    nfc_inert = _compute_nfc_inert_set()

    overlap = (tok_l & tok_n) | (tok_l & tok_s) | (tok_n & tok_s)
    excluded = overlap | fold_cps

    cls_table = [CP_FALLBACK] * 0x110000
    for cp in nfc_inert:
        if cp in excluded:
            continue
        if cp in tok_l:
            cls_table[cp] = CP_LETTER
        elif cp in tok_n:
            cls_table[cp] = CP_NUMBER
        elif cp in tok_s:
            cls_table[cp] = CP_SPACE
        else:
            cls_table[cp] = CP_OTHER

    stats = {
        "total_scalars": len(_ALL_SCALARS),
        "tok_L": len(tok_l),
        "tok_N": len(tok_n),
        "tok_S": len(tok_s),
        "overlaps": len(overlap),
        "non_ascii_contraction_folds": [f"U+{cp:04X}" for cp in sorted(fold_cps)],
        "nfc_inert": len(nfc_inert),
        "fast_set": sum(1 for c in cls_table if c != CP_FALLBACK),
    }
    return cls_table, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and verify Qwen2 BPE Unicode range tables.")
    parser.add_argument("--verify-cpp", action="store_true", help="Compile C++ scanner and verify it exhaustively.")
    parser.add_argument("--check", action="store_true", help="Do not write; fail if committed header differs.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cls_table, stats = build_classification_table()
    print(f"Probed tokenizers {tokenizers.__version__} in {time.perf_counter() - t0:.2f}s: {stats}")

    t1 = time.perf_counter()
    checked, disagreements = _verify_all_codepoints(cls_table)
    print(
        f"Reference scanner verification: checked={checked} scalars, "
        f"disagreements={len(disagreements)} in {time.perf_counter() - t1:.2f}s"
    )
    if disagreements:
        for cp, ctx, hf_p, our_p in disagreements[:20]:
            print(f"  DISAGREE U+{cp:04X} ({ctx}): hf={hf_p!r} vs ours={our_p!r}")
        for cp, _, _, _ in disagreements:
            cls_table[cp] = CP_FALLBACK
        checked2, remaining = _verify_all_codepoints(cls_table)
        print(f"After moving {len(disagreements)} codepoints to fallback: remaining={len(remaining)} ({checked2})")
        if remaining:
            return 1

    ranges = _compress_ranges(cls_table)
    fast_count = sum(1 for c in cls_table if c != CP_FALLBACK)
    header_text = _render_header(ranges, tokenizers.__version__, fast_count)
    header_path = Path(bpe_pkg.__file__).resolve().with_name("unicode_tables.h")

    if args.check:
        current = header_path.read_text(encoding="utf-8")
        if current != header_text:
            print("Committed unicode_tables.h is out of date.", file=sys.stderr)
            return 1
        print(f"Header matches ({len(ranges)} ranges, {len(header_text)} bytes).")
    else:
        header_path.write_text(header_text, encoding="utf-8")
        print(
            f"Wrote {header_path.name} ({len(ranges)} ranges, {len(header_text)} bytes, {fast_count} fast codepoints)."
        )

    if args.verify_cpp:
        t2 = time.perf_counter()
        cpp_lib = load_shared_library()
        checked_cpp, cpp_disagreements = _verify_all_codepoints(cls_table, cpp_lib=cpp_lib)
        print(
            f"Compiled C++ scanner verification: checked={checked_cpp} scalars, "
            f"disagreements={len(cpp_disagreements)} in {time.perf_counter() - t2:.2f}s"
        )
        if cpp_disagreements:
            for cp, ctx, hf_p, our_p in cpp_disagreements[:20]:
                print(f"  CPP DISAGREE U+{cp:04X} ({ctx}): hf={hf_p!r} vs cpp={our_p!r}")
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
