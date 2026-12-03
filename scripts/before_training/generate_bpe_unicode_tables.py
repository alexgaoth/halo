#!/usr/bin/env python
"""Generate and exhaustively verify compact Unicode tables for Halo's native BPE scanners."""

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
from halo.data.bpe.encoder import (
    O200K_PATTERN,
    QWEN2_PATTERN,
    SCANNER_O200K,
    SCANNER_QWEN2,
    SCANNER_TEKKEN,
    TEKKEN_PATTERN,
    load_shared_library,
)

BIT_A = 0x01
BIT_B = 0x02
BIT_L = 0x04
BIT_PUNCT = 0x08
BIT_NUM = 0x10
BIT_SPACE = 0x20
BIT_NFC_INERT = 0x40

CP_UPPER = BIT_A | BIT_L
CP_LOWER = BIT_B | BIT_L
CP_OTHER_LETTER = BIT_A | BIT_B | BIT_L
CP_MARK = BIT_A | BIT_B | BIT_PUNCT
CP_NUMBER = BIT_NUM
CP_SPACE = BIT_SPACE
CP_OTHER = BIT_PUNCT

CP_UPPER_NFC = CP_UPPER | BIT_NFC_INERT
CP_LOWER_NFC = CP_LOWER | BIT_NFC_INERT
CP_OTHER_LETTER_NFC = CP_OTHER_LETTER | BIT_NFC_INERT
CP_MARK_NFC = CP_MARK | BIT_NFC_INERT
CP_NUMBER_NFC = CP_NUMBER | BIT_NFC_INERT
CP_SPACE_NFC = CP_SPACE | BIT_NFC_INERT
CP_OTHER_NFC = CP_OTHER | BIT_NFC_INERT

_CLASS_NAMES = {
    CP_UPPER: "CP_UPPER",
    CP_LOWER: "CP_LOWER",
    CP_OTHER_LETTER: "CP_OTHER_LETTER",
    CP_MARK: "CP_MARK",
    CP_NUMBER: "CP_NUMBER",
    CP_SPACE: "CP_SPACE",
    CP_OTHER: "CP_OTHER",
    CP_UPPER_NFC: "CP_UPPER_NFC",
    CP_LOWER_NFC: "CP_LOWER_NFC",
    CP_OTHER_LETTER_NFC: "CP_OTHER_LETTER_NFC",
    CP_MARK_NFC: "CP_MARK_NFC",
    CP_NUMBER_NFC: "CP_NUMBER_NFC",
    CP_SPACE_NFC: "CP_SPACE_NFC",
    CP_OTHER_NFC: "CP_OTHER_NFC",
}

_ALL_SCALARS: tuple[int, ...] = tuple(cp for cp in range(0x110000) if not (0xD800 <= cp <= 0xDFFF))
_CHUNK_SIZE = 4096
_EXPECTED_CONTRACTION_FOLDS: frozenset[int] = frozenset({0x017F})

_SCANNER_SPECS: tuple[tuple[str, int, str], ...] = (
    ("qwen2", SCANNER_QWEN2, QWEN2_PATTERN),
    ("o200k", SCANNER_O200K, O200K_PATTERN),
    ("tekken", SCANNER_TEKKEN, TEKKEN_PATTERN),
)

_ADVERSARIAL_SCAN_PROBES: tuple[str, ...] = (
    "",
    " ",
    "   ",
    "\n",
    "\r\n",
    "\r\n\r\n",
    "  \r\n  ",
    "   a",
    "\t\t a",
    "a\x00b\x00\x00c",
    # Letter-class overlap (Lu, Lt, Lm, Lo, Ll, M) and greedy backtracking
    "ABcDef",
    "ABCdef",
    "aBCd",
    "ABC",
    " ABC",
    "!ABC",
    "\nABC",
    "ǅabc",
    "ǅABC",
    "ǅ\u0301AB",
    "A\u0301BC",
    "A\u0301B\u0301c",
    "A\u0301BcD",
    "A\u0301a\u0301B",
    "AʰBC",
    "AʰbC",
    "A中文BC",
    "中文ABC",
    "ABC中文",
    "中文aBC",
    "a中文BC",
    # Marks at piece starts, after spaces/punctuation/digits/newlines
    "\u0301",
    "\u0301ABC",
    "\u0301\u0301ABC",
    "\u0301a",
    "\u0301Ab",
    "\u0301's",
    "\u0301'S",
    "\u0301'ſ",
    " \u0301",
    " \u0301ABC",
    " \u0301a",
    "!\u0301",
    "!\u0301ABC",
    "!!\u0301!",
    " !!\u0301!\r\n/",
    " '\u0301",
    "\r\u0301",
    "\n\u0301",
    "1\u0301",
    # Digit runs 1..7 (ASCII and Unicode)
    "1",
    "12",
    "123",
    "1234",
    "12345",
    "123456",
    "1234567",
    "a1234567b",
    "1234567a",
    "١٢٣٤٥٦٧",
    "²³⁴⁵",
    # Contractions including 'S and 'ſ
    "foo's",
    "foo'S",
    "foo'ſ",
    "FOO'S",
    "FOO'ſ",
    "foo're",
    "foo'RE",
    "FOO'VE",
    "foo'll",
    "foo'd",
    "foo'm",
    "foo't",
    "foo'sa",
    "foo'ſa",
    "foo's't",
    "'s",
    "'ſ",
    "'ſ'ſ",
    " 's",
    " 'ſ",
    "A\u0301's",
    "A\u0301'ſ",
    "A\u0301BC's",
    "AB's",
    " AB'S",
    # Punctuation + [\r\n/]*
    "!/",
    "!//",
    "!\n/",
    "!\r\n//",
    "!\r\n/\n/!",
    " !?\r\n/a",
    "a/b/c",
    "///\n///",
    "https://example.com/a/b\n/c",
)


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

    composable_second: set[int] = set()
    for cp in _ALL_SCALARS:
        decomp = unicodedata.decomposition(chr(cp))
        if decomp and not decomp.startswith("<"):
            parts = [int(tok, 16) for tok in decomp.split()]
            if len(parts) == 2:
                composable_second.add(parts[1])
    for cp in (*range(0x1161, 0x1176), *range(0x11A8, 0x11C3)):
        composable_second.add(cp)
    raw_hangul_jamo = frozenset((*range(0x1100, 0x1200), *range(0xA960, 0xA980), *range(0xD7B0, 0xD800)))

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


def _cpp_scan(cpp_lib: ctypes.CDLL, scanner_mode: int, has_nfc: bool, s: str) -> list[str] | None:
    raw = s.encode("utf-8")
    c_data = ctypes.cast(ctypes.c_char_p(raw), ctypes.POINTER(ctypes.c_uint8)) if raw else None
    out_offsets = ctypes.POINTER(ctypes.c_uint32)()
    out_num = ctypes.c_uint32(0)
    out_fb = ctypes.c_uint8(0)
    rc = cpp_lib.halo_bpe_scan_debug(
        scanner_mode,
        int(has_nfc),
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


def _verify_scanner_mode(
    mode_name: str,
    scanner_mode: int,
    pattern: str,
    cls_table: list[int],
    cpp_lib: ctypes.CDLL,
) -> tuple[int, list[tuple[str, int, str, list[str], list[str]]]]:
    """Verify one C++ scanner variant over all 1,112,064 scalars plus adversarial probes against ``tokenizers``."""
    splitter = pre_tokenizers.Split(tokenizers.Regex(pattern), "isolated", False)
    disagreements: list[tuple[str, int, str, list[str], list[str]]] = []

    # 1. Adversarial probes (has_nfc=False: must match every piece with no fallback).
    for sample in _ADVERSARIAL_SCAN_PROBES:
        hf_pieces = [p for p, _ in splitter.pre_tokenize_str(sample)]
        cpp_pieces = _cpp_scan(cpp_lib, scanner_mode, False, sample)
        if cpp_pieces != hf_pieces:
            disagreements.append((mode_name, -1, f"probe:{sample!r}", hf_pieces, cpp_pieces or []))

    # 2. All 1,112,064 scalars in context builders covering every regex alternative.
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
        ("letter_upper_pair", lambda ch: "A" + ch + "B"),
        ("letter_lower_pair", lambda ch: "a" + ch + "a"),
        ("upper_after", lambda ch: ch + "AB"),
        ("cr_prefix", lambda ch: "\r" + ch),
        ("lf_prefix", lambda ch: "\n" + ch),
        ("double", lambda ch: ch + ch),
        ("punct_space_rn_slash", lambda ch: " " + ch + "!\r\n/"),
        ("punct_2sp", lambda ch: "  " + ch + "!"),
        ("ws_before_a", lambda ch: " " + ch + "a"),
        ("ws_after_sp", lambda ch: ch + " a"),
        ("ws_nl", lambda ch: ch + "\n"),
        ("ws_double", lambda ch: "  " + ch + "  a"),
    )

    # Split non-number and number scalars: "0" isolates any non-number snippet even under \p{N}{1,3}.
    non_num_cps = [cp for cp in _ALL_SCALARS if not (cls_table[cp] & BIT_NUM)]
    num_cps = [cp for cp in _ALL_SCALARS if cls_table[cp] & BIT_NUM]
    bad_cps: set[int] = set()

    batch_size = 512
    for ctx_name, builder in context_builders:
        for start in range(0, len(non_num_cps), batch_size):
            chunk = non_num_cps[start : start + batch_size]
            joined = "0" + "0".join(builder(chr(cp)) for cp in chunk) + "0"
            hf_pieces = [p for p, _ in splitter.pre_tokenize_str(joined)]
            cpp_pieces = _cpp_scan(cpp_lib, scanner_mode, False, joined)
            if cpp_pieces != hf_pieces:
                for cp in chunk:
                    if cp in bad_cps:
                        continue
                    sample = builder(chr(cp))
                    hf_one = [p for p, _ in splitter.pre_tokenize_str(sample)]
                    cpp_one = _cpp_scan(cpp_lib, scanner_mode, False, sample)
                    if cpp_one != hf_one:
                        bad_cps.add(cp)
                        disagreements.append((mode_name, cp, ctx_name, hf_one, cpp_one or []))

    # Number scalars: batch with "\n" barrier for standalone/digit-run checks and test contexts individually.
    for rep in (1, 2, 3, 4):
        for start in range(0, len(num_cps), batch_size):
            chunk = num_cps[start : start + batch_size]
            joined = "\n" + "\n".join(chr(cp) * rep for cp in chunk) + "\n"
            hf_pieces = [p for p, _ in splitter.pre_tokenize_str(joined)]
            cpp_pieces = _cpp_scan(cpp_lib, scanner_mode, False, joined)
            if cpp_pieces != hf_pieces:
                for cp in chunk:
                    if cp in bad_cps:
                        continue
                    sample = chr(cp) * rep
                    hf_one = [p for p, _ in splitter.pre_tokenize_str(sample)]
                    cpp_one = _cpp_scan(cpp_lib, scanner_mode, False, sample)
                    if cpp_one != hf_one:
                        bad_cps.add(cp)
                        disagreements.append((mode_name, cp, f"num_rep_{rep}", hf_one, cpp_one or []))

    # Individual EOF and full-context checks for all ASCII, all whitespace, and representative numbers/marks.
    individual_cps = sorted(
        {
            *range(128),
            *(cp for cp in _ALL_SCALARS if cls_table[cp] & BIT_SPACE),
            *num_cps[:64],
            *[cp for cp in _ALL_SCALARS if cls_table[cp] & BIT_PUNCT and cls_table[cp] & BIT_A][:64],
        }
    )
    for cp in individual_cps:
        if cp in bad_cps:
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
            cpp_one = _cpp_scan(cpp_lib, scanner_mode, False, sample)
            if cpp_one != hf_one:
                bad_cps.add(cp)
                disagreements.append((mode_name, cp, ctx_name, hf_one, cpp_one or []))
                break

    # 3. Verify NFC gate (has_nfc=True): NFC-inert scalars never fall back; non-NFC-inert scalars always do.
    for start in range(0, len(_ALL_SCALARS), 1024):
        chunk = [cp for cp in _ALL_SCALARS[start : start + 1024] if cls_table[cp] & BIT_NFC_INERT]
        if not chunk:
            continue
        joined = "".join(chr(cp) for cp in chunk)
        cpp_pieces = _cpp_scan(cpp_lib, scanner_mode, True, joined)
        if cpp_pieces is None:
            disagreements.append((mode_name, chunk[0], "nfc_inert_unexpected_fb", [], []))
            break
    non_nfc_samples = [cp for cp in _ALL_SCALARS if not (cls_table[cp] & BIT_NFC_INERT)]
    for cp in (*non_nfc_samples[:64], *non_nfc_samples[-64:]):
        if _cpp_scan(cpp_lib, scanner_mode, True, chr(cp)) is not None:
            disagreements.append((mode_name, cp, "non_nfc_missed_fb", [], []))
            break

    return len(_ALL_SCALARS), disagreements


def _compress_ranges(cls_table: list[int]) -> list[tuple[int, int, int]]:
    """Compress non-default codepoints into sorted disjoint ``(lo, hi, cls)`` intervals."""
    ranges: list[tuple[int, int, int]] = []
    cur_lo = -1
    cur_hi = -1
    cur_cls = CP_OTHER
    for cp in range(0x110000):
        cls = cls_table[cp]
        if cls == CP_OTHER:
            if cur_cls != CP_OTHER:
                ranges.append((cur_lo, cur_hi, cur_cls))
                cur_cls = CP_OTHER
        elif cls == cur_cls and cp == cur_hi + 1:
            cur_hi = cp
        else:
            if cur_cls != CP_OTHER:
                ranges.append((cur_lo, cur_hi, cur_cls))
            cur_lo = cp
            cur_hi = cp
            cur_cls = cls
    if cur_cls != CP_OTHER:
        ranges.append((cur_lo, cur_hi, cur_cls))
    return ranges


def _render_header(ranges: list[tuple[int, int, int]], tok_version: str, nfc_count: int) -> str:
    lines = [
        "// Auto-generated by scripts/before_training/generate_bpe_unicode_tables.py.",
        f"// Verified against tokenizers {tok_version} over all {len(_ALL_SCALARS)} Unicode scalar values.",
        f"// NFC-inert codepoints: {nfc_count}; compressed non-default ranges: {len(ranges)}.",
        "#pragma once",
        "",
        "#include <cstdint>",
        "",
        "enum : uint8_t {",
        "    BIT_A = 0x01u,",
        "    BIT_B = 0x02u,",
        "    BIT_L = 0x04u,",
        "    BIT_PUNCT = 0x08u,",
        "    BIT_NUM = 0x10u,",
        "    BIT_SPACE = 0x20u,",
        "    BIT_NFC_INERT = 0x40u,",
        "",
        "    CP_UPPER = BIT_A | BIT_L,",
        "    CP_LOWER = BIT_B | BIT_L,",
        "    CP_OTHER_LETTER = BIT_A | BIT_B | BIT_L,",
        "    CP_MARK = BIT_A | BIT_B | BIT_PUNCT,",
        "    CP_NUMBER = BIT_NUM,",
        "    CP_SPACE = BIT_SPACE,",
        "    CP_OTHER = BIT_PUNCT,",
        "",
        "    CP_UPPER_NFC = CP_UPPER | BIT_NFC_INERT,",
        "    CP_LOWER_NFC = CP_LOWER | BIT_NFC_INERT,",
        "    CP_OTHER_LETTER_NFC = CP_OTHER_LETTER | BIT_NFC_INERT,",
        "    CP_MARK_NFC = CP_MARK | BIT_NFC_INERT,",
        "    CP_NUMBER_NFC = CP_NUMBER | BIT_NFC_INERT,",
        "    CP_SPACE_NFC = CP_SPACE | BIT_NFC_INERT,",
        "    CP_OTHER_NFC = CP_OTHER | BIT_NFC_INERT,",
        "};",
        "",
        "struct UnicodeRange {",
        "    uint32_t lo;",
        "    uint32_t hi;",
        "    uint8_t cls;",
        "};",
        "",
        f"static constexpr uint32_t UNICODE_RANGE_COUNT = {len(ranges)}u;",
        "static constexpr UnicodeRange UNICODE_RANGES[] = {",
    ]
    row: list[str] = []
    for lo, hi, cls in ranges:
        row.append(f"{{0x{lo:X}u, 0x{hi:X}u, {_CLASS_NAMES[cls]}}}")
        if len(row) == 8:
            lines.append("    " + ", ".join(row) + ",")
            row = []
    if row:
        lines.append("    " + ", ".join(row) + ",")
    lines.append("};")
    lines.append("")
    return "\n".join(lines)


def build_classification_table() -> tuple[list[int], dict[str, object]]:
    """Build the full 0..0x10FFFF bitmask classification table from ``tokenizers`` and UCD NFC-inert rules."""
    tok_l = _probe_regex_class(r"\p{L}")
    tok_lu = _probe_regex_class(r"\p{Lu}")
    tok_lt = _probe_regex_class(r"\p{Lt}")
    tok_lm = _probe_regex_class(r"\p{Lm}")
    tok_lo = _probe_regex_class(r"\p{Lo}")
    tok_ll = _probe_regex_class(r"\p{Ll}")
    tok_m = _probe_regex_class(r"\p{M}")
    tok_n = _probe_regex_class(r"\p{N}")
    tok_s = _probe_regex_class(r"\s")
    fold_cps = _find_non_ascii_contraction_fold_cps()
    nfc_inert = _compute_nfc_inert_set()

    tok_u = tok_lu | tok_lt
    tok_o = tok_lm | tok_lo
    if tok_l != (tok_u | tok_ll | tok_o):
        raise RuntimeError(f"Unexpected \\p{{L}} partition mismatch: diff={len(tok_l ^ (tok_u | tok_ll | tok_o))}")

    disjoint_sets = (tok_u, tok_ll, tok_o, tok_m, tok_n, tok_s)
    for i, lhs in enumerate(disjoint_sets):
        for rhs in disjoint_sets[i + 1 :]:
            if lhs & rhs:
                raise RuntimeError(f"Unexpected Unicode class overlap: {len(lhs & rhs)} codepoints")

    if fold_cps != _EXPECTED_CONTRACTION_FOLDS:
        raise RuntimeError(
            f"Unexpected non-ASCII contraction case-fold set {[f'U+{cp:04X}' for cp in sorted(fold_cps)]}; "
            f"expected {[f'U+{cp:04X}' for cp in sorted(_EXPECTED_CONTRACTION_FOLDS)]}."
        )

    cls_table = [CP_OTHER] * 0x110000
    for cp in tok_u:
        cls_table[cp] = CP_UPPER
    for cp in tok_ll:
        cls_table[cp] = CP_LOWER
    for cp in tok_o:
        cls_table[cp] = CP_OTHER_LETTER
    for cp in tok_m:
        cls_table[cp] = CP_MARK
    for cp in tok_n:
        cls_table[cp] = CP_NUMBER
    for cp in tok_s:
        cls_table[cp] = CP_SPACE
    for cp in nfc_inert:
        cls_table[cp] |= BIT_NFC_INERT

    stats: dict[str, object] = {
        "total_scalars": len(_ALL_SCALARS),
        "tok_L": len(tok_l),
        "tok_Lu_Lt": len(tok_u),
        "tok_Ll": len(tok_ll),
        "tok_Lm_Lo": len(tok_o),
        "tok_M": len(tok_m),
        "tok_N": len(tok_n),
        "tok_S": len(tok_s),
        "non_ascii_contraction_folds": [f"U+{cp:04X}" for cp in sorted(fold_cps)],
        "nfc_inert": len(nfc_inert),
    }
    return cls_table, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and verify native BPE Unicode range tables.")
    parser.add_argument("--verify-cpp", action="store_true", help="Compile C++ scanners and verify them exhaustively.")
    parser.add_argument("--check", action="store_true", help="Do not write; fail if committed header differs.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cls_table, stats = build_classification_table()
    print(f"Probed tokenizers {tokenizers.__version__} in {time.perf_counter() - t0:.2f}s: {stats}")

    ranges = _compress_ranges(cls_table)
    nfc_count = sum(1 for c in cls_table if c & BIT_NFC_INERT)
    header_text = _render_header(ranges, tokenizers.__version__, nfc_count)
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
            f"Wrote {header_path.name} ({len(ranges)} ranges, {len(header_text)} bytes, {nfc_count} NFC-inert codepoints)."
        )

    if args.verify_cpp:
        cpp_lib = load_shared_library()
        total_disagreements = 0
        for mode_name, scanner_mode, pattern in _SCANNER_SPECS:
            t1 = time.perf_counter()
            checked_cpp, disagreements = _verify_scanner_mode(mode_name, scanner_mode, pattern, cls_table, cpp_lib)
            print(
                f"Compiled C++ {mode_name} scanner verification: checked={checked_cpp} scalars + "
                f"{len(_ADVERSARIAL_SCAN_PROBES)} probes, disagreements={len(disagreements)} "
                f"in {time.perf_counter() - t1:.2f}s"
            )
            if disagreements:
                total_disagreements += len(disagreements)
                for mname, cp, ctx, hf_p, our_p in disagreements[:20]:
                    cp_label = f"U+{cp:04X}" if cp >= 0 else "probe"
                    print(f"  CPP DISAGREE [{mname}] {cp_label} ({ctx}): hf={hf_p!r} vs cpp={our_p!r}")
        if total_disagreements:
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
