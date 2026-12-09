#include "bpe_internal.h"

namespace halo_bpe {

namespace {

enum ScanStatus : uint8_t {
    SCAN_NO_MATCH = 0u,
    SCAN_MATCH = 1u,
    SCAN_FALLBACK = 2u,
};

static inline ScanStatus try_o200k_a_star_b_plus(
    const uint8_t* s, uint32_t start, uint32_t end, uint32_t& out_end, uint32_t& out_a_end, bool has_nfc
) {
    uint32_t p = start;
    uint32_t last_b_end = 0u;
    while (p < end) {
        uint32_t cp = 0, clen = 0;
        uint8_t c = 0;
        if (!next_cp(s, p, end, cp, clen, c, has_nfc)) return SCAN_FALLBACK;
        if (c & BIT_A) {
            p += clen;
            if (c & BIT_B) last_b_end = p;
        } else if (c & BIT_B) {
            p += clen;
            if (!scan_run(s, p, end, BIT_B, has_nfc)) return SCAN_FALLBACK;
            out_end = p;
            return SCAN_MATCH;
        } else {
            break;
        }
    }
    if (last_b_end > 0u) {
        // Greedy A* scanned to the end of the A run, then backtracked to the last char in A & B.
        out_end = last_b_end;
        return SCAN_MATCH;
    }
    out_a_end = p;
    return SCAN_NO_MATCH;
}

template <bool AllowContraction, bool ThreeDigits>
static inline bool scan_next_piece_o200k_family(
    const uint8_t* s, uint32_t pos, uint32_t end, uint32_t& piece_end, bool has_nfc
) {
    uint32_t cp0 = 0, len0 = 0;
    uint8_t cls0 = 0;
    if (!next_cp(s, pos, end, cp0, len0, cls0, has_nfc)) return false;

    uint32_t p1 = pos + len0;
    bool is_pre0 = !(cls0 & (BIT_L | BIT_NUM)) && cp0 != '\r' && cp0 != '\n';

    if (is_pre0) {
        uint32_t m_end = 0u, a_end = p1;
        ScanStatus st = try_o200k_a_star_b_plus(s, p1, end, m_end, a_end, has_nfc);
        if (st == SCAN_FALLBACK) return false;
        if (st == SCAN_MATCH) {
            if constexpr (AllowContraction) {
                if (m_end < end && s[m_end] == '\'') m_end += match_contraction(s, m_end, end);
            }
            piece_end = m_end;
            return true;
        }
        // \p{M} is in both PRE and B: if taking PRE fails A* B+, PRE? backtracks to empty and B+ matches cp0.
        if (cls0 & BIT_B) {
            m_end = p1;
            if constexpr (AllowContraction) {
                if (m_end < end && s[m_end] == '\'') m_end += match_contraction(s, m_end, end);
            }
            piece_end = m_end;
            return true;
        }
        if (a_end > p1) {
            m_end = a_end;
            if constexpr (AllowContraction) {
                if (m_end < end && s[m_end] == '\'') m_end += match_contraction(s, m_end, end);
            }
            piece_end = m_end;
            return true;
        }
    } else if (cls0 & (BIT_A | BIT_B)) {
        uint32_t m_end = 0u, a_end = pos;
        ScanStatus st = try_o200k_a_star_b_plus(s, pos, end, m_end, a_end, has_nfc);
        if (st == SCAN_FALLBACK) return false;
        if (st == SCAN_MATCH) {
            if constexpr (AllowContraction) {
                if (m_end < end && s[m_end] == '\'') m_end += match_contraction(s, m_end, end);
            }
            piece_end = m_end;
            return true;
        }
        m_end = a_end;
        if constexpr (AllowContraction) {
            if (m_end < end && s[m_end] == '\'') m_end += match_contraction(s, m_end, end);
        }
        piece_end = m_end;
        return true;
    }

    if (cls0 & BIT_NUM) {
        uint32_t p = p1;
        if constexpr (ThreeDigits) {
            for (int cnt = 1; cnt < 3 && p < end; ++cnt) {
                uint32_t cp = 0, clen = 0;
                uint8_t c = 0;
                if (!next_cp(s, p, end, cp, clen, c, has_nfc)) return false;
                if (!(c & BIT_NUM)) break;
                p += clen;
            }
        }
        piece_end = p;
        return true;
    }

    bool have_c1 = false;
    uint32_t cp1 = 0, len1 = 0;
    uint8_t cls1 = 0;
    if (cp0 == ' ' && p1 < end) {
        if (!next_cp(s, p1, end, cp1, len1, cls1, has_nfc)) return false;
        have_c1 = true;
    }
    if ((cls0 & BIT_PUNCT) || (cp0 == ' ' && have_c1 && (cls1 & BIT_PUNCT))) {
        uint32_t p = (cls0 & BIT_PUNCT) ? p1 : (p1 + len1);
        if (!scan_run(s, p, end, BIT_PUNCT, has_nfc)) return false;
        while (p < end && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) {
            ++p;
        }
        piece_end = p;
        return true;
    }

    return scan_whitespace_piece(s, pos, p1, end, cp0, have_c1, cp1, len1, cls1, piece_end, has_nfc);
}

}  // namespace

uint8_t BpeEncoder::encode_doc_o200k(
    const uint8_t* data, uint32_t len, bool check_nfc, bool truncate, OutSink& sink
) {
    return encode_doc_with_scanner(
        *this, data, len, check_nfc, truncate, sink, scan_next_piece_o200k_family<true, true>
    );
}

uint8_t BpeEncoder::encode_doc_tekken(
    const uint8_t* data, uint32_t len, bool check_nfc, bool truncate, OutSink& sink
) {
    return encode_doc_with_scanner(
        *this, data, len, check_nfc, truncate, sink, scan_next_piece_o200k_family<false, false>
    );
}

int scan_debug_o200k(
    const uint8_t* data,
    uint32_t len,
    const uint32_t** out_offsets,
    uint32_t* out_num,
    uint8_t* out_fb,
    bool has_nfc
) {
    return scan_debug_with_scanner(
        data, len, out_offsets, out_num, out_fb, has_nfc, scan_next_piece_o200k_family<true, true>
    );
}

int scan_debug_tekken(
    const uint8_t* data,
    uint32_t len,
    const uint32_t** out_offsets,
    uint32_t* out_num,
    uint8_t* out_fb,
    bool has_nfc
) {
    return scan_debug_with_scanner(
        data, len, out_offsets, out_num, out_fb, has_nfc, scan_next_piece_o200k_family<false, false>
    );
}

}  // namespace halo_bpe
