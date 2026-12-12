#include "bpe_internal.h"

namespace halo_bpe {

namespace {

static inline bool scan_next_piece_qwen2(
    const uint8_t* s, uint32_t pos, uint32_t end, uint32_t& piece_end, bool has_nfc
) {
    uint32_t cp0 = 0, len0 = 0;
    uint8_t cls0 = 0;
    if (!next_cp(s, pos, end, cp0, len0, cls0, has_nfc)) return false;

    if (cp0 == '\'') {
        uint32_t cl = match_contraction(s, pos, end);
        if (cl > 0u) {
            piece_end = pos + cl;
            return true;
        }
    }

    if (cls0 & BIT_L) {
        uint32_t p = pos + len0;
        if (!scan_run(s, p, end, BIT_L, has_nfc)) return false;
        piece_end = p;
        return true;
    }

    if (cls0 & BIT_NUM) {
        piece_end = pos + len0;
        return true;
    }

    uint32_t p1 = pos + len0;
    bool have_c1 = false;
    uint32_t cp1 = 0, len1 = 0;
    uint8_t cls1 = 0;
    if (cp0 != '\r' && cp0 != '\n' && p1 < end) {
        if (!next_cp(s, p1, end, cp1, len1, cls1, has_nfc)) return false;
        have_c1 = true;
        if (cls1 & BIT_L) {
            uint32_t p = p1 + len1;
            if (!scan_run(s, p, end, BIT_L, has_nfc)) return false;
            piece_end = p;
            return true;
        }
    }

    if ((cls0 & BIT_PUNCT) || (cp0 == ' ' && have_c1 && (cls1 & BIT_PUNCT))) {
        uint32_t p = (cls0 & BIT_PUNCT) ? p1 : (p1 + len1);
        if (!scan_run(s, p, end, BIT_PUNCT, has_nfc)) return false;
        while (p < end && (s[p] == '\r' || s[p] == '\n')) {
            ++p;
        }
        piece_end = p;
        return true;
    }

    return scan_whitespace_piece(s, pos, p1, end, cp0, have_c1, cp1, len1, cls1, piece_end, has_nfc);
}

}  // namespace

uint8_t BpeEncoder::encode_doc_qwen2(
    const uint8_t* data, uint32_t len, bool check_nfc, bool truncate, OutSink& sink
) {
    return encode_doc_with_scanner(*this, data, len, check_nfc, truncate, sink, scan_next_piece_qwen2);
}

int scan_debug_qwen2(
    const uint8_t* data,
    uint32_t len,
    const uint32_t** out_offsets,
    uint32_t* out_num,
    uint8_t* out_fb,
    bool has_nfc
) {
    return scan_debug_with_scanner(data, len, out_offsets, out_num, out_fb, has_nfc, scan_next_piece_qwen2);
}

}  // namespace halo_bpe
