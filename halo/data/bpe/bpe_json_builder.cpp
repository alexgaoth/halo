#include "bpe_json_internal.h"

namespace halo_bpe {

namespace {

static void build_gpt2_cp_to_byte(uint16_t tbl[512]) {
    for (int i = 0; i < 512; ++i) tbl[i] = 0xFFFFu;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        bool direct = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xFF && b != 0xAD);
        tbl[direct ? b : (256 + extra++)] = (uint16_t)b;
    }
}

static bool decode_gpt2_utf8(
    const uint8_t* s, uint32_t len, const uint16_t tbl[512], Buf<uint8_t>& out, uint32_t& out_len
) {
    out.clear();
    uint32_t pos = 0;
    while (pos < len) {
        uint8_t b0 = s[pos];
        uint32_t cp = 0;
        if (b0 < 0x80u) {
            cp = b0;
            pos += 1u;
        } else if ((b0 & 0xE0u) == 0xC0u) {
            if (pos + 1u >= len || (s[pos + 1u] & 0xC0u) != 0x80u) return false;
            cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(s[pos + 1u] & 0x3Fu);
            if (cp < 0x80u) return false;
            pos += 2u;
        } else {
            return false;
        }
        if (cp >= 512u) return false;
        uint16_t bv = tbl[cp];
        if (bv == 0xFFFFu) return false;
        if (!out.push_back((uint8_t)bv)) return false;
    }
    out_len = (uint32_t)out.len;
    return true;
}

}  // namespace

bool parse_merges_array(
    JsonParser& jp,
    const VocabStrMap& vmap,
    Buf<uint8_t>& scratch,
    Buf<uint8_t>& cat,
    Buf<int32_t>& merge_left,
    Buf<int32_t>& merge_right,
    Buf<int32_t>& merge_out,
    CharSpSplitInfo& split_info
) {
    merge_left.clear();
    merge_right.clear();
    merge_out.clear();
    split_info = CharSpSplitInfo{};
    return jp.parse_array("malformed BPE merges", [&]() -> bool {
        jp.skip_ws();
        if (jp.p >= jp.end) return jp.fail("malformed JSON: unexpected end of merges");
        scratch.clear();
        const uint8_t* lptr = nullptr;
        const uint8_t* rptr = nullptr;
        uint32_t llen = 0;
        uint32_t rlen = 0;
        if (*jp.p == '"') {
            size_t soff = 0;
            uint32_t slen = 0;
            if (!jp.read_string(scratch, soff, slen)) return false;
            const uint8_t* base = scratch.data + soff;
            const uint8_t* sp = static_cast<const uint8_t*>(std::memchr(base, ' ', slen));
            if (!sp) return jp.fail("malformed BPE merge string");
            llen = (uint32_t)(sp - base);
            rlen = slen - llen - 1u;
            if (rlen > 0u && std::memchr(sp + 1, ' ', rlen) != nullptr) {
                return jp.fail("malformed BPE merge string");
            }
            lptr = base;
            rptr = sp + 1;
        } else if (*jp.p == '[') {
            ++jp.p;
            size_t loff = 0, roff = 0;
            if (!jp.read_str_val(scratch, loff, llen, "malformed BPE merge entry")) return false;
            if (!jp.consume(',')) return jp.fail("malformed BPE merge entry");
            if (!jp.read_str_val(scratch, roff, rlen, "malformed BPE merge entry")) return false;
            if (!jp.consume(']')) return jp.fail("malformed BPE merge entry");
            lptr = scratch.data + loff;
            rptr = scratch.data + roff;
        } else {
            return jp.fail("malformed BPE merge entry");
        }
        if (llen == 0u || rlen == 0u) return jp.fail("empty BPE merge half");
        if (!split_info.disabled) {
            uint8_t bv = 0u;
            if (llen == 6u && lptr[0] == '<' && parse_byte_fallback_token(lptr, llen, bv)) {
                split_info.disabled = true;
            } else if (rlen >= 3u && rptr[0] == 0xE2u && rptr[1] == 0x96u && rptr[2] == 0x81u) {
                uint32_t pos = 0u;
                uint32_t last_cp = 0u;
                bool ok = true;
                while (pos < llen) {
                    uint32_t cp = 0u, clen = 0u;
                    if (!decode_utf8(lptr, pos, llen, cp, clen)) {
                        ok = false;
                        break;
                    }
                    last_cp = cp;
                    pos += clen;
                }
                if (!ok) {
                    split_info.disabled = true;
                } else if (last_cp != 0x2581u) {
                    split_info.add(last_cp);
                }
            }
        }
        int32_t lid = 0, rid = 0, mid = 0;
        if (!vmap.find(lptr, llen, lid) || !vmap.find(rptr, rlen, rid)) {
            return jp.fail("merge references token absent from vocab");
        }
        cat.clear();
        if (!cat.append(lptr, llen) || !cat.append(rptr, rlen)) return jp.fail("allocation failed");
        if (cat.len > UINT32_MAX || !vmap.find(cat.data, (uint32_t)cat.len, mid)) {
            return jp.fail("merge result absent from vocab");
        }
        if (!merge_left.push_back(lid) || !merge_right.push_back(rid) || !merge_out.push_back(mid)) {
            return jp.fail("allocation failed");
        }
        return true;
    });
}

bool parse_vocab(JsonParser& jp, VocabStrMap& vmap) {
    if (!jp.consume('{')) return jp.fail("malformed BPE vocab");
    uint32_t init_cap = ((size_t)(jp.end - jp.p) < (1u << 17)) ? (1u << 11) : (1u << 18);
    if (!vmap.init(init_cap)) return jp.fail("allocation failed");
    if (jp.consume('}')) return true;
    while (true) {
        size_t koff = 0;
        uint32_t klen = 0;
        if (!jp.read_string(vmap.arena, koff, klen)) return jp.fail("malformed JSON: expected vocab key");
        if (koff > UINT32_MAX) return jp.fail("vocab arena overflow");
        if (!jp.consume(':')) return jp.fail("malformed JSON: expected ':'");
        int32_t tid = 0;
        if (!jp.read_nonneg_int32(tid)) {
            return jp.has_err ? false : jp.fail("malformed BPE vocab token id");
        }
        if (!vmap.insert_ref((uint32_t)koff, klen, tid)) return jp.fail("allocation failed");
        if (jp.consume(',')) continue;
        if (jp.consume('}')) return true;
        return jp.fail("malformed JSON: expected ',' or '}'");
    }
}


bool extract_char_vocab_tables(
    JsonParser& jp,
    const VocabStrMap& vmap,
    int32_t byte_ids[256],
    Buf<int32_t>& bmp_ids,
    Buf<uint32_t>& astral_cps,
    Buf<int32_t>& astral_ids
) {
    if (!bmp_ids.resize(65536u)) return jp.fail("allocation failed");
    for (uint32_t i = 0; i < 65536u; ++i) bmp_ids.data[i] = -1;
    for (uint32_t i = 0; i < vmap.cap; ++i) {
        const VocabSlot& sl = vmap.slots[i];
        if (sl.hash_tag == 0u || sl.key_len == 0u) continue;
        const uint8_t* kptr = vmap.arena.data + sl.key_off;
        uint8_t bv = 0;
        if (parse_byte_fallback_token(kptr, sl.key_len, bv)) {
            byte_ids[bv] = sl.token_id;
            continue;
        }
        uint32_t cp = 0, clen = 0;
        if (decode_utf8(kptr, 0u, sl.key_len, cp, clen) && clen == sl.key_len) {
            if (cp < 65536u) {
                bmp_ids.data[cp] = sl.token_id;
            } else if (!astral_cps.push_back(cp) || !astral_ids.push_back(sl.token_id)) {
                return jp.fail("allocation failed");
            }
        }
    }
    return true;
}

bool extract_byte_vocab_tables(
    JsonParser& jp,
    const VocabStrMap& vmap,
    bool ignore_merges,
    int32_t byte_ids[256],
    Buf<uint8_t>& vocab_raw,
    Buf<uint32_t>& vocab_offsets,
    Buf<int32_t>& vocab_ids
) {
    uint16_t cp_to_byte[512];
    build_gpt2_cp_to_byte(cp_to_byte);
    Buf<uint8_t> dec;
    if (ignore_merges && !vocab_offsets.push_back(0u)) return jp.fail("allocation failed");
    for (uint32_t i = 0; i < vmap.cap; ++i) {
        const VocabSlot& sl = vmap.slots[i];
        if (sl.hash_tag == 0u) continue;
        uint32_t dlen = 0;
        if (!decode_gpt2_utf8(vmap.arena.data + sl.key_off, sl.key_len, cp_to_byte, dec, dlen)) continue;
        if (dlen == 1u) {
            byte_ids[dec.data[0]] = sl.token_id;
        } else if (ignore_merges && dlen > 1u) {
            if (vocab_raw.len + (size_t)dlen > 0xFFFFFFFFull) return jp.fail("vocab payload exceeds uint32");
            if (!vocab_raw.append(dec.data, dlen) ||
                !vocab_offsets.push_back((uint32_t)vocab_raw.len) || !vocab_ids.push_back(sl.token_id)) {
                return jp.fail("allocation failed");
            }
        }
    }
    return true;
}

}  // namespace halo_bpe
