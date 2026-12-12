#include "bpe_internal.h"

namespace halo_bpe {

namespace {

static inline bool decode_char_syms(
    const BpeTables* t, const uint8_t* ptr, uint32_t len, int32_t* syms, uint32_t& out_n
) {
    const int32_t* bmp = t->bmp_token_ids;
    const int32_t* byte_ids = t->byte_token_ids;
    uint32_t n = 0u;
    uint32_t pos = 0u;
    while (pos < len) {
        uint8_t b0 = ptr[pos];
        if (__builtin_expect(b0 < 0x80u, 1)) {
            int32_t tid = bmp[b0];
            syms[n++] = (tid >= 0) ? tid : byte_ids[b0];
            ++pos;
        } else {
            uint32_t cp = 0u, clen = 0u;
            if (!decode_utf8(ptr, pos, len, cp, clen)) return false;
            int32_t tid = (cp < 65536u) ? bmp[cp] : lookup_astral(t, cp);
            if (tid >= 0) {
                syms[n++] = tid;
            } else {
                for (uint32_t k = 0; k < clen; ++k) {
                    syms[n++] = byte_ids[ptr[pos + k]];
                }
            }
            pos += clen;
        }
    }
    out_n = n;
    return true;
}

__attribute__((noinline)) uint32_t bpe_small_char(const BpeTables* t, int32_t* syms, uint32_t n) {
    if (n <= 1u) return n;
    uint32_t ranks[kSmallPieceLimit];
    int32_t merged[kSmallPieceLimit];
    for (uint32_t i = 0; i + 1u < n; ++i) {
        uint32_t r = UINT32_MAX;
        int32_t m = -1;
        if (lookup_merge(t, syms[i], syms[i + 1u], r, m)) {
            ranks[i] = r;
            merged[i] = m;
        } else {
            ranks[i] = UINT32_MAX;
        }
    }
    while (n > 1u) {
        uint32_t best_rank = UINT32_MAX;
        uint32_t best_i = 0;
        uint32_t pairs = n - 1u;
        for (uint32_t i = 0; i < pairs; ++i) {
            if (ranks[i] < best_rank) {
                best_rank = ranks[i];
                best_i = i;
            }
        }
        if (best_rank == UINT32_MAX) break;

        syms[best_i] = merged[best_i];
        --n;
        uint32_t tail_syms = n - (best_i + 1u);
        if (tail_syms > 0u) {
            std::memmove(syms + best_i + 1u, syms + best_i + 2u, tail_syms * sizeof(int32_t));
        }
        if (best_i + 1u < n) {
            uint32_t tail_pairs = (n - 1u) - (best_i + 1u);
            if (tail_pairs > 0u) {
                std::memmove(ranks + best_i + 1u, ranks + best_i + 2u, tail_pairs * sizeof(uint32_t));
                std::memmove(merged + best_i + 1u, merged + best_i + 2u, tail_pairs * sizeof(int32_t));
            }
            uint32_t r = UINT32_MAX;
            int32_t m = -1;
            if (lookup_merge(t, syms[best_i], syms[best_i + 1u], r, m)) {
                ranks[best_i] = r;
                merged[best_i] = m;
            } else {
                ranks[best_i] = UINT32_MAX;
            }
        }
        if (best_i > 0u) {
            uint32_t r = UINT32_MAX;
            int32_t m = -1;
            if (lookup_merge(t, syms[best_i - 1u], syms[best_i], r, m)) {
                ranks[best_i - 1u] = r;
                merged[best_i - 1u] = m;
            } else {
                ranks[best_i - 1u] = UINT32_MAX;
            }
        }
    }
    return n;
}

static inline bool bpe_large_char_from_syms(BpeEncoder& enc, uint32_t n_syms) {
    if (!run_heap_merges(enc, n_syms)) return false;
    enc.scratch_piece_ids.clear();
    const int32_t* syms = enc.scratch_syms.data;
    const uint32_t* nxt_arr = enc.scratch_next.data;
    for (uint32_t i = 0; i != UINT32_MAX; i = nxt_arr[i]) {
        if (!enc.scratch_piece_ids.push_back(syms[i])) {
            enc.oom = true;
            return false;
        }
    }
    return true;
}

__attribute__((noinline)) void encode_piece_char(
    BpeEncoder& enc, const uint8_t* ptr, uint32_t len, OutSink& out
) {
    const BpeTables* t = enc.tables;
    if (len == 1u) {
        int32_t tid = t->bmp_token_ids[ptr[0]];
        if (!out.push_back((tid >= 0) ? tid : t->byte_token_ids[ptr[0]])) enc.oom = true;
        return;
    }
    if (len == 2u && ptr[0] < 0x80u && ptr[1] < 0x80u) {
        int32_t t0 = t->bmp_token_ids[ptr[0]];
        int32_t t1 = t->bmp_token_ids[ptr[1]];
        int32_t s0 = (t0 >= 0) ? t0 : t->byte_token_ids[ptr[0]];
        int32_t s1 = (t1 >= 0) ? t1 : t->byte_token_ids[ptr[1]];
        uint32_t r = 0;
        int32_t m = 0;
        if (lookup_merge(t, s0, s1, r, m)) {
            if (!out.push_back(m)) enc.oom = true;
        } else {
            int32_t pair[2] = {s0, s1};
            if (!out.append(pair, 2u)) enc.oom = true;
        }
        return;
    }
    if (__builtin_expect(len <= kCacheMaxWordLen, 1)) {
        uint64_t h = hash_bytes(ptr, len);
        uint32_t idx = (uint32_t)(h & kCacheMask);
        uint32_t tag = (uint32_t)(h >> 32);
        if (tag == 0u) tag = 1u;

        while (true) {
            const CacheSlot& slot = enc.cache_slots[idx];
            if (slot.hash_tag == 0u) break;
            if (slot.hash_tag == tag && slot.key_len == len &&
                std::memcmp(enc.cache_keys.data + slot.key_off, ptr, len) == 0) {
                if (!out.append(enc.cache_ids.data + slot.ids_off, slot.ids_len)) enc.oom = true;
                return;
            }
            idx = (idx + 1u) & kCacheMask;
        }

        int32_t tmp[kSmallPieceLimit];
        const int32_t* piece_ids = nullptr;
        uint32_t n_out = 0;
        if (len <= kSmallPieceLimit) {
            uint32_t n_syms = 0u;
            decode_char_syms(t, ptr, len, tmp, n_syms);
            n_out = bpe_small_char(t, tmp, n_syms);
            piece_ids = tmp;
        } else {
            if (!enc.scratch_syms.resize(len)) {
                enc.oom = true;
                return;
            }
            uint32_t n_syms = 0u;
            decode_char_syms(t, ptr, len, enc.scratch_syms.data, n_syms);
            if (n_syms <= kSmallPieceLimit) {
                n_out = bpe_small_char(t, enc.scratch_syms.data, n_syms);
                piece_ids = enc.scratch_syms.data;
            } else {
                if (!bpe_large_char_from_syms(enc, n_syms)) return;
                piece_ids = enc.scratch_piece_ids.data;
                n_out = (uint32_t)enc.scratch_piece_ids.len;
            }
        }

        if (enc.cache_entries < kCacheMaxEntries) {
            uint32_t key_off = (uint32_t)enc.cache_keys.len;
            uint32_t ids_off = (uint32_t)enc.cache_ids.len;
            if (!enc.cache_keys.append(ptr, len) || !enc.cache_ids.append(piece_ids, n_out)) {
                enc.cache_keys.len = key_off;
                enc.cache_ids.len = ids_off;
                enc.oom = true;
                return;
            }
            enc.cache_slots[idx] = CacheSlot{tag, key_off, ids_off, (uint16_t)len, (uint16_t)n_out};
            ++enc.cache_entries;
        }

        if (!out.append(piece_ids, n_out)) enc.oom = true;
        return;
    }

    if (!enc.scratch_syms.resize(len)) {
        enc.oom = true;
        return;
    }
    uint32_t n_syms = 0u;
    decode_char_syms(t, ptr, len, enc.scratch_syms.data, n_syms);
    if (n_syms <= kSmallPieceLimit) {
        uint32_t n_out = bpe_small_char(t, enc.scratch_syms.data, n_syms);
        if (!out.append(enc.scratch_syms.data, n_out)) enc.oom = true;
        return;
    }
    if (!bpe_large_char_from_syms(enc, n_syms)) return;
    if (!out.append(enc.scratch_piece_ids.data, enc.scratch_piece_ids.len)) enc.oom = true;
}

static inline bool char_sp_is_unsafe_left(const BpeTables* t, uint32_t cp) {
    if (__builtin_expect(cp < 65536u, 1)) {
        return ((t->char_sp_unsafe_bmp[cp >> 6] >> (cp & 63u)) & 1u) != 0u;
    }
    for (uint32_t i = 0; i < t->char_sp_unsafe_astral_len; ++i) {
        if (t->char_sp_unsafe_astral[i] == cp) return true;
    }
    return false;
}

static inline bool scan_next_piece_char_sp(
    const BpeTables* t, const uint8_t* s, uint32_t pos, uint32_t end, uint32_t& piece_end
) {
    uint32_t prev_cp = 0u;
    uint32_t clen0 = 0u;
    uint8_t b0 = s[pos];
    if (__builtin_expect(b0 < 0x80u, 1)) {
        prev_cp = b0;
        clen0 = 1u;
    } else {
        if (!decode_utf8(s, pos, end, prev_cp, clen0)) return false;
    }
    bool prev_is_sp = (prev_cp == ' ' || prev_cp == 0x2581u);
    pos += clen0;
    while (pos < end) {
        uint8_t b = s[pos];
        if (__builtin_expect(b < 0x80u, 1)) {
            if (b == ' ') {
                if (!prev_is_sp && !char_sp_is_unsafe_left(t, prev_cp)) {
                    piece_end = pos;
                    return true;
                }
                prev_is_sp = true;
            } else {
                prev_is_sp = false;
            }
            prev_cp = b;
            ++pos;
        } else {
            uint32_t cp = 0u, clen = 0u;
            if (!decode_utf8(s, pos, end, cp, clen)) return false;
            if (cp == 0x2581u) {
                if (!prev_is_sp && !char_sp_is_unsafe_left(t, prev_cp)) {
                    piece_end = pos;
                    return true;
                }
                prev_is_sp = true;
            } else {
                prev_is_sp = false;
            }
            prev_cp = cp;
            pos += clen;
        }
    }
    piece_end = end;
    return true;
}

}  // namespace

uint8_t BpeEncoder::encode_doc_char_sp(
    const uint8_t* data, uint32_t len, bool truncate, OutSink& sink
) {
    if (len == 0u) return 0u;
    const BpeTables* t = this->tables;
    if (t->contains_added_token(data, len)) return FALLBACK_HF;

    if (t->char_sp_split_enabled) {
        size_t doc_start = sink.current_len();
        uint32_t pos = 0u;
        while (pos < len) {
            if (__builtin_expect(truncate && sink.len >= sink.doc_limit, 0)) {
                if (!validate_remaining_tail(data, pos, len, false)) {
                    sink.rewind(doc_start);
                    return FALLBACK_HF;
                }
                return 0u;
            }
            uint32_t piece_end = 0u;
            if (!scan_next_piece_char_sp(t, data, pos, len, piece_end)) {
                sink.rewind(doc_start);
                return FALLBACK_HF;
            }
            encode_piece_char(*this, data + pos, piece_end - pos, sink);
            if (__builtin_expect(this->oom, 0)) {
                sink.rewind(doc_start);
                return FALLBACK_HF;
            }
            pos = piece_end;
        }
        return 0u;
    }

    if (!this->scratch_syms.resize(len)) {
        this->oom = true;
        return FALLBACK_HF;
    }
    uint32_t n = 0u;
    if (!decode_char_syms(t, data, len, this->scratch_syms.data, n)) return FALLBACK_HF;

    if (n == 0u || (!sink.grow && sink.len >= sink.doc_limit)) return 0u;
    if (n == 1u) {
        if (!sink.push_back(this->scratch_syms.data[0])) {
            this->oom = true;
            return FALLBACK_HF;
        }
        return 0u;
    }
    if (!run_heap_merges(*this, n)) return FALLBACK_HF;

    size_t doc_start = sink.current_len();
    const int32_t* syms = this->scratch_syms.data;
    const uint32_t* nxt_arr = this->scratch_next.data;
    for (uint32_t i = 0; i != UINT32_MAX; i = nxt_arr[i]) {
        if (!sink.grow && sink.len >= sink.doc_limit) break;
        if (!sink.push_back(syms[i])) {
            this->oom = true;
            sink.rewind(doc_start);
            return FALLBACK_HF;
        }
    }
    return 0u;
}

}  // namespace halo_bpe
