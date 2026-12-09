#include "bpe_internal.h"

namespace halo_bpe {

namespace {

constexpr uint32_t kCacheMask = kCacheSize - 1u;
constexpr uint32_t kCacheMaxEntries = 160000u;
constexpr uint32_t kCacheMaxWordLen = 128u;
constexpr uint32_t kSmallPieceLimit = 64u;

static inline bool heap_less(const HeapItem& a, const HeapItem& b) {
    return a.rank < b.rank || (a.rank == b.rank && a.pos < b.pos);
}

static inline bool lookup_vocab(const BpeTables* t, const uint8_t* ptr, uint32_t len, int32_t& out_id) {
    uint64_t h = hash_bytes(ptr, len);
    uint32_t idx = (uint32_t)(h & t->vocab_mask);
    uint32_t tag = (uint32_t)(h >> 32);
    if (tag == 0u) tag = 1u;
    while (true) {
        const VocabSlot& slot = t->vocab_table[idx];
        if (slot.hash_tag == 0u) return false;
        if (slot.hash_tag == tag && slot.key_len == len &&
            std::memcmp(t->vocab_keys.data + slot.key_off, ptr, len) == 0) {
            out_id = slot.token_id;
            return true;
        }
        idx = (idx + 1u) & t->vocab_mask;
    }
}

static inline int32_t lookup_astral(const BpeTables* t, uint32_t cp) {
    if (!t->astral_table) return -1;
    uint32_t idx = hash_cp(cp) & t->astral_mask;
    while (true) {
        const AstralSlot& slot = t->astral_table[idx];
        if (slot.cp == cp) return slot.token_id;
        if (slot.cp == 0u) return -1;
        idx = (idx + 1u) & t->astral_mask;
    }
}

static inline bool lookup_merge(
    const BpeTables* t, int32_t left, int32_t right, uint32_t& out_rank, int32_t& out_merged
) {
    uint64_t key = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    uint32_t idx = (uint32_t)hash_pair(key, t->merge_shift);
    while (true) {
        const MergeSlot& slot = t->merge_table[idx];
        if (slot.key == key) {
            out_rank = slot.rank;
            out_merged = slot.merged_id;
            return true;
        }
        if (slot.key == kEmptyMergeKey) return false;
        idx = (idx + 1u) & t->merge_mask;
    }
}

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

static inline bool heap_push(BpeEncoder& enc, const HeapItem& item) {
    if (!enc.scratch_heap.push_back(item)) {
        enc.oom = true;
        return false;
    }
    size_t i = enc.scratch_heap.len - 1u;
    HeapItem* h = enc.scratch_heap.data;
    while (i > 0u) {
        size_t parent = (i - 1u) >> 1;
        if (!heap_less(h[i], h[parent])) break;
        HeapItem tmp = h[parent];
        h[parent] = h[i];
        h[i] = tmp;
        i = parent;
    }
    return true;
}

static inline void heap_sift_down(HeapItem* h, size_t n, size_t i) {
    HeapItem item = h[i];
    while (true) {
        size_t l = (i << 1) + 1u;
        if (l >= n) break;
        size_t r = l + 1u;
        size_t smallest = i;
        if (heap_less(h[l], item)) smallest = l;
        if (r < n && heap_less(h[r], smallest == i ? item : h[l])) smallest = r;
        if (smallest == i) break;
        h[i] = h[smallest];
        i = smallest;
    }
    h[i] = item;
}

static inline void heapify(BpeEncoder& enc) {
    size_t n = enc.scratch_heap.len;
    if (n <= 1u) return;
    HeapItem* h = enc.scratch_heap.data;
    for (size_t i = n >> 1; i > 0u; --i) {
        heap_sift_down(h, n, i - 1u);
    }
}

static inline HeapItem heap_pop(BpeEncoder& enc) {
    HeapItem* h = enc.scratch_heap.data;
    HeapItem top = h[0];
    size_t n = --enc.scratch_heap.len;
    if (n > 0u) {
        h[0] = h[n];
        heap_sift_down(h, n, 0u);
    }
    return top;
}

static inline bool run_heap_merges(BpeEncoder& enc, uint32_t n) {
    const BpeTables* t = enc.tables;
    if (!enc.scratch_prev.resize(n) || !enc.scratch_next.resize(n)) {
        enc.oom = true;
        return false;
    }
    enc.scratch_heap.clear();
    int32_t* syms = enc.scratch_syms.data;
    uint32_t* prv_arr = enc.scratch_prev.data;
    uint32_t* nxt_arr = enc.scratch_next.data;

    for (uint32_t i = 0; i < n; ++i) {
        prv_arr[i] = (i == 0u) ? UINT32_MAX : (i - 1u);
        nxt_arr[i] = (i + 1u == n) ? UINT32_MAX : (i + 1u);
    }
    for (uint32_t i = 0; i + 1u < n; ++i) {
        uint32_t r = 0;
        int32_t m = 0;
        if (lookup_merge(t, syms[i], syms[i + 1u], r, m)) {
            if (!enc.scratch_heap.push_back(HeapItem{r, i, syms[i], syms[i + 1u], m})) {
                enc.oom = true;
                return false;
            }
        }
    }
    heapify(enc);

    while (enc.scratch_heap.len > 0u) {
        HeapItem top = heap_pop(enc);
        uint32_t pos = top.pos;
        int32_t lsym = syms[pos];
        if (lsym != top.left_sym) continue;
        uint32_t nxt = nxt_arr[pos];
        if (nxt == UINT32_MAX || syms[nxt] != top.right_sym) continue;

        syms[pos] = top.merged_id;
        syms[nxt] = -1;
        uint32_t nnxt = nxt_arr[nxt];
        nxt_arr[pos] = nnxt;
        if (nnxt != UINT32_MAX) prv_arr[nnxt] = pos;

        uint32_t prv = prv_arr[pos];
        if (prv != UINT32_MAX) {
            uint32_t r = 0;
            int32_t m = 0;
            if (lookup_merge(t, syms[prv], top.merged_id, r, m)) {
                if (!heap_push(enc, HeapItem{r, prv, syms[prv], top.merged_id, m})) return false;
            }
        }
        if (nnxt != UINT32_MAX) {
            uint32_t r = 0;
            int32_t m = 0;
            if (lookup_merge(t, top.merged_id, syms[nnxt], r, m)) {
                if (!heap_push(enc, HeapItem{r, pos, top.merged_id, syms[nnxt], m})) return false;
            }
        }
    }
    return true;
}

__attribute__((noinline)) void bpe_small(
    const BpeTables* t, const uint8_t* ptr, uint32_t len, int32_t* dst, uint32_t& dst_len
) {
    int32_t syms[kSmallPieceLimit];
    uint32_t ranks[kSmallPieceLimit];
    int32_t merged[kSmallPieceLimit];

    uint32_t n = len;
    for (uint32_t i = 0; i < n; ++i) syms[i] = t->byte_token_ids[ptr[i]];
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

    std::memcpy(dst, syms, n * sizeof(int32_t));
    dst_len = n;
}

__attribute__((noinline)) void bpe_large(BpeEncoder& enc, const uint8_t* ptr, uint32_t len) {
    const BpeTables* t = enc.tables;
    if (!enc.scratch_syms.resize(len)) {
        enc.oom = true;
        return;
    }
    int32_t* syms = enc.scratch_syms.data;
    for (uint32_t i = 0; i < len; ++i) syms[i] = t->byte_token_ids[ptr[i]];
    if (!run_heap_merges(enc, len)) return;

    enc.scratch_piece_ids.clear();
    const uint32_t* nxt_arr = enc.scratch_next.data;
    for (uint32_t i = 0; i != UINT32_MAX; i = nxt_arr[i]) {
        if (!enc.scratch_piece_ids.push_back(syms[i])) {
            enc.oom = true;
            return;
        }
    }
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

__attribute__((noinline)) uint8_t encode_doc_char_sp(
    BpeEncoder& enc, const uint8_t* data, uint32_t len, bool truncate, OutSink& sink
) {
    if (len == 0u) return 0u;
    const BpeTables* t = enc.tables;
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
            encode_piece_char(enc, data + pos, piece_end - pos, sink);
            if (__builtin_expect(enc.oom, 0)) {
                sink.rewind(doc_start);
                return FALLBACK_HF;
            }
            pos = piece_end;
        }
        return 0u;
    }

    if (!enc.scratch_syms.resize(len)) {
        enc.oom = true;
        return FALLBACK_HF;
    }
    uint32_t n = 0u;
    if (!decode_char_syms(t, data, len, enc.scratch_syms.data, n)) return FALLBACK_HF;

    if (n == 0u || (!sink.grow && sink.len >= sink.doc_limit)) return 0u;
    if (n == 1u) {
        if (!sink.push_back(enc.scratch_syms.data[0])) {
            enc.oom = true;
            return FALLBACK_HF;
        }
        return 0u;
    }
    if (!run_heap_merges(enc, n)) return FALLBACK_HF;

    size_t doc_start = sink.current_len();
    const int32_t* syms = enc.scratch_syms.data;
    const uint32_t* nxt_arr = enc.scratch_next.data;
    for (uint32_t i = 0; i != UINT32_MAX; i = nxt_arr[i]) {
        if (!sink.grow && sink.len >= sink.doc_limit) break;
        if (!sink.push_back(syms[i])) {
            enc.oom = true;
            sink.rewind(doc_start);
            return FALLBACK_HF;
        }
    }
    return 0u;
}

}  // namespace

__attribute__((noinline)) void BpeEncoder::encode_piece(const uint8_t* ptr, uint32_t len, OutSink& out) {
    const BpeTables* t = tables;
    if (len == 1u) {
        if (!out.push_back(t->byte_token_ids[ptr[0]])) oom = true;
        return;
    }
    if (t->ignore_merges && t->vocab_table) {
        int32_t vid = 0;
        if (lookup_vocab(t, ptr, len, vid)) {
            if (!out.push_back(vid)) oom = true;
            return;
        }
    }
    if (len == 2u) {
        int32_t b0 = t->byte_token_ids[ptr[0]];
        int32_t b1 = t->byte_token_ids[ptr[1]];
        uint32_t r = 0;
        int32_t m = 0;
        if (lookup_merge(t, b0, b1, r, m)) {
            if (!out.push_back(m)) oom = true;
        } else {
            int32_t pair[2] = {b0, b1};
            if (!out.append(pair, 2u)) oom = true;
        }
        return;
    }
    if (__builtin_expect(len <= kCacheMaxWordLen, 1)) {
        uint64_t h = hash_bytes(ptr, len);
        uint32_t idx = (uint32_t)(h & kCacheMask);
        uint32_t tag = (uint32_t)(h >> 32);
        if (tag == 0u) tag = 1u;

        while (true) {
            const CacheSlot& slot = cache_slots[idx];
            if (slot.hash_tag == 0u) break;
            if (slot.hash_tag == tag && slot.key_len == len &&
                std::memcmp(cache_keys.data + slot.key_off, ptr, len) == 0) {
                if (!out.append(cache_ids.data + slot.ids_off, slot.ids_len)) oom = true;
                return;
            }
            idx = (idx + 1u) & kCacheMask;
        }

        int32_t tmp[kSmallPieceLimit];
        const int32_t* piece_ids = nullptr;
        uint32_t n_out = 0;
        if (len <= kSmallPieceLimit) {
            bpe_small(t, ptr, len, tmp, n_out);
            piece_ids = tmp;
        } else {
            bpe_large(*this, ptr, len);
            if (oom) return;
            piece_ids = scratch_piece_ids.data;
            n_out = (uint32_t)scratch_piece_ids.len;
        }

        if (cache_entries < kCacheMaxEntries) {
            uint32_t key_off = (uint32_t)cache_keys.len;
            uint32_t ids_off = (uint32_t)cache_ids.len;
            if (!cache_keys.append(ptr, len) || !cache_ids.append(piece_ids, n_out)) {
                cache_keys.len = key_off;
                cache_ids.len = ids_off;
                oom = true;
                return;
            }
            cache_slots[idx] = CacheSlot{tag, key_off, ids_off, (uint16_t)len, (uint16_t)n_out};
            ++cache_entries;
        }

        if (!out.append(piece_ids, n_out)) oom = true;
        return;
    }

    bpe_large(*this, ptr, len);
    if (oom) return;
    if (!out.append(scratch_piece_ids.data, scratch_piece_ids.len)) oom = true;
}

namespace {

uint8_t encode_doc_dispatch(
    BpeEncoder& enc, const uint8_t* data, uint32_t len, bool check_nfc, bool truncate, OutSink& sink
) {
    uint32_t mode = enc.tables->scanner_mode;
    if (mode == SCANNER_QWEN2) {
        return encode_doc_with_scanner(enc, data, len, check_nfc, truncate, sink, scan_next_piece_qwen2);
    }
    if (mode == SCANNER_O200K) return enc.encode_doc_o200k(data, len, check_nfc, truncate, sink);
    if (mode == SCANNER_TEKKEN) return enc.encode_doc_tekken(data, len, check_nfc, truncate, sink);
    return encode_doc_char_sp(enc, data, len, truncate, sink);
}

bool valid_scanner_mode(uint32_t mode) {
    return mode == SCANNER_QWEN2 || mode == SCANNER_O200K || mode == SCANNER_TEKKEN || mode == SCANNER_CHAR_SP;
}

int encode_batch_impl(
    BpeEncoder& enc,
    const uint8_t* data,
    const uint64_t* doc_offsets,
    uint32_t num_docs,
    bool check_nfc,
    uint64_t* out_token_offsets,
    uint8_t* out_fallback_flags,
    uint32_t& n_fallbacks
) {
    if (!valid_scanner_mode(enc.tables->scanner_mode)) return -1;
    bool nfc = enc.tables->has_nfc && check_nfc;
    OutSink sink{};
    sink.grow = &enc.out_ids;

    out_token_offsets[0] = 0;
    for (uint32_t i = 0; i < num_docs; ++i) {
        uint64_t start = doc_offsets[i];
        uint64_t end = doc_offsets[i + 1u];
        uint64_t dlen = end - start;
        uint8_t reason = 0u;
        if (dlen > 0x7FFFFFFFull) {
            reason = FALLBACK_HF;
        } else if (dlen > 0u) {
            reason = encode_doc_dispatch(enc, data + start, (uint32_t)dlen, nfc, false, sink);
            if (enc.oom) {
                enc.out_ids.clear();
                return -1;
            }
        }
        out_fallback_flags[i] = reason;
        if (reason != 0u) ++n_fallbacks;
        out_token_offsets[i + 1u] = (uint64_t)enc.out_ids.len;
    }
    return 0;
}

int encode_arrow_batch_impl(
    BpeEncoder& enc,
    const uint8_t* data,
    const void* doc_offsets,
    uint8_t offset_width,
    uint32_t num_docs,
    bool check_nfc,
    bool truncate,
    uint64_t cap,
    bool add_eos,
    int32_t eos_id,
    int32_t* out_ids_buf,
    uint64_t out_ids_cap,
    int64_t* out_token_offsets,
    uint32_t& out_num_kept_docs,
    uint32_t* out_fallback_orig_indices,
    uint32_t* out_fallback_out_slots,
    uint8_t* out_fallback_reasons,
    uint32_t& out_num_fallbacks
) {
    if (!valid_scanner_mode(enc.tables->scanner_mode)) return -1;
    bool nfc = enc.tables->has_nfc && check_nfc;
    OutSink sink{};
    sink.data = out_ids_buf;
    sink.cap = (size_t)out_ids_cap;

    const int32_t* off32 = (offset_width == 4u) ? static_cast<const int32_t*>(doc_offsets) : nullptr;
    const int64_t* off64 = (offset_width == 8u) ? static_cast<const int64_t*>(doc_offsets) : nullptr;

    uint32_t kept = 0;
    uint32_t n_fallbacks = 0;
    out_token_offsets[0] = 0;

    for (uint32_t i = 0; i < num_docs; ++i) {
        int64_t start = off32 ? (int64_t)off32[i] : off64[i];
        int64_t end = off32 ? (int64_t)off32[i + 1u] : off64[i + 1u];
        if (start < 0 || end < start || (end > start && !data)) return -1;
        uint64_t dlen = (uint64_t)(end - start);
        if (dlen == 0u) continue;

        size_t doc_start = sink.len;
        if (truncate) {
            sink.doc_limit =
                (cap < (uint64_t)(SIZE_MAX - doc_start)) ? (doc_start + (size_t)cap) : SIZE_MAX;
        } else {
            sink.doc_limit = SIZE_MAX;
        }

        uint8_t reason = (dlen <= 0x7FFFFFFFull)
            ? encode_doc_dispatch(enc, data + start, (uint32_t)dlen, nfc, truncate, sink)
            : (uint8_t)FALLBACK_HF;

        if (reason == 0u) {
            if (add_eos) {
                sink.doc_limit = SIZE_MAX;
                if (!sink.push_back(eos_id)) return -1;
            }
            if (sink.len > doc_start) {
                out_token_offsets[kept + 1u] = (int64_t)sink.len;
                ++kept;
            }
        } else {
            if (enc.oom) return -1;
            sink.len = doc_start;
            out_fallback_orig_indices[n_fallbacks] = i;
            out_fallback_out_slots[n_fallbacks] = kept;
            out_fallback_reasons[n_fallbacks] = reason;
            ++n_fallbacks;
            out_token_offsets[kept + 1u] = (int64_t)doc_start;
            ++kept;
        }
    }

    out_num_kept_docs = kept;
    out_num_fallbacks = n_fallbacks;
    return 0;
}

}  // namespace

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

#pragma GCC visibility push(default)
extern "C" {

int halo_bpe_encode_batch(
    void* handle,
    const uint8_t* data,
    const uint64_t* doc_offsets,
    uint32_t num_docs,
    uint8_t check_nfc,
    const int32_t** out_ids_ptr,
    uint64_t* out_total_ids,
    uint64_t* out_token_offsets,
    uint8_t* out_fallback_flags,
    uint32_t* out_num_fallbacks
) {
    if (!handle || !doc_offsets || !out_ids_ptr || !out_total_ids || !out_token_offsets ||
        !out_fallback_flags || !out_num_fallbacks) {
        return -1;
    }
    BpeEncoder* enc = static_cast<BpeEncoder*>(handle);
    enc->oom = false;
    enc->out_ids.clear();

    uint32_t n_fallbacks = 0;
    int rc = encode_batch_impl(
        *enc, data, doc_offsets, num_docs, check_nfc != 0u, out_token_offsets, out_fallback_flags, n_fallbacks
    );
    if (rc != 0) return rc;

    *out_ids_ptr = (enc->out_ids.len == 0u) ? nullptr : enc->out_ids.data;
    *out_total_ids = (uint64_t)enc->out_ids.len;
    *out_num_fallbacks = n_fallbacks;
    return 0;
}

int halo_bpe_encode_arrow_batch(
    void* handle,
    const uint8_t* data,
    const void* doc_offsets,
    uint8_t offset_width,
    uint32_t num_docs,
    uint8_t check_nfc,
    uint8_t truncate,
    uint64_t cap,
    uint8_t add_eos,
    int32_t eos_id,
    int32_t* out_ids,
    uint64_t out_ids_cap,
    int64_t* out_token_offsets,
    uint32_t* out_num_kept_docs,
    uint32_t* out_fallback_orig_indices,
    uint32_t* out_fallback_out_slots,
    uint8_t* out_fallback_reasons,
    uint32_t* out_num_fallbacks
) {
    if (!handle || (num_docs > 0u && !doc_offsets) || (out_ids_cap > 0u && !out_ids) ||
        !out_token_offsets || !out_num_kept_docs ||
        (num_docs > 0u && (!out_fallback_orig_indices || !out_fallback_out_slots || !out_fallback_reasons)) ||
        !out_num_fallbacks) {
        return -1;
    }
    if (offset_width != 4u && offset_width != 8u) return -1;

    BpeEncoder* enc = static_cast<BpeEncoder*>(handle);
    enc->oom = false;

    uint32_t kept = 0;
    uint32_t n_fallbacks = 0;
    int rc = encode_arrow_batch_impl(
        *enc, data, doc_offsets, offset_width, num_docs, check_nfc != 0u, truncate != 0u, cap, add_eos != 0u, eos_id,
        out_ids, out_ids_cap, out_token_offsets, kept, out_fallback_orig_indices, out_fallback_out_slots,
        out_fallback_reasons, n_fallbacks
    );
    if (rc != 0) return rc;

    *out_num_kept_docs = kept;
    *out_num_fallbacks = n_fallbacks;
    return 0;
}

}  // extern "C"
#pragma GCC visibility pop

}  // namespace halo_bpe
