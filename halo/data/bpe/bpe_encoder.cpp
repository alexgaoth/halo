#include "bpe_internal.h"

namespace halo_bpe {

namespace {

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
}  // namespace

bool run_heap_merges(BpeEncoder& enc, uint32_t n) {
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
}  // namespace halo_bpe
