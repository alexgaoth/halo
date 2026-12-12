#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifndef HALO_BPE_UNICODE_TABLES_INCLUDED
enum : uint8_t {
    BIT_A = 0x01u,
    BIT_B = 0x02u,
    BIT_L = 0x04u,
    BIT_PUNCT = 0x08u,
    BIT_NUM = 0x10u,
    BIT_SPACE = 0x20u,
    BIT_NFC_INERT = 0x40u,
};
#endif

namespace halo_bpe {

#if !defined(HALO_SCANNER_QWEN2) && !defined(HALO_SCANNER_O200K) && !defined(HALO_SCANNER_TEKKEN) && \
    !defined(HALO_SCANNER_CHAR_SP)
#define HALO_SCANNER_QWEN2 1
#define HALO_SCANNER_O200K 1
#define HALO_SCANNER_TEKKEN 1
#define HALO_SCANNER_CHAR_SP 1
#endif

enum ScannerMode : uint32_t {
    SCANNER_QWEN2 = 0u,
    SCANNER_O200K = 1u,
    SCANNER_TEKKEN = 2u,
    SCANNER_CHAR_SP = 3u,
};

enum FallbackReason : uint8_t {
    FALLBACK_HF = 1u,
    FALLBACK_NFC = 2u,
};

constexpr uint32_t kCacheBits = 18;
constexpr uint32_t kCacheSize = 1u << kCacheBits;
constexpr uint32_t kMaxMemchrFirstBytes = 4u;
constexpr uint32_t kMaxCharSpUnsafeLeft = 8u;
constexpr uint64_t kEmptyMergeKey = UINT64_MAX;

template <typename T>
struct Buf {
    T* data = nullptr;
    size_t len = 0;
    size_t cap = 0;

    ~Buf() { std::free(data); }

    bool reserve(size_t need) {
        if (need <= cap) return true;
        if (need > SIZE_MAX / sizeof(T)) return false;
        size_t ncap = cap ? cap : 64u;
        while (ncap < need) {
            ncap = (ncap <= (SIZE_MAX >> 1) / sizeof(T)) ? (ncap << 1) : need;
        }
        T* p = static_cast<T*>(std::realloc(data, ncap * sizeof(T)));
        if (!p) return false;
        data = p;
        cap = ncap;
        return true;
    }

    bool resize(size_t n) {
        if (n > cap && !reserve(n)) return false;
        len = n;
        return true;
    }

    inline void clear() { len = 0; }

    inline bool push_back(const T& v) {
        if (__builtin_expect(len == cap, 0)) {
            if (!reserve(len + 1u)) return false;
        }
        data[len++] = v;
        return true;
    }

    inline bool append(const T* src, size_t n) {
        if (__builtin_expect(len + n > cap, 0)) {
            if (!reserve(len + n)) return false;
        }
        std::memcpy(data + len, src, n * sizeof(T));
        len += n;
        return true;
    }
};

struct OutSink {
    Buf<int32_t>* grow = nullptr;
    int32_t* data = nullptr;
    size_t len = 0;
    size_t cap = 0;
    size_t doc_limit = SIZE_MAX;

    inline bool push_back(int32_t v) {
        if (grow) return grow->push_back(v);
        if (len >= doc_limit) return true;
        if (__builtin_expect(len >= cap, 0)) return false;
        data[len++] = v;
        return true;
    }

    inline bool append(const int32_t* src, size_t n) {
        if (grow) return grow->append(src, n);
        if (len >= doc_limit) return true;
        size_t take = doc_limit - len;
        if (n < take) take = n;
        if (__builtin_expect(len + take > cap, 0)) return false;
        std::memcpy(data + len, src, take * sizeof(int32_t));
        len += take;
        return true;
    }

    inline size_t current_len() const { return grow ? grow->len : len; }

    inline void rewind(size_t pos) {
        if (grow) {
            grow->len = pos;
        } else {
            len = pos;
        }
    }
};

extern uint8_t g_bmp_class[65536];
uint8_t classify_astral(uint32_t cp);

static inline uint8_t classify_cp(uint32_t cp) {
    if (__builtin_expect(cp < 65536u, 1)) {
        return g_bmp_class[cp];
    }
    return classify_astral(cp);
}

static inline bool decode_utf8(
    const uint8_t* s, uint32_t pos, uint32_t end, uint32_t& cp, uint32_t& clen
) {
    uint8_t b0 = s[pos];
    if (b0 < 0x80u) {
        cp = b0;
        clen = 1u;
        return true;
    }
    if (b0 < 0xC2u) return false;
    if (b0 < 0xE0u) {
        if (pos + 2u > end) return false;
        uint8_t b1 = s[pos + 1u];
        if ((b1 & 0xC0u) != 0x80u) return false;
        cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
        clen = 2u;
        return true;
    }
    if (b0 < 0xF0u) {
        if (pos + 3u > end) return false;
        uint8_t b1 = s[pos + 1u];
        uint8_t b2 = s[pos + 2u];
        if (((b1 & 0xC0u) != 0x80u) || ((b2 & 0xC0u) != 0x80u)) return false;
        if (b0 == 0xE0u && b1 < 0xA0u) return false;
        if (b0 == 0xEDu && b1 > 0x9Fu) return false;
        cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
        clen = 3u;
        return true;
    }
    if (b0 <= 0xF4u) {
        if (pos + 4u > end) return false;
        uint8_t b1 = s[pos + 1u];
        uint8_t b2 = s[pos + 2u];
        uint8_t b3 = s[pos + 3u];
        if (((b1 & 0xC0u) != 0x80u) || ((b2 & 0xC0u) != 0x80u) || ((b3 & 0xC0u) != 0x80u)) {
            return false;
        }
        if (b0 == 0xF0u && b1 < 0x90u) return false;
        if (b0 == 0xF4u && b1 > 0x8Fu) return false;
        cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
             ((uint32_t)(b2 & 0x3Fu) << 6) | (uint32_t)(b3 & 0x3Fu);
        clen = 4u;
        return true;
    }
    return false;
}

static inline bool next_cp(
    const uint8_t* s, uint32_t pos, uint32_t end, uint32_t& cp, uint32_t& clen, uint8_t& cls, bool has_nfc
) {
    uint8_t b0 = s[pos];
    if (__builtin_expect(b0 < 0x80u, 1)) {
        cp = b0;
        clen = 1u;
        cls = g_bmp_class[b0];
        return !has_nfc || (cls & BIT_NFC_INERT) != 0u;
    }
    if (!decode_utf8(s, pos, end, cp, clen)) return false;
    cls = classify_cp(cp);
    return !has_nfc || (cls & BIT_NFC_INERT) != 0u;
}

static inline uint8_t ascii_lower(uint8_t b) {
    return (b >= 'A' && b <= 'Z') ? (uint8_t)(b | 0x20u) : b;
}

static inline uint32_t match_contraction(const uint8_t* s, uint32_t pos, uint32_t end) {
    if (pos + 2u > end) return 0u;
    uint8_t b1 = s[pos + 1u];
    uint8_t c1 = ascii_lower(b1);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2u;
    if (pos + 3u <= end) {
        // U+017F (LATIN SMALL LETTER LONG S, UTF-8 0xC5 0xBF) case-folds to 's' under (?i:...).
        if (b1 == 0xC5u && s[pos + 2u] == 0xBFu) return 3u;
        uint8_t c2 = ascii_lower(s[pos + 2u]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3u;
        }
    }
    return 0u;
}

static inline bool scan_run(
    const uint8_t* s, uint32_t& p, uint32_t end, uint8_t target_bit, bool has_nfc
) {
    while (p < end) {
        uint8_t b = s[p];
        if (__builtin_expect(b < 0x80u, 1)) {
            uint8_t c = g_bmp_class[b];
            if (has_nfc && !(c & BIT_NFC_INERT)) return false;
            if (!(c & target_bit)) break;
            ++p;
        } else {
            uint32_t cp = 0, clen = 0;
            uint8_t c = 0;
            if (!next_cp(s, p, end, cp, clen, c, has_nfc)) return false;
            if (!(c & target_bit)) break;
            p += clen;
        }
    }
    return true;
}

static inline bool scan_whitespace_piece(
    const uint8_t* s,
    uint32_t pos,
    uint32_t p1,
    uint32_t end,
    uint32_t cp0,
    bool have_c1,
    uint32_t cp1,
    uint32_t len1,
    uint8_t cls1,
    uint32_t& piece_end,
    bool has_nfc
) {
    uint32_t ws_end = p1;
    uint32_t prev_ws_start = pos;
    uint32_t last_rn_end = (cp0 == '\r' || cp0 == '\n') ? p1 : 0u;
    bool scan_ws = !have_c1;
    if (have_c1 && (cls1 & BIT_SPACE)) {
        prev_ws_start = p1;
        ws_end = p1 + len1;
        if (cp1 == '\r' || cp1 == '\n') last_rn_end = ws_end;
        scan_ws = true;
    }
    while (scan_ws && ws_end < end) {
        uint32_t cp = 0, clen = 0;
        uint8_t c = 0;
        if (!next_cp(s, ws_end, end, cp, clen, c, has_nfc)) return false;
        if (!(c & BIT_SPACE)) break;
        prev_ws_start = ws_end;
        ws_end += clen;
        if (cp == '\r' || cp == '\n') last_rn_end = ws_end;
    }

    if (last_rn_end > pos) {
        piece_end = last_rn_end;
    } else if (ws_end == end) {
        piece_end = ws_end;
    } else if (prev_ws_start > pos) {
        piece_end = prev_ws_start;
    } else {
        piece_end = ws_end;
    }
    return true;
}

static inline bool validate_remaining_tail(
    const uint8_t* s, uint32_t pos, uint32_t end, bool has_nfc
) {
    while (pos < end) {
        uint8_t b = s[pos];
        if (__builtin_expect(b < 0x80u, 1)) {
            if (has_nfc && !(g_bmp_class[b] & BIT_NFC_INERT)) return false;
            ++pos;
        } else {
            uint32_t cp = 0, clen = 0;
            uint8_t cls = 0;
            if (!next_cp(s, pos, end, cp, clen, cls, has_nfc)) return false;
            pos += clen;
        }
    }
    return true;
}

static inline uint64_t hash_pair(uint64_t key, uint32_t shift) {
    return ((key ^ (key >> 32)) * 0x9E3779B97F4A7C15ULL) >> shift;
}

static inline uint64_t hash_bytes(const uint8_t* p, uint32_t len) {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)len;
    uint32_t i = 0;
    while (i + 8u <= len) {
        uint64_t v = 0;
        std::memcpy(&v, p + i, 8u);
        h = (h ^ v) * 1099511628211ULL;
        i += 8u;
    }
    while (i < len) {
        h = (h ^ p[i]) * 1099511628211ULL;
        ++i;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

static inline uint32_t hash_cp(uint32_t cp) {
    return (cp ^ (cp >> 16)) * 0x45d9f3bu;
}

struct AstralSlot {
    uint32_t cp;
    int32_t token_id;
};

struct MergeSlot {
    uint64_t key;
    uint32_t rank;
    int32_t merged_id;
};

struct VocabSlot {
    uint32_t hash_tag;
    uint32_t key_off;
    uint32_t key_len;
    int32_t token_id;
};

struct CacheSlot {
    uint32_t hash_tag;
    uint32_t key_off;
    uint32_t ids_off;
    uint16_t key_len;
    uint16_t ids_len;
};

struct TrieEdge {
    uint8_t ch;
    uint32_t next_node;
};

constexpr int32_t kTrieNonTerminal = -2;
constexpr int32_t kTrieFallback = -1;

struct TrieNode {
    uint32_t edge_start;
    uint32_t edge_count;
    int32_t token_id;
};

struct HeapItem {
    uint32_t rank;
    uint32_t pos;
    int32_t left_sym;
    int32_t right_sym;
    int32_t merged_id;
};

struct PackScratch;

struct BpeTables {
    uint32_t refcount = 1u;
    uint32_t scanner_mode = SCANNER_QWEN2;
    bool has_nfc = false;
    bool ignore_merges = false;

    int32_t byte_token_ids[256];
    int32_t* bmp_token_ids = nullptr;
    AstralSlot* astral_table = nullptr;
    uint32_t astral_mask = 0;
    bool char_sp_split_enabled = false;
    uint64_t* char_sp_unsafe_bmp = nullptr;
    uint32_t char_sp_unsafe_astral[kMaxCharSpUnsafeLeft];
    uint32_t char_sp_unsafe_astral_len = 0u;

    MergeSlot* merge_table = nullptr;
    uint32_t merge_mask = 0;
    uint32_t merge_shift = 60;

    VocabSlot* vocab_table = nullptr;
    uint32_t vocab_mask = 0;
    Buf<uint8_t> vocab_keys;

    bool has_added = false;
    bool has_lstrip_added = false;
    uint32_t distinct_first_bytes = 0;
    uint8_t first_bytes[kMaxMemchrFirstBytes];
    int32_t root_next[256];
    Buf<TrieNode> trie_nodes;
    Buf<TrieEdge> trie_edges;

    ~BpeTables();

    bool init(
        uint32_t mode,
        uint8_t nfc_flag,
        uint8_t ignore_merges_flag,
        const int32_t* byte_ids,
        uint32_t num_merges,
        const int32_t* merge_left,
        const int32_t* merge_right,
        const int32_t* merge_out,
        uint32_t num_vocab,
        const uint8_t* vocab_data,
        const uint32_t* vocab_offsets,
        const int32_t* vocab_ids,
        uint32_t num_added,
        const uint8_t* added_data,
        const uint32_t* added_offsets,
        const int32_t* bmp_ids = nullptr,
        uint32_t num_astral = 0u,
        const uint32_t* astral_cps = nullptr,
        const int32_t* astral_ids = nullptr,
        uint8_t char_sp_split_flag = 0u,
        uint32_t num_unsafe_left = 0u,
        const uint32_t* unsafe_left_cps = nullptr,
        const int32_t* added_ids = nullptr,
        uint8_t has_lstrip_added_flag = 0u
    );
    bool build_added_trie(
        uint32_t num_added, const uint8_t* added_data, const uint32_t* added_offsets, const int32_t* added_ids = nullptr
    );

    inline bool match_trie_longest(
        uint32_t node, const uint8_t* p, const uint8_t* end, const uint8_t*& match_end, int32_t& match_id
    ) const {
        bool matched = false;
        while (true) {
            const TrieNode& n = trie_nodes.data[node];
            if (n.token_id != kTrieNonTerminal) {
                matched = true;
                match_end = p;
                match_id = n.token_id;
            }
            if (p >= end) return matched;
            uint8_t ch = *p++;
            uint32_t next_node = UINT32_MAX;
            for (uint32_t i = 0; i < n.edge_count; ++i) {
                const TrieEdge& e = trie_edges.data[n.edge_start + i];
                if (e.ch == ch) { next_node = e.next_node; break; }
            }
            if (next_node == UINT32_MAX) return matched;
            node = next_node;
        }
    }

    inline bool find_next_added_token(
        const uint8_t* data, uint32_t start, uint32_t len, uint32_t& m_start, uint32_t& m_end, int32_t& m_id
    ) const {
        if (!has_added || start >= len) return false;
        const uint8_t* full_end = data + len;
        if (distinct_first_bytes <= kMaxMemchrFirstBytes) {
            uint32_t best_start = len, best_end = len;
            int32_t best_id = kTrieFallback;
            for (uint32_t f = 0; f < distinct_first_bytes; ++f) {
                uint8_t fb = first_bytes[f];
                uint32_t first_node = (uint32_t)root_next[fb];
                const uint8_t* p = data + start;
                const uint8_t* search_end = data + best_start;
                while (p < search_end) {
                    const uint8_t* hit = static_cast<const uint8_t*>(std::memchr(p, fb, (size_t)(search_end - p)));
                    if (!hit) break;
                    const uint8_t* mend = nullptr;
                    int32_t mid = kTrieFallback;
                    if (match_trie_longest(first_node, hit + 1, full_end, mend, mid)) {
                        best_start = (uint32_t)(hit - data);
                        best_end = (uint32_t)(mend - data);
                        best_id = mid;
                        break;
                    }
                    p = hit + 1;
                }
            }
            if (best_start >= len) return false;
            m_start = best_start; m_end = best_end; m_id = best_id;
            return true;
        }
        for (uint32_t i = start; i < len; ++i) {
            int32_t node = root_next[data[i]];
            const uint8_t* mend = nullptr;
            int32_t mid = kTrieFallback;
            if (__builtin_expect(node >= 0, 0) && match_trie_longest((uint32_t)node, data + i + 1u, full_end, mend, mid)) {
                m_start = i; m_end = (uint32_t)(mend - data); m_id = mid;
                return true;
            }
        }
        return false;
    }

    inline bool contains_added_token(const uint8_t* data, uint32_t len) const {
        uint32_t ms = 0u, me = 0u;
        int32_t mid = kTrieFallback;
        return find_next_added_token(data, 0u, len, ms, me, mid);
    }
};

struct BpeEncoder {
    BpeTables* tables = nullptr;

    CacheSlot* cache_slots = nullptr;
    Buf<uint8_t> cache_keys;
    Buf<int32_t> cache_ids;
    uint32_t cache_entries = 0;

    Buf<int32_t> out_ids;
    Buf<int32_t> scratch_piece_ids;
    Buf<int32_t> scratch_syms;
    Buf<uint32_t> scratch_prev;
    Buf<uint32_t> scratch_next;
    Buf<HeapItem> scratch_heap;
    PackScratch* pack_scratch = nullptr;
    bool oom = false;

    ~BpeEncoder();

    bool init_state(BpeTables* shared_tables);
    __attribute__((noinline)) void encode_piece(const uint8_t* ptr, uint32_t len, OutSink& out);

    uint8_t encode_doc_qwen2(const uint8_t* data, uint32_t len, bool check_nfc, bool truncate, OutSink& sink);
    uint8_t encode_doc_o200k(const uint8_t* data, uint32_t len, bool check_nfc, bool truncate, OutSink& sink);
    uint8_t encode_doc_tekken(const uint8_t* data, uint32_t len, bool check_nfc, bool truncate, OutSink& sink);
    uint8_t encode_doc_char_sp(const uint8_t* data, uint32_t len, bool truncate, OutSink& sink);
};

template <typename ScanNextFn>
static inline uint8_t encode_doc_with_scanner(
    BpeEncoder& enc,
    const uint8_t* data,
    uint32_t len,
    bool check_nfc,
    bool truncate,
    OutSink& sink,
    ScanNextFn scan_next
) {
    if (len == 0u) return 0u;
    const BpeTables* t = enc.tables;
    if (__builtin_expect(t->has_lstrip_added, 0) && t->contains_added_token(data, len)) return FALLBACK_HF;

    uint8_t scan_reason = check_nfc ? FALLBACK_NFC : FALLBACK_HF;
    size_t doc_start = sink.current_len();
    uint32_t seg_start = 0u;
    while (seg_start < len) {
        uint32_t match_start = len;
        uint32_t match_end = len;
        int32_t match_id = kTrieFallback;
        bool found = t->find_next_added_token(data, seg_start, len, match_start, match_end, match_id);
        if (found && (match_id < 0 || check_nfc)) {
            sink.rewind(doc_start);
            return FALLBACK_HF;
        }
        uint32_t pos = seg_start;
        while (pos < match_start) {
            if (__builtin_expect(truncate && sink.len >= sink.doc_limit, 0)) {
                if (!validate_remaining_tail(data, pos, len, check_nfc)) {
                    sink.rewind(doc_start);
                    return scan_reason;
                }
                return 0u;
            }
            uint32_t piece_end = 0;
            if (!scan_next(data, pos, match_start, piece_end, check_nfc)) {
                sink.rewind(doc_start);
                return scan_reason;
            }
            enc.encode_piece(data + pos, piece_end - pos, sink);
            if (__builtin_expect(enc.oom, 0)) {
                sink.rewind(doc_start);
                return FALLBACK_HF;
            }
            pos = piece_end;
        }
        if (!found) break;
        if (!sink.push_back(match_id)) {
            enc.oom = true;
            sink.rewind(doc_start);
            return FALLBACK_HF;
        }
        seg_start = match_end;
        if (__builtin_expect(truncate && sink.len >= sink.doc_limit, 0)) {
            if (!validate_remaining_tail(data, seg_start, len, check_nfc)) {
                sink.rewind(doc_start);
                return scan_reason;
            }
            return 0u;
        }
    }
    return 0u;
}

extern Buf<uint32_t> g_scan_offsets;

template <typename ScanNextFn>
static int scan_debug_with_scanner(
    const uint8_t* data,
    uint32_t len,
    const uint32_t** out_piece_offsets,
    uint32_t* out_num_pieces,
    uint8_t* out_fallback,
    bool has_nfc,
    ScanNextFn scan_next
) {
    g_scan_offsets.clear();
    if (!g_scan_offsets.push_back(0u)) return -1;
    uint32_t pos = 0;
    while (pos < len) {
        uint32_t piece_end = 0;
        if (!scan_next(data, pos, len, piece_end, has_nfc)) {
            *out_piece_offsets = nullptr;
            *out_num_pieces = 0u;
            *out_fallback = 1u;
            return 0;
        }
        if (!g_scan_offsets.push_back(piece_end)) return -1;
        pos = piece_end;
    }
    *out_piece_offsets = g_scan_offsets.data;
    *out_num_pieces = (uint32_t)(g_scan_offsets.len - 1u);
    *out_fallback = 0u;
    return 0;
}

BpeEncoder* create_encoder_from_tables(
    uint32_t scanner_mode,
    uint8_t has_nfc,
    uint8_t ignore_merges,
    const int32_t* byte_token_ids,
    uint32_t num_merges,
    const int32_t* merge_left,
    const int32_t* merge_right,
    const int32_t* merge_out,
    uint32_t num_vocab,
    const uint8_t* vocab_data,
    const uint32_t* vocab_offsets,
    const int32_t* vocab_ids,
    uint32_t num_added,
    const uint8_t* added_data,
    const uint32_t* added_offsets,
    const int32_t* bmp_ids = nullptr,
    uint32_t num_astral = 0u,
    const uint32_t* astral_cps = nullptr,
    const int32_t* astral_ids = nullptr,
    uint8_t char_sp_split_flag = 0u,
    uint32_t num_unsafe_left = 0u,
    const uint32_t* unsafe_left_cps = nullptr,
    const int32_t* added_ids = nullptr,
    uint8_t has_lstrip_added_flag = 0u
);

int scan_debug_qwen2(const uint8_t* data, uint32_t len, const uint32_t** out_offsets, uint32_t* out_num, uint8_t* out_fb, bool has_nfc);
int scan_debug_o200k(const uint8_t* data, uint32_t len, const uint32_t** out_offsets, uint32_t* out_num, uint8_t* out_fb, bool has_nfc);
int scan_debug_tekken(const uint8_t* data, uint32_t len, const uint32_t** out_offsets, uint32_t* out_num, uint8_t* out_fb, bool has_nfc);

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

bool run_heap_merges(BpeEncoder& enc, uint32_t n);
void destroy_pack_scratch(PackScratch* p);

}  // namespace halo_bpe


