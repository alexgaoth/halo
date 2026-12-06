#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "unicode_tables.h"

namespace {

enum ScannerMode : uint32_t {
    SCANNER_QWEN2 = 0u,
    SCANNER_O200K = 1u,
    SCANNER_TEKKEN = 2u,
};

enum ScanStatus : uint8_t {
    SCAN_NO_MATCH = 0u,
    SCAN_MATCH = 1u,
    SCAN_FALLBACK = 2u,
};

enum FallbackReason : uint8_t {
    FALLBACK_HF = 1u,
    FALLBACK_NFC = 2u,
};

constexpr uint32_t kCacheBits = 18;
constexpr uint32_t kCacheSize = 1u << kCacheBits;
constexpr uint32_t kCacheMask = kCacheSize - 1u;
constexpr uint32_t kCacheMaxEntries = 160000u;
constexpr uint32_t kCacheMaxWordLen = 128u;
constexpr uint32_t kSmallPieceLimit = 64u;
constexpr uint32_t kMaxMemchrFirstBytes = 4u;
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

uint8_t g_bmp_class[65536];
uint32_t g_astral_start = UNICODE_RANGE_COUNT;

__attribute__((constructor)) void init_unicode_tables() {
    std::memset(g_bmp_class, CP_OTHER, sizeof(g_bmp_class));
    g_astral_start = UNICODE_RANGE_COUNT;
    for (uint32_t i = 0; i < UNICODE_RANGE_COUNT; ++i) {
        const UnicodeRange& r = UNICODE_RANGES[i];
        if (r.lo < 65536u) {
            uint32_t hi = r.hi < 65536u ? r.hi : 65535u;
            std::memset(g_bmp_class + r.lo, r.cls, (size_t)(hi - r.lo + 1u));
        }
        if (r.hi >= 65536u && g_astral_start == UNICODE_RANGE_COUNT) {
            g_astral_start = i;
        }
    }
}

static inline uint8_t classify_astral(uint32_t cp) {
    uint32_t lo = g_astral_start;
    uint32_t hi = UNICODE_RANGE_COUNT;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        const UnicodeRange& r = UNICODE_RANGES[mid];
        if (cp < r.lo) {
            hi = mid;
        } else if (cp > r.hi) {
            lo = mid + 1u;
        } else {
            return r.cls;
        }
    }
    return CP_OTHER;
}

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

static inline bool scan_next_piece_qwen2(
    const uint8_t* s, uint32_t pos, uint32_t end, uint32_t& piece_end, bool has_nfc
) {
    uint32_t cp0 = 0, len0 = 0;
    uint8_t cls0 = 0;
    if (!next_cp(s, pos, end, cp0, len0, cls0, has_nfc)) return false;

    // Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (cp0 == '\'') {
        uint32_t cl = match_contraction(s, pos, end);
        if (cl > 0u) {
            piece_end = pos + cl;
            return true;
        }
    }

    // Alt 2a: \p{L}+
    if (cls0 & BIT_L) {
        uint32_t p = pos + len0;
        if (!scan_run(s, p, end, BIT_L, has_nfc)) return false;
        piece_end = p;
        return true;
    }

    // Alt 3: \p{N}
    if (cls0 & BIT_NUM) {
        piece_end = pos + len0;
        return true;
    }

    // Alt 2b: [^\r\n\p{L}\p{N}]\p{L}+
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

    // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
    if ((cls0 & BIT_PUNCT) || (cp0 == ' ' && have_c1 && (cls1 & BIT_PUNCT))) {
        uint32_t p = (cls0 & BIT_PUNCT) ? p1 : (p1 + len1);
        if (!scan_run(s, p, end, BIT_PUNCT, has_nfc)) return false;
        while (p < end && (s[p] == '\r' || s[p] == '\n')) {
            ++p;
        }
        piece_end = p;
        return true;
    }

    // Alt 5/6/7: whitespace
    return scan_whitespace_piece(s, pos, p1, end, cp0, have_c1, cp1, len1, cls1, piece_end, has_nfc);
}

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

    // Alt 1: [^\r\n\p{L}\p{N}]? A* B+ K?
    // Alt 2: [^\r\n\p{L}\p{N}]? A+ B* K?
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
        // Alt 2 with PRE = cp0: p1 started with an all-(A \ B) run up to a_end.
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
        // Alt 2 without PRE: cls0 is in A \ B, so a_end > pos.
        m_end = a_end;
        if constexpr (AllowContraction) {
            if (m_end < end && s[m_end] == '\'') m_end += match_contraction(s, m_end, end);
        }
        piece_end = m_end;
        return true;
    }

    // Alt 3: \p{N}{1,3} (o200k) or \p{N} (tekken)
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

    // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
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

    // Alt 5/6/7: whitespace
    return scan_whitespace_piece(s, pos, p1, end, cp0, have_c1, cp1, len1, cls1, piece_end, has_nfc);
}

template <uint32_t Mode>
static inline bool scan_next_piece(
    const uint8_t* s, uint32_t pos, uint32_t end, uint32_t& piece_end, bool has_nfc
) {
    if constexpr (Mode == SCANNER_QWEN2) {
        return scan_next_piece_qwen2(s, pos, end, piece_end, has_nfc);
    } else if constexpr (Mode == SCANNER_O200K) {
        return scan_next_piece_o200k_family<true, true>(s, pos, end, piece_end, has_nfc);
    } else {
        return scan_next_piece_o200k_family<false, false>(s, pos, end, piece_end, has_nfc);
    }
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

struct TrieNode {
    uint32_t edge_start;
    uint32_t edge_count;
    uint8_t terminal;
};

struct HeapItem {
    uint32_t rank;
    uint32_t pos;
    int32_t left_sym;
    int32_t right_sym;
    int32_t merged_id;
};

static inline bool heap_less(const HeapItem& a, const HeapItem& b) {
    return a.rank < b.rank || (a.rank == b.rank && a.pos < b.pos);
}

struct PackFrag {
    int64_t start;
    int32_t len;
};

struct PackScratch {
    Buf<PackFrag> frags;
    Buf<uint32_t> counts;
    Buf<uint32_t> sorted_idx;
    Buf<int32_t> tree;
    Buf<uint32_t> space_head;
    Buf<uint32_t> space_tail;
    Buf<uint32_t> bin_next_in_space;
    Buf<uint32_t> bin_item_head;
    Buf<uint32_t> bin_item_tail;
    Buf<uint32_t> item_next;
};

struct BpeTables {
    uint32_t refcount = 1u;
    uint32_t scanner_mode = SCANNER_QWEN2;
    bool has_nfc = false;
    bool ignore_merges = false;

    int32_t byte_token_ids[256];

    MergeSlot* merge_table = nullptr;
    uint32_t merge_mask = 0;
    uint32_t merge_shift = 60;

    VocabSlot* vocab_table = nullptr;
    uint32_t vocab_mask = 0;
    Buf<uint8_t> vocab_keys;

    bool has_added = false;
    uint32_t distinct_first_bytes = 0;
    uint8_t first_bytes[kMaxMemchrFirstBytes];
    int32_t root_next[256];
    Buf<TrieNode> trie_nodes;
    Buf<TrieEdge> trie_edges;

    ~BpeTables() {
        std::free(merge_table);
        std::free(vocab_table);
    }

    inline void retain() { __atomic_add_fetch(&refcount, 1u, __ATOMIC_RELAXED); }

    inline void release() {
        if (__atomic_sub_fetch(&refcount, 1u, __ATOMIC_ACQ_REL) == 0u) {
            this->~BpeTables();
            std::free(this);
        }
    }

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
        const uint32_t* added_offsets
    ) {
        if (mode > SCANNER_TEKKEN) return false;
        if (num_merges > (1u << 28) || num_vocab > (1u << 28)) return false;
        scanner_mode = mode;
        has_nfc = nfc_flag != 0u;
        ignore_merges = ignore_merges_flag != 0u;
        std::memcpy(byte_token_ids, byte_ids, sizeof(byte_token_ids));

        uint32_t bits = 4;
        while ((1u << bits) < num_merges * 3u + 8u) ++bits;
        uint32_t cap = 1u << bits;
        merge_mask = cap - 1u;
        merge_shift = 64u - bits;
        merge_table = static_cast<MergeSlot*>(std::malloc(cap * sizeof(MergeSlot)));
        if (!merge_table) return false;
        for (uint32_t i = 0; i < cap; ++i) {
            merge_table[i] = MergeSlot{kEmptyMergeKey, UINT32_MAX, -1};
        }
        for (uint32_t r = 0; r < num_merges; ++r) {
            uint64_t key = ((uint64_t)(uint32_t)merge_left[r] << 32) | (uint32_t)merge_right[r];
            uint32_t idx = (uint32_t)hash_pair(key, merge_shift);
            while (true) {
                if (merge_table[idx].key == kEmptyMergeKey) {
                    merge_table[idx] = MergeSlot{key, r, merge_out[r]};
                    break;
                }
                if (merge_table[idx].key == key) break;
                idx = (idx + 1u) & merge_mask;
            }
        }

        if (!build_vocab_table(num_vocab, vocab_data, vocab_offsets, vocab_ids)) return false;
        if (!build_added_trie(num_added, added_data, added_offsets)) return false;
        return true;
    }

    bool build_vocab_table(
        uint32_t num_vocab,
        const uint8_t* vocab_data,
        const uint32_t* vocab_offsets,
        const int32_t* vocab_ids
    ) {
        if (!ignore_merges || num_vocab == 0u) return true;
        if (!vocab_offsets || !vocab_ids) return false;
        uint32_t total_bytes = vocab_offsets[num_vocab];
        if (total_bytes > 0u && !vocab_data) return false;
        if (total_bytes > 0u && !vocab_keys.append(vocab_data, total_bytes)) return false;

        uint32_t bits = 4;
        while ((1u << bits) < num_vocab * 2u + 8u) ++bits;
        uint32_t cap = 1u << bits;
        vocab_mask = cap - 1u;
        vocab_table = static_cast<VocabSlot*>(std::calloc(cap, sizeof(VocabSlot)));
        if (!vocab_table) return false;

        for (uint32_t i = 0; i < num_vocab; ++i) {
            uint32_t off = vocab_offsets[i];
            uint32_t end_off = vocab_offsets[i + 1u];
            if (end_off < off || end_off > total_bytes) return false;
            uint32_t klen = end_off - off;
            if (klen == 0u) continue;
            const uint8_t* ptr = vocab_keys.data + off;
            uint64_t h = hash_bytes(ptr, klen);
            uint32_t idx = (uint32_t)(h & vocab_mask);
            uint32_t tag = (uint32_t)(h >> 32);
            if (tag == 0u) tag = 1u;
            while (true) {
                VocabSlot& slot = vocab_table[idx];
                if (slot.hash_tag == 0u) {
                    slot = VocabSlot{tag, off, klen, vocab_ids[i]};
                    break;
                }
                if (slot.hash_tag == tag && slot.key_len == klen &&
                    std::memcmp(vocab_keys.data + slot.key_off, ptr, klen) == 0) {
                    break;
                }
                idx = (idx + 1u) & vocab_mask;
            }
        }
        return true;
    }

    inline bool lookup_vocab(const uint8_t* ptr, uint32_t len, int32_t& out_id) const {
        uint64_t h = hash_bytes(ptr, len);
        uint32_t idx = (uint32_t)(h & vocab_mask);
        uint32_t tag = (uint32_t)(h >> 32);
        if (tag == 0u) tag = 1u;
        while (true) {
            const VocabSlot& slot = vocab_table[idx];
            if (slot.hash_tag == 0u) return false;
            if (slot.hash_tag == tag && slot.key_len == len &&
                std::memcmp(vocab_keys.data + slot.key_off, ptr, len) == 0) {
                out_id = slot.token_id;
                return true;
            }
            idx = (idx + 1u) & vocab_mask;
        }
    }

    bool build_added_trie(
        uint32_t num_added, const uint8_t* added_data, const uint32_t* added_offsets
    ) {
        for (int i = 0; i < 256; ++i) root_next[i] = -1;
        has_added = false;
        distinct_first_bytes = 0;
        if (num_added == 0) return true;

        // Linked-list edges per build node (flat arrays, no STL containers).
        struct RawEdge {
            uint8_t ch;
            uint32_t next_node;
            uint32_t sibling;
        };
        Buf<uint32_t> head_edge;
        Buf<uint8_t> is_term;
        Buf<RawEdge> raw_edges;
        if (!head_edge.push_back(UINT32_MAX) || !is_term.push_back(0u)) return false;

        for (uint32_t i = 0; i < num_added; ++i) {
            uint32_t start = added_offsets[i];
            uint32_t end = added_offsets[i + 1u];
            if (start >= end) continue;
            has_added = true;
            uint32_t cur = 0;
            for (uint32_t p = start; p < end; ++p) {
                uint8_t ch = added_data[p];
                uint32_t nxt = UINT32_MAX;
                for (uint32_t e = head_edge.data[cur]; e != UINT32_MAX; e = raw_edges.data[e].sibling) {
                    if (raw_edges.data[e].ch == ch) {
                        nxt = raw_edges.data[e].next_node;
                        break;
                    }
                }
                if (nxt == UINT32_MAX) {
                    nxt = (uint32_t)head_edge.len;
                    uint32_t eidx = (uint32_t)raw_edges.len;
                    if (!raw_edges.push_back(RawEdge{ch, nxt, head_edge.data[cur]})) return false;
                    head_edge.data[cur] = eidx;
                    if (!head_edge.push_back(UINT32_MAX) || !is_term.push_back(0u)) return false;
                }
                cur = nxt;
            }
            is_term.data[cur] = 1u;
        }
        if (!has_added) return true;

        if (!trie_nodes.resize(head_edge.len)) return false;
        for (size_t i = 0; i < head_edge.len; ++i) {
            uint32_t start_e = (uint32_t)trie_edges.len;
            uint32_t cnt = 0;
            for (uint32_t e = head_edge.data[i]; e != UINT32_MAX; e = raw_edges.data[e].sibling) {
                if (!trie_edges.push_back(TrieEdge{raw_edges.data[e].ch, raw_edges.data[e].next_node})) {
                    return false;
                }
                ++cnt;
            }
            trie_nodes.data[i] = TrieNode{start_e, cnt, is_term.data[i]};
        }

        const TrieNode& root = trie_nodes.data[0];
        for (uint32_t i = 0; i < root.edge_count; ++i) {
            const TrieEdge& e = trie_edges.data[root.edge_start + i];
            root_next[e.ch] = (int32_t)e.next_node;
            if (distinct_first_bytes < kMaxMemchrFirstBytes) {
                first_bytes[distinct_first_bytes] = e.ch;
            }
            ++distinct_first_bytes;
        }
        return true;
    }

    inline bool match_trie_from(uint32_t node, const uint8_t* p, const uint8_t* end) const {
        while (true) {
            const TrieNode& n = trie_nodes.data[node];
            if (n.terminal) return true;
            if (p >= end) return false;
            uint8_t ch = *p++;
            uint32_t next_node = UINT32_MAX;
            for (uint32_t i = 0; i < n.edge_count; ++i) {
                const TrieEdge& e = trie_edges.data[n.edge_start + i];
                if (e.ch == ch) {
                    next_node = e.next_node;
                    break;
                }
            }
            if (next_node == UINT32_MAX) return false;
            node = next_node;
        }
    }

    inline bool contains_added_token(const uint8_t* data, uint32_t len) const {
        if (!has_added || len == 0) return false;
        const uint8_t* end = data + len;
        if (distinct_first_bytes <= kMaxMemchrFirstBytes) {
            for (uint32_t f = 0; f < distinct_first_bytes; ++f) {
                uint8_t fb = first_bytes[f];
                uint32_t first_node = (uint32_t)root_next[fb];
                const uint8_t* p = data;
                while (p < end) {
                    const uint8_t* hit =
                        static_cast<const uint8_t*>(std::memchr(p, fb, (size_t)(end - p)));
                    if (!hit) break;
                    if (match_trie_from(first_node, hit + 1, end)) return true;
                    p = hit + 1;
                }
            }
            return false;
        }
        for (uint32_t i = 0; i < len; ++i) {
            int32_t node = root_next[data[i]];
            if (__builtin_expect(node >= 0, 0)) {
                if (match_trie_from((uint32_t)node, data + i + 1u, end)) return true;
            }
        }
        return false;
    }

    inline bool lookup_merge(
        int32_t left, int32_t right, uint32_t& out_rank, int32_t& out_merged
    ) const {
        uint64_t key = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
        uint32_t idx = (uint32_t)hash_pair(key, merge_shift);
        while (true) {
            const MergeSlot& slot = merge_table[idx];
            if (slot.key == key) {
                out_rank = slot.rank;
                out_merged = slot.merged_id;
                return true;
            }
            if (slot.key == kEmptyMergeKey) return false;
            idx = (idx + 1u) & merge_mask;
        }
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
    PackScratch pack_scratch;
    bool oom = false;

    ~BpeEncoder() {
        std::free(cache_slots);
        if (tables) tables->release();
    }

    bool init_state(BpeTables* shared_tables) {
        tables = shared_tables;
        cache_slots = static_cast<CacheSlot*>(std::calloc(kCacheSize, sizeof(CacheSlot)));
        if (!cache_slots) return false;
        if (!cache_keys.reserve(1u << 20)) return false;
        if (!cache_ids.reserve(1u << 19)) return false;
        return true;
    }

    inline bool heap_push(const HeapItem& item) {
        if (!scratch_heap.push_back(item)) {
            oom = true;
            return false;
        }
        size_t i = scratch_heap.len - 1u;
        HeapItem* h = scratch_heap.data;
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

    inline HeapItem heap_pop() {
        HeapItem* h = scratch_heap.data;
        HeapItem top = h[0];
        HeapItem last = h[--scratch_heap.len];
        size_t n = scratch_heap.len;
        if (n > 0u) {
            size_t i = 0;
            while (true) {
                size_t l = (i << 1) + 1u;
                size_t r = l + 1u;
                size_t smallest = i;
                if (l < n && heap_less(h[l], last)) smallest = l;
                if (r < n && heap_less(h[r], smallest == i ? last : h[l])) smallest = r;
                if (smallest == i) break;
                h[i] = h[smallest];
                i = smallest;
            }
            h[i] = last;
        }
        return top;
    }

    __attribute__((noinline)) void bpe_small(const uint8_t* ptr, uint32_t len, int32_t* dst, uint32_t& dst_len) const {
        const BpeTables* t = tables;
        int32_t syms[kSmallPieceLimit];
        uint32_t ranks[kSmallPieceLimit];
        int32_t merged[kSmallPieceLimit];

        uint32_t n = len;
        for (uint32_t i = 0; i < n; ++i) {
            syms[i] = t->byte_token_ids[ptr[i]];
        }
        for (uint32_t i = 0; i + 1u < n; ++i) {
            uint32_t r = UINT32_MAX;
            int32_t m = -1;
            if (t->lookup_merge(syms[i], syms[i + 1u], r, m)) {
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
                    std::memmove(
                        ranks + best_i + 1u, ranks + best_i + 2u, tail_pairs * sizeof(uint32_t)
                    );
                    std::memmove(
                        merged + best_i + 1u, merged + best_i + 2u, tail_pairs * sizeof(int32_t)
                    );
                }
                uint32_t r = UINT32_MAX;
                int32_t m = -1;
                if (t->lookup_merge(syms[best_i], syms[best_i + 1u], r, m)) {
                    ranks[best_i] = r;
                    merged[best_i] = m;
                } else {
                    ranks[best_i] = UINT32_MAX;
                }
            }
            if (best_i > 0u) {
                uint32_t r = UINT32_MAX;
                int32_t m = -1;
                if (t->lookup_merge(syms[best_i - 1u], syms[best_i], r, m)) {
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

    __attribute__((noinline)) void bpe_large(const uint8_t* ptr, uint32_t len) {
        const BpeTables* t = tables;
        if (!scratch_syms.resize(len) || !scratch_prev.resize(len) || !scratch_next.resize(len)) {
            oom = true;
            return;
        }
        scratch_heap.clear();

        int32_t* syms = scratch_syms.data;
        uint32_t* prv_arr = scratch_prev.data;
        uint32_t* nxt_arr = scratch_next.data;

        for (uint32_t i = 0; i < len; ++i) {
            syms[i] = t->byte_token_ids[ptr[i]];
            prv_arr[i] = (i == 0u) ? UINT32_MAX : (i - 1u);
            nxt_arr[i] = (i + 1u == len) ? UINT32_MAX : (i + 1u);
        }
        for (uint32_t i = 0; i + 1u < len; ++i) {
            uint32_t r = 0;
            int32_t m = 0;
            if (t->lookup_merge(syms[i], syms[i + 1u], r, m)) {
                if (!heap_push(HeapItem{r, i, syms[i], syms[i + 1u], m})) return;
            }
        }

        while (scratch_heap.len > 0u) {
            HeapItem top = heap_pop();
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
                if (t->lookup_merge(syms[prv], top.merged_id, r, m)) {
                    if (!heap_push(HeapItem{r, prv, syms[prv], top.merged_id, m})) return;
                }
            }
            if (nnxt != UINT32_MAX) {
                uint32_t r = 0;
                int32_t m = 0;
                if (t->lookup_merge(top.merged_id, syms[nnxt], r, m)) {
                    if (!heap_push(HeapItem{r, pos, top.merged_id, syms[nnxt], m})) return;
                }
            }
        }

        scratch_piece_ids.clear();
        for (uint32_t i = 0; i != UINT32_MAX; i = nxt_arr[i]) {
            if (!scratch_piece_ids.push_back(syms[i])) {
                oom = true;
                return;
            }
        }
    }

    __attribute__((noinline)) void encode_piece(const uint8_t* ptr, uint32_t len, OutSink& out) {
        const BpeTables* t = tables;
        if (len == 1u) {
            if (!out.push_back(t->byte_token_ids[ptr[0]])) oom = true;
            return;
        }
        // Under ignore_merges, a piece present whole in model.vocab emits directly before any merge.
        if (t->ignore_merges && t->vocab_table) {
            int32_t vid = 0;
            if (t->lookup_vocab(ptr, len, vid)) {
                if (!out.push_back(vid)) oom = true;
                return;
            }
        }
        if (len == 2u) {
            int32_t b0 = t->byte_token_ids[ptr[0]];
            int32_t b1 = t->byte_token_ids[ptr[1]];
            uint32_t r = 0;
            int32_t m = 0;
            if (t->lookup_merge(b0, b1, r, m)) {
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
                bpe_small(ptr, len, tmp, n_out);
                piece_ids = tmp;
            } else {
                bpe_large(ptr, len);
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

        bpe_large(ptr, len);
        if (oom) return;
        if (!out.append(scratch_piece_ids.data, scratch_piece_ids.len)) oom = true;
    }

    template <uint32_t Mode>
    __attribute__((noinline)) uint8_t encode_doc_impl(
        const uint8_t* data, uint32_t len, bool check_nfc, bool truncate, OutSink& sink
    ) {
        if (len == 0u) return 0u;
        if (tables->contains_added_token(data, len)) return FALLBACK_HF;

        uint8_t scan_reason = check_nfc ? FALLBACK_NFC : FALLBACK_HF;
        size_t doc_start = sink.current_len();
        uint32_t pos = 0;
        while (pos < len) {
            if (__builtin_expect(truncate && sink.len >= sink.doc_limit, 0)) {
                if (!validate_remaining_tail(data, pos, len, check_nfc)) {
                    sink.rewind(doc_start);
                    return scan_reason;
                }
                return 0u;
            }
            uint32_t piece_end = 0;
            if (!scan_next_piece<Mode>(data, pos, len, piece_end, check_nfc)) {
                sink.rewind(doc_start);
                return scan_reason;
            }
            encode_piece(data + pos, piece_end - pos, sink);
            if (__builtin_expect(oom, 0)) {
                sink.rewind(doc_start);
                return FALLBACK_HF;
            }
            pos = piece_end;
        }
        return 0u;
    }

    using EncodeDocFn = uint8_t (BpeEncoder::*)(const uint8_t*, uint32_t, bool, bool, OutSink&);

    EncodeDocFn resolve_doc_encoder() const {
        if (tables->scanner_mode == SCANNER_QWEN2) return &BpeEncoder::encode_doc_impl<SCANNER_QWEN2>;
        if (tables->scanner_mode == SCANNER_O200K) return &BpeEncoder::encode_doc_impl<SCANNER_O200K>;
        if (tables->scanner_mode == SCANNER_TEKKEN) return &BpeEncoder::encode_doc_impl<SCANNER_TEKKEN>;
        return nullptr;
    }

    int encode_batch_impl(
        const uint8_t* data,
        const uint64_t* doc_offsets,
        uint32_t num_docs,
        bool check_nfc,
        uint64_t* out_token_offsets,
        uint8_t* out_fallback_flags,
        uint32_t& n_fallbacks
    ) {
        EncodeDocFn doc_fn = resolve_doc_encoder();
        if (!doc_fn) return -1;
        bool nfc = tables->has_nfc && check_nfc;
        OutSink sink{};
        sink.grow = &out_ids;

        out_token_offsets[0] = 0;
        for (uint32_t i = 0; i < num_docs; ++i) {
            uint64_t start = doc_offsets[i];
            uint64_t end = doc_offsets[i + 1u];
            uint64_t dlen = end - start;
            uint8_t reason = 0u;
            if (dlen > 0x7FFFFFFFull) {
                reason = FALLBACK_HF;
            } else if (dlen > 0u) {
                reason = (this->*doc_fn)(data + start, (uint32_t)dlen, nfc, false, sink);
                if (oom) {
                    out_ids.clear();
                    return -1;
                }
            }
            out_fallback_flags[i] = reason;
            if (reason != 0u) ++n_fallbacks;
            out_token_offsets[i + 1u] = (uint64_t)out_ids.len;
        }
        return 0;
    }

    int encode_arrow_batch_impl(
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
        EncodeDocFn doc_fn = resolve_doc_encoder();
        if (!doc_fn) return -1;
        bool nfc = tables->has_nfc && check_nfc;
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
                ? (this->*doc_fn)(data + start, (uint32_t)dlen, nfc, truncate, sink)
                : FALLBACK_HF;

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
                if (oom) return -1;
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
};

inline void seg_add(int32_t* tree, uint32_t tree_size, int32_t val) {
    uint32_t i = tree_size + (uint32_t)(val - 1);
    tree[i] = val;
    while (i > 1u) {
        i >>= 1;
        int32_t l = tree[i << 1];
        int32_t r = tree[(i << 1) | 1u];
        tree[i] = (l >= r) ? l : r;
    }
}

inline void seg_remove(int32_t* tree, uint32_t tree_size, int32_t val) {
    uint32_t i = tree_size + (uint32_t)(val - 1);
    tree[i] = 0;
    while (i > 1u) {
        i >>= 1;
        int32_t l = tree[i << 1];
        int32_t r = tree[(i << 1) | 1u];
        tree[i] = (l >= r) ? l : r;
    }
}

inline int32_t seg_search(const int32_t* tree, uint32_t tree_size, int32_t val) {
    uint32_t i = 1u;
    while (i < tree_size) {
        i = (tree[i << 1] >= val) ? (i << 1) : ((i << 1) | 1u);
    }
    return tree[i];
}

int pack_bfd_impl(
    PackScratch& s,
    const int32_t* in_ids,
    const void* in_offsets,
    uint8_t offset_width,
    uint32_t num_rows,
    int32_t seq_length,
    bool split_overflow,
    int32_t* out_ids,
    uint64_t out_ids_cap,
    int64_t* out_input_offsets,
    uint64_t out_bins_cap,
    int32_t* out_seq_lengths,
    uint64_t out_items_cap,
    int32_t* out_seq_offsets,
    uint32_t* out_num_bins,
    uint64_t* out_total_tokens,
    uint32_t* out_total_items
) {
    if (seq_length <= 0 || seq_length > (1 << 28)) return -1;
    if (offset_width != 4u && offset_width != 8u) return -1;
    if (!out_num_bins || !out_total_tokens || !out_total_items) return -1;
    if (num_rows > 0u && !in_offsets) return -1;

    s.frags.clear();
    const int32_t* off32 = (offset_width == 4u) ? static_cast<const int32_t*>(in_offsets) : nullptr;
    const int64_t* off64 = (offset_width == 8u) ? static_cast<const int64_t*>(in_offsets) : nullptr;
    uint64_t total_tokens = 0;

    for (uint32_t r = 0; r < num_rows; ++r) {
        int64_t start = off32 ? (int64_t)off32[r] : off64[r];
        int64_t end = off32 ? (int64_t)off32[r + 1u] : off64[r + 1u];
        if (start < 0 || end < start || (end > start && !in_ids)) return -1;
        int64_t len = end - start;
        if (len == 0) continue;
        if (!split_overflow) {
            int32_t flen = (len > seq_length) ? seq_length : (int32_t)len;
            if (!s.frags.push_back(PackFrag{start, flen})) return -1;
            total_tokens += (uint64_t)flen;
        } else {
            int64_t pos = start;
            while (pos < end) {
                int64_t rem = end - pos;
                int32_t flen = (rem > seq_length) ? seq_length : (int32_t)rem;
                if (!s.frags.push_back(PackFrag{pos, flen})) return -1;
                total_tokens += (uint64_t)flen;
                pos += flen;
            }
        }
    }

    if (s.frags.len == 0u) {
        if (out_input_offsets) out_input_offsets[0] = 0;
        if (out_seq_offsets) out_seq_offsets[0] = 0;
        *out_num_bins = 0u;
        *out_total_tokens = 0u;
        *out_total_items = 0u;
        return 0;
    }
    if (s.frags.len > (size_t)INT32_MAX) return -1;
    uint32_t num_frags = (uint32_t)s.frags.len;
    if (total_tokens > out_ids_cap || (uint64_t)num_frags > out_items_cap) return -1;
    if (!out_ids || !out_input_offsets || !out_seq_lengths || !out_seq_offsets) return -1;

    // Stable descending counting sort by length: ties stay in ascending fragment order.
    size_t count_len = (size_t)seq_length + 1u;
    if (!s.counts.resize(count_len) || !s.sorted_idx.resize(num_frags)) return -1;
    uint32_t* counts = s.counts.data;
    std::memset(counts, 0, count_len * sizeof(uint32_t));
    const PackFrag* frags = s.frags.data;
    for (uint32_t i = 0; i < num_frags; ++i) ++counts[frags[i].len];
    uint32_t acc = 0;
    for (int32_t L = seq_length; L >= 1; --L) {
        uint32_t c = counts[L];
        counts[L] = acc;
        acc += c;
    }
    uint32_t* sorted_idx = s.sorted_idx.data;
    for (uint32_t i = 0; i < num_frags; ++i) sorted_idx[counts[frags[i].len]++] = i;

    uint32_t tree_size = 1u;
    while (tree_size < (uint32_t)seq_length) tree_size <<= 1;
    if (!s.tree.resize((size_t)tree_size * 2u) ||
        !s.space_head.resize((size_t)seq_length) ||
        !s.space_tail.resize((size_t)seq_length) ||
        !s.bin_next_in_space.resize(num_frags) ||
        !s.bin_item_head.resize(num_frags) ||
        !s.bin_item_tail.resize(num_frags) ||
        !s.item_next.resize(num_frags)) {
        return -1;
    }
    int32_t* tree = s.tree.data;
    std::memset(tree, 0, (size_t)tree_size * 2u * sizeof(int32_t));
    uint32_t* space_head = s.space_head.data;
    uint32_t* space_tail = s.space_tail.data;
    std::memset(space_head, 0xFF, (size_t)seq_length * sizeof(uint32_t));
    std::memset(space_tail, 0xFF, (size_t)seq_length * sizeof(uint32_t));
    uint32_t* bin_next = s.bin_next_in_space.data;
    uint32_t* item_head = s.bin_item_head.data;
    uint32_t* item_tail = s.bin_item_tail.data;
    uint32_t* item_next = s.item_next.data;

    seg_add(tree, tree_size, seq_length);
    uint32_t num_bins = 0;

    for (uint32_t k = 0; k < num_frags; ++k) {
        uint32_t f = sorted_idx[k];
        int32_t flen = frags[f].len;
        int32_t space = seg_search(tree, tree_size, flen);
        uint32_t b;
        if (space < seq_length) {
            b = space_head[space];
            uint32_t nxt = bin_next[b];
            space_head[space] = nxt;
            if (nxt == UINT32_MAX) {
                space_tail[space] = UINT32_MAX;
                seg_remove(tree, tree_size, space);
            }
        } else {
            b = num_bins++;
            item_head[b] = UINT32_MAX;
            item_tail[b] = UINT32_MAX;
        }
        item_next[f] = UINT32_MAX;
        if (item_head[b] == UINT32_MAX) {
            item_head[b] = f;
        } else {
            item_next[item_tail[b]] = f;
        }
        item_tail[b] = f;

        int32_t rem = space - flen;
        if (rem > 0) {
            bin_next[b] = UINT32_MAX;
            if (space_head[rem] == UINT32_MAX) {
                space_head[rem] = b;
                space_tail[rem] = b;
                seg_add(tree, tree_size, rem);
            } else {
                bin_next[space_tail[rem]] = b;
                space_tail[rem] = b;
            }
        }
    }

    if ((uint64_t)num_bins > out_bins_cap) return -1;
    out_input_offsets[0] = 0;
    out_seq_offsets[0] = 0;
    int64_t tok_pos = 0;
    int32_t item_pos = 0;
    for (uint32_t b = 0; b < num_bins; ++b) {
        for (uint32_t f = item_head[b]; f != UINT32_MAX; f = item_next[f]) {
            const PackFrag& fr = frags[f];
            std::memcpy(out_ids + tok_pos, in_ids + fr.start, (size_t)fr.len * sizeof(int32_t));
            tok_pos += fr.len;
            out_seq_lengths[item_pos++] = fr.len;
        }
        out_input_offsets[b + 1u] = tok_pos;
        out_seq_offsets[b + 1u] = item_pos;
    }

    *out_num_bins = num_bins;
    *out_total_tokens = (uint64_t)tok_pos;
    *out_total_items = (uint32_t)item_pos;
    return 0;
}

Buf<uint32_t> g_scan_offsets;

template <uint32_t Mode>
int scan_debug_impl(
    const uint8_t* data,
    uint32_t len,
    const uint32_t** out_piece_offsets,
    uint32_t* out_num_pieces,
    uint8_t* out_fallback,
    bool has_nfc
) {
    g_scan_offsets.clear();
    if (!g_scan_offsets.push_back(0u)) return -1;
    uint32_t pos = 0;
    while (pos < len) {
        uint32_t piece_end = 0;
        if (!scan_next_piece<Mode>(data, pos, len, piece_end, has_nfc)) {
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

}  // namespace

extern "C" {

void* halo_bpe_create(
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
    const uint32_t* added_offsets
) {
    if (!byte_token_ids) return nullptr;
    BpeTables* tables = static_cast<BpeTables*>(std::calloc(1, sizeof(BpeTables)));
    if (!tables) return nullptr;
    tables->refcount = 1u;
    if (!tables->init(
            scanner_mode,
            has_nfc,
            ignore_merges,
            byte_token_ids,
            num_merges,
            merge_left,
            merge_right,
            merge_out,
            num_vocab,
            vocab_data,
            vocab_offsets,
            vocab_ids,
            num_added,
            added_data,
            added_offsets
        )) {
        tables->~BpeTables();
        std::free(tables);
        return nullptr;
    }
    BpeEncoder* enc = static_cast<BpeEncoder*>(std::calloc(1, sizeof(BpeEncoder)));
    if (!enc) {
        tables->release();
        return nullptr;
    }
    if (!enc->init_state(tables)) {
        enc->~BpeEncoder();
        std::free(enc);
        return nullptr;
    }
    return enc;
}

void* halo_bpe_clone_state(void* handle) {
    if (!handle) return nullptr;
    BpeEncoder* base = static_cast<BpeEncoder*>(handle);
    if (!base->tables) return nullptr;
    BpeEncoder* clone = static_cast<BpeEncoder*>(std::calloc(1, sizeof(BpeEncoder)));
    if (!clone) return nullptr;
    base->tables->retain();
    if (!clone->init_state(base->tables)) {
        clone->~BpeEncoder();
        std::free(clone);
        return nullptr;
    }
    return clone;
}

void halo_bpe_destroy(void* handle) {
    if (!handle) return;
    BpeEncoder* enc = static_cast<BpeEncoder*>(handle);
    enc->~BpeEncoder();
    std::free(enc);
}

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
    int rc = enc->encode_batch_impl(
        data, doc_offsets, num_docs, check_nfc != 0u, out_token_offsets, out_fallback_flags, n_fallbacks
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
    int rc = enc->encode_arrow_batch_impl(
        data,
        doc_offsets,
        offset_width,
        num_docs,
        check_nfc != 0u,
        truncate != 0u,
        cap,
        add_eos != 0u,
        eos_id,
        out_ids,
        out_ids_cap,
        out_token_offsets,
        kept,
        out_fallback_orig_indices,
        out_fallback_out_slots,
        out_fallback_reasons,
        n_fallbacks
    );
    if (rc != 0) return rc;

    *out_num_kept_docs = kept;
    *out_num_fallbacks = n_fallbacks;
    return 0;
}

int halo_pack_bfd(
    void* state_handle,
    const int32_t* in_ids,
    const void* in_offsets,
    uint8_t offset_width,
    uint32_t num_rows,
    int32_t seq_length,
    uint8_t split_overflow,
    int32_t* out_ids,
    uint64_t out_ids_cap,
    int64_t* out_input_offsets,
    uint64_t out_bins_cap,
    int32_t* out_seq_lengths,
    uint64_t out_items_cap,
    int32_t* out_seq_offsets,
    uint32_t* out_num_bins,
    uint64_t* out_total_tokens,
    uint32_t* out_total_items
) {
    if (split_overflow > 1u) return -1;
    if (state_handle) {
        BpeEncoder* enc = static_cast<BpeEncoder*>(state_handle);
        return pack_bfd_impl(
            enc->pack_scratch,
            in_ids,
            in_offsets,
            offset_width,
            num_rows,
            seq_length,
            split_overflow != 0u,
            out_ids,
            out_ids_cap,
            out_input_offsets,
            out_bins_cap,
            out_seq_lengths,
            out_items_cap,
            out_seq_offsets,
            out_num_bins,
            out_total_tokens,
            out_total_items
        );
    }
    PackScratch scratch;
    return pack_bfd_impl(
        scratch,
        in_ids,
        in_offsets,
        offset_width,
        num_rows,
        seq_length,
        split_overflow != 0u,
        out_ids,
        out_ids_cap,
        out_input_offsets,
        out_bins_cap,
        out_seq_lengths,
        out_items_cap,
        out_seq_offsets,
        out_num_bins,
        out_total_tokens,
        out_total_items
    );
}

int halo_bpe_scan_debug(
    uint32_t scanner_mode,
    uint8_t has_nfc,
    const uint8_t* data,
    uint32_t len,
    const uint32_t** out_piece_offsets,
    uint32_t* out_num_pieces,
    uint8_t* out_fallback
) {
    if (!out_piece_offsets || !out_num_pieces || !out_fallback) return -1;
    bool nfc = has_nfc != 0u;
    if (scanner_mode == SCANNER_QWEN2) {
        return scan_debug_impl<SCANNER_QWEN2>(data, len, out_piece_offsets, out_num_pieces, out_fallback, nfc);
    }
    if (scanner_mode == SCANNER_O200K) {
        return scan_debug_impl<SCANNER_O200K>(data, len, out_piece_offsets, out_num_pieces, out_fallback, nfc);
    }
    if (scanner_mode == SCANNER_TEKKEN) {
        return scan_debug_impl<SCANNER_TEKKEN>(data, len, out_piece_offsets, out_num_pieces, out_fallback, nfc);
    }
    return -1;
}

}  // extern "C"
