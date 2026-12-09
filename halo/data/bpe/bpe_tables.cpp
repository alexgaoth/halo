#include "unicode_tables.h"
#define HALO_BPE_UNICODE_TABLES_INCLUDED
#include "bpe_internal.h"

namespace halo_bpe {

uint8_t g_bmp_class[65536];
Buf<uint32_t> g_scan_offsets;

namespace {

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

}  // namespace

uint8_t classify_astral(uint32_t cp) {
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

bool BpeTables::init(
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
    const int32_t* bmp_ids,
    uint32_t num_astral,
    const uint32_t* astral_cps,
    const int32_t* astral_ids,
    uint8_t char_sp_split_flag,
    uint32_t num_unsafe_left,
    const uint32_t* unsafe_left_cps
) {
    if (mode > SCANNER_CHAR_SP) return false;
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

    if (ignore_merges && num_vocab > 0u) {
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
    }
    if (mode == SCANNER_CHAR_SP) {
        if (!bmp_ids || has_nfc || ignore_merges) return false;
        bmp_token_ids = static_cast<int32_t*>(std::malloc(65536u * sizeof(int32_t)));
        if (!bmp_token_ids) return false;
        std::memcpy(bmp_token_ids, bmp_ids, 65536u * sizeof(int32_t));
        if (num_astral > 0u) {
            if (num_astral > (1u << 24) || !astral_cps || !astral_ids) return false;
            uint32_t abits = 4;
            while ((1u << abits) < num_astral * 2u + 8u) ++abits;
            uint32_t acap = 1u << abits;
            astral_mask = acap - 1u;
            astral_table = static_cast<AstralSlot*>(std::calloc(acap, sizeof(AstralSlot)));
            if (!astral_table) return false;
            for (uint32_t i = 0; i < num_astral; ++i) {
                uint32_t cp = astral_cps[i];
                if (cp < 0x10000u) return false;
                uint32_t idx = hash_cp(cp) & astral_mask;
                while (true) {
                    AstralSlot& slot = astral_table[idx];
                    if (slot.cp == 0u) {
                        slot = AstralSlot{cp, astral_ids[i]};
                        break;
                    }
                    if (slot.cp == cp) break;
                    idx = (idx + 1u) & astral_mask;
                }
            }
        }
        if (char_sp_split_flag != 0u) {
            if (num_unsafe_left > kMaxCharSpUnsafeLeft || (num_unsafe_left > 0u && !unsafe_left_cps)) {
                return false;
            }
            char_sp_unsafe_bmp = static_cast<uint64_t*>(std::calloc(1024u, sizeof(uint64_t)));
            if (!char_sp_unsafe_bmp) return false;
            for (uint32_t i = 0; i < num_unsafe_left; ++i) {
                uint32_t cp = unsafe_left_cps[i];
                if (cp < 65536u) {
                    char_sp_unsafe_bmp[cp >> 6] |= (1ULL << (cp & 63u));
                } else {
                    char_sp_unsafe_astral[char_sp_unsafe_astral_len++] = cp;
                }
            }
            char_sp_split_enabled = true;
        }
    }
    if (!build_added_trie(num_added, added_data, added_offsets)) return false;
    return true;
}

bool BpeTables::build_added_trie(
    uint32_t num_added, const uint8_t* added_data, const uint32_t* added_offsets
) {
    for (int i = 0; i < 256; ++i) root_next[i] = -1;
    has_added = false;
    distinct_first_bytes = 0;
    trie_nodes.clear();
    trie_edges.clear();
    if (num_added == 0) return true;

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

namespace {

bool collect_added_patterns(const BpeTables& t, Buf<uint8_t>& out_data, Buf<uint32_t>& out_offsets) {
    out_data.clear();
    out_offsets.clear();
    if (!out_offsets.push_back(0u)) return false;
    if (!t.has_added || t.trie_nodes.len == 0u) return true;

    struct Frame {
        uint32_t node;
        uint32_t edge_idx;
    };
    Buf<Frame> stack;
    Buf<uint8_t> path;
    if (!stack.push_back(Frame{0u, 0u})) return false;
    while (stack.len > 0u) {
        Frame& fr = stack.data[stack.len - 1u];
        const TrieNode& n = t.trie_nodes.data[fr.node];
        if (fr.edge_idx == 0u && n.terminal && path.len > 0u) {
            if (!out_data.append(path.data, path.len)) return false;
            if (!out_offsets.push_back((uint32_t)out_data.len)) return false;
        }
        if (fr.edge_idx < n.edge_count) {
            const TrieEdge& e = t.trie_edges.data[n.edge_start + fr.edge_idx++];
            if (!path.push_back(e.ch) || !stack.push_back(Frame{e.next_node, 0u})) return false;
        } else {
            --stack.len;
            if (path.len > 0u) --path.len;
        }
    }
    return true;
}

}  // namespace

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

BpeTables::~BpeTables() {
    std::free(bmp_token_ids);
    std::free(astral_table);
    std::free(char_sp_unsafe_bmp);
    std::free(merge_table);
    std::free(vocab_table);
}

static inline void retain_tables(BpeTables* t) {
    __atomic_add_fetch(&t->refcount, 1u, __ATOMIC_RELAXED);
}

static inline void release_tables(BpeTables* t) {
    if (__atomic_sub_fetch(&t->refcount, 1u, __ATOMIC_ACQ_REL) == 0u) {
        t->~BpeTables();
        std::free(t);
    }
}

BpeEncoder::~BpeEncoder() {
    std::free(cache_slots);
    if (pack_scratch) {
        pack_scratch->~PackScratch();
        std::free(pack_scratch);
    }
    if (tables) release_tables(tables);
}

bool BpeEncoder::init_state(BpeTables* shared_tables) {
    tables = shared_tables;
    cache_slots = static_cast<CacheSlot*>(std::calloc(kCacheSize, sizeof(CacheSlot)));
    if (!cache_slots) return false;
    if (!cache_keys.reserve(1u << 20)) return false;
    if (!cache_ids.reserve(1u << 19)) return false;
    return true;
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
    const int32_t* bmp_ids,
    uint32_t num_astral,
    const uint32_t* astral_cps,
    const int32_t* astral_ids,
    uint8_t char_sp_split_flag,
    uint32_t num_unsafe_left,
    const uint32_t* unsafe_left_cps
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
            added_offsets,
            bmp_ids,
            num_astral,
            astral_cps,
            astral_ids,
            char_sp_split_flag,
            num_unsafe_left,
            unsafe_left_cps
        )) {
        tables->~BpeTables();
        std::free(tables);
        return nullptr;
    }
    BpeEncoder* enc = static_cast<BpeEncoder*>(std::calloc(1, sizeof(BpeEncoder)));
    if (!enc) {
        release_tables(tables);
        return nullptr;
    }
    if (!enc->init_state(tables)) {
        enc->~BpeEncoder();
        std::free(enc);
        return nullptr;
    }
    return enc;
}

namespace {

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

}  // namespace

#pragma GCC visibility push(default)
extern "C" {

void* halo_bpe_clone_state(void* handle) {
    if (!handle) return nullptr;
    BpeEncoder* base = static_cast<BpeEncoder*>(handle);
    if (!base->tables) return nullptr;
    BpeEncoder* clone = static_cast<BpeEncoder*>(std::calloc(1, sizeof(BpeEncoder)));
    if (!clone) return nullptr;
    retain_tables(base->tables);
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

void halo_bpe_free(void* ptr) {
    std::free(ptr);
}

int halo_bpe_add_added_patterns(
    void* handle, uint32_t num_extra, const uint8_t* extra_data, const uint32_t* extra_offsets
) {
    if (!handle) return -1;
    if (num_extra == 0u) return 0;
    if (!extra_offsets) return -1;
    BpeEncoder* enc = static_cast<BpeEncoder*>(handle);
    BpeTables* t = enc->tables;
    if (!t || __atomic_load_n(&t->refcount, __ATOMIC_ACQUIRE) != 1u) return -1;

    Buf<uint8_t> merged_data;
    Buf<uint32_t> merged_offsets;
    if (!collect_added_patterns(*t, merged_data, merged_offsets)) return -1;
    uint32_t extra_total = extra_offsets[num_extra];
    if (extra_total > 0u && !extra_data) return -1;
    for (uint32_t i = 0; i < num_extra; ++i) {
        uint32_t s = extra_offsets[i];
        uint32_t e = extra_offsets[i + 1u];
        if (e < s || e > extra_total) return -1;
        if (e == s) continue;
        uint32_t plen = e - s;
        if (merged_data.len > UINT32_MAX - (size_t)plen) return -1;
        if (!merged_data.append(extra_data + s, (size_t)plen)) return -1;
        if (!merged_offsets.push_back((uint32_t)merged_data.len)) return -1;
    }
    if (merged_offsets.len - 1u > UINT32_MAX) return -1;
    uint32_t total_pats = (uint32_t)(merged_offsets.len - 1u);
    return t->build_added_trie(
               total_pats, merged_data.len ? merged_data.data : nullptr, merged_offsets.data
           )
               ? 0
               : -1;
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
        if (!enc->pack_scratch) {
            enc->pack_scratch = static_cast<PackScratch*>(std::calloc(1, sizeof(PackScratch)));
            if (!enc->pack_scratch) return -1;
        }
        return pack_bfd_impl(
            *enc->pack_scratch, in_ids, in_offsets, offset_width, num_rows, seq_length, split_overflow != 0u,
            out_ids, out_ids_cap, out_input_offsets, out_bins_cap, out_seq_lengths, out_items_cap,
            out_seq_offsets, out_num_bins, out_total_tokens, out_total_items
        );
    }
    PackScratch scratch;
    return pack_bfd_impl(
        scratch, in_ids, in_offsets, offset_width, num_rows, seq_length, split_overflow != 0u,
        out_ids, out_ids_cap, out_input_offsets, out_bins_cap, out_seq_lengths, out_items_cap,
        out_seq_offsets, out_num_bins, out_total_tokens, out_total_items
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
        return scan_debug_qwen2(data, len, out_piece_offsets, out_num_pieces, out_fallback, nfc);
    }
    if (scanner_mode == SCANNER_O200K) {
        return scan_debug_o200k(data, len, out_piece_offsets, out_num_pieces, out_fallback, nfc);
    }
    if (scanner_mode == SCANNER_TEKKEN) {
        return scan_debug_tekken(data, len, out_piece_offsets, out_num_pieces, out_fallback, nfc);
    }
    return -1;
}

int halo_bpe_char_sp_split_info(
    void* handle,
    uint8_t* out_split_enabled,
    uint32_t* out_unsafe_cps,
    uint32_t max_cps,
    uint32_t* out_num_unsafe_cps
) {
    if (!handle || !out_split_enabled || !out_num_unsafe_cps) return -1;
    const BpeTables* t = static_cast<BpeEncoder*>(handle)->tables;
    if (!t) return -1;
    *out_split_enabled = t->char_sp_split_enabled ? 1u : 0u;
    uint32_t total = 0u;
    if (t->char_sp_split_enabled && t->char_sp_unsafe_bmp) {
        for (uint32_t w = 0; w < 1024u; ++w) {
            uint64_t bits = t->char_sp_unsafe_bmp[w];
            while (bits != 0u) {
                uint32_t b = (uint32_t)__builtin_ctzll(bits);
                uint32_t cp = (w << 6) | b;
                if (out_unsafe_cps && total < max_cps) out_unsafe_cps[total] = cp;
                ++total;
                bits &= bits - 1u;
            }
        }
        for (uint32_t i = 0; i < t->char_sp_unsafe_astral_len; ++i) {
            if (out_unsafe_cps && total < max_cps) {
                out_unsafe_cps[total] = t->char_sp_unsafe_astral[i];
            }
            ++total;
        }
    }
    *out_num_unsafe_cps = total;
    return 0;
}

}  // extern "C"
#pragma GCC visibility pop

}  // namespace halo_bpe

