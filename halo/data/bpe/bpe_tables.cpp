#include "unicode_tables.h"
#define HALO_BPE_UNICODE_TABLES_INCLUDED
#include "bpe_json_internal.h"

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
        if (fr.edge_idx == 0u && n.token_id != kTrieNonTerminal && path.len > 0u) {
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
    if (pack_scratch) destroy_pack_scratch(pack_scratch);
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
    const uint32_t* unsafe_left_cps,
    const int32_t* added_ids,
    uint8_t has_lstrip_added_flag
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
            unsafe_left_cps,
            added_ids,
            has_lstrip_added_flag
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
#ifdef HALO_SCANNER_QWEN2
    if (scanner_mode == SCANNER_QWEN2) {
        return scan_debug_qwen2(data, len, out_piece_offsets, out_num_pieces, out_fallback, nfc);
    }
#endif
#ifdef HALO_SCANNER_O200K
    if (scanner_mode == SCANNER_O200K) {
        return scan_debug_o200k(data, len, out_piece_offsets, out_num_pieces, out_fallback, nfc);
    }
#endif
#ifdef HALO_SCANNER_TEKKEN
    if (scanner_mode == SCANNER_TEKKEN) {
        return scan_debug_tekken(data, len, out_piece_offsets, out_num_pieces, out_fallback, nfc);
    }
#endif
    (void)scanner_mode;
    (void)data;
    (void)len;
    (void)nfc;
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


namespace {

enum NormalizerKind : uint8_t {
    NORM_NONE = 0u,
    NORM_NFC = 1u,
    NORM_REPLACE_SPACE_SP = 2u,
};

static bool parse_space_string_pattern(JsonParser& jp, Buf<uint8_t>& tmp, const char* err_msg) {
    bool saw_str = false;
    bool other_key = false;
    auto on_pat = [&](const uint8_t* pk, uint32_t pklen) -> bool {
        if (!str_eq(pk, pklen, "String")) {
            other_key = true;
            return jp.skip_value();
        }
        bool is_space = false;
        if (!jp.read_str_eq(tmp, " ", err_msg, is_space)) return false;
        if (!is_space) return jp.fail(err_msg);
        saw_str = true;
        return true;
    };
    if (!jp.parse_object(tmp, err_msg, on_pat)) return false;
    if (!saw_str || other_key) return jp.fail(err_msg);
    return true;
}

static bool parse_normalizer(JsonParser& jp, Buf<uint8_t>& tmp, NormalizerKind& norm_kind) {
    if (jp.consume_null()) {
        norm_kind = NORM_NONE;
        return true;
    }
    uint8_t type_kind = 0u;  // 1 = NFC, 2 = Replace
    bool pat_space_ok = false;
    bool content_sp_ok = false;
    bool saw_replace_field = false;
    bool other_key = false;
    auto on_field = [&](const uint8_t* key, uint32_t klen) -> bool {
        if (str_eq(key, klen, "type")) {
            size_t voff = 0;
            uint32_t vlen = 0;
            if (!jp.read_str_val(tmp, voff, vlen, "unsupported normalizer")) return false;
            if (str_eq(tmp.data + voff, vlen, "NFC")) {
                type_kind = 1u;
            } else if (str_eq(tmp.data + voff, vlen, "Replace")) {
                type_kind = 2u;
            } else {
                return jp.fail("unsupported normalizer");
            }
            return true;
        }
        if (str_eq(key, klen, "pattern")) {
            saw_replace_field = true;
            if (!parse_space_string_pattern(jp, tmp, "unsupported normalizer")) return false;
            pat_space_ok = true;
            return true;
        }
        if (str_eq(key, klen, "content")) {
            saw_replace_field = true;
            bool ok = false;
            if (!jp.read_str_eq(tmp, "\xE2\x96\x81", "unsupported normalizer", ok)) return false;
            if (!ok) return jp.fail("unsupported normalizer");
            content_sp_ok = true;
            return true;
        }
        other_key = true;
        return jp.skip_value();
    };
    if (!jp.parse_object(tmp, "unsupported normalizer", on_field)) return false;
    if (other_key) return jp.fail("unsupported normalizer");
    if (type_kind == 1u && !saw_replace_field) {
        norm_kind = NORM_NFC;
        return true;
    }
    if (type_kind == 2u && pat_space_ok && content_sp_ok) {
        norm_kind = NORM_REPLACE_SPACE_SP;
        return true;
    }
    return jp.fail("unsupported normalizer");
}

static bool parse_split_pretok(JsonParser& jp, Buf<uint8_t>& tmp, uint32_t& scanner_mode) {
    bool type_ok = false;
    bool pattern_ok = false;
    bool behavior_ok = false;
    bool invert_ok = false;
    uint32_t mode = 0u;
    auto on_field = [&](const uint8_t* key, uint32_t klen) -> bool {
        if (str_eq(key, klen, "type")) {
            return jp.read_str_eq(tmp, "Split", "unsupported pre_tokenizer step 0", type_ok);
        }
        if (str_eq(key, klen, "behavior")) {
            return jp.read_str_eq(tmp, "Isolated", "unsupported Split behavior", behavior_ok);
        }
        if (str_eq(key, klen, "invert")) {
            if (!jp.expect_false("unsupported Split invert flag")) return false;
            invert_ok = true;
            return true;
        }
        if (str_eq(key, klen, "pattern")) {
            bool saw_regex = false;
            bool other_key = false;
            auto on_pat = [&](const uint8_t* pk, uint32_t pklen) -> bool {
                if (!str_eq(pk, pklen, "Regex")) {
                    other_key = true;
                    return jp.skip_value();
                }
                size_t pvoff = 0;
                uint32_t pvlen = 0;
                if (!jp.read_str_val(tmp, pvoff, pvlen, "unsupported Split pattern")) return false;
                const uint8_t* pat = tmp.data + pvoff;
                if (str_eq(pat, pvlen, kQwen2Pattern)) {
                    mode = SCANNER_QWEN2;
                } else if (str_eq(pat, pvlen, kO200kPattern)) {
                    mode = SCANNER_O200K;
                } else if (str_eq(pat, pvlen, kTekkenPattern)) {
                    mode = SCANNER_TEKKEN;
                } else {
                    return jp.fail("unsupported Split regex");
                }
                saw_regex = true;
                return true;
            };
            if (!jp.parse_object(tmp, "unsupported Split pattern", on_pat)) return false;
            if (!saw_regex || other_key) return jp.fail("unsupported Split pattern");
            pattern_ok = true;
            return true;
        }
        return jp.skip_value();
    };
    if (!jp.parse_object(tmp, "unsupported pre_tokenizer step 0", on_field)) return false;
    if (!type_ok) return jp.fail("unsupported pre_tokenizer step 0");
    if (!pattern_ok) return jp.fail("unsupported Split pattern");
    if (!behavior_ok) return jp.fail("unsupported Split behavior");
    if (!invert_ok) return jp.fail("unsupported Split invert flag");
    scanner_mode = mode;
    return true;
}

static bool parse_bytelevel_pretok(JsonParser& jp, Buf<uint8_t>& tmp) {
    bool type_ok = false;
    bool prefix_ok = false;
    bool regex_ok = false;
    auto on_field = [&](const uint8_t* key, uint32_t klen) -> bool {
        if (str_eq(key, klen, "type")) {
            return jp.read_str_eq(tmp, "ByteLevel", "unsupported pre_tokenizer step 1", type_ok);
        }
        if (str_eq(key, klen, "add_prefix_space")) {
            if (!jp.expect_false("ByteLevel add_prefix_space is not false")) return false;
            prefix_ok = true;
            return true;
        }
        if (str_eq(key, klen, "use_regex")) {
            if (!jp.expect_false("ByteLevel use_regex is not false")) return false;
            regex_ok = true;
            return true;
        }
        return jp.skip_value();
    };
    if (!jp.parse_object(tmp, "unsupported pre_tokenizer step 1", on_field)) return false;
    if (!type_ok) return jp.fail("unsupported pre_tokenizer step 1");
    if (!prefix_ok) return jp.fail("ByteLevel add_prefix_space is not false");
    if (!regex_ok) return jp.fail("ByteLevel use_regex is not false");
    return true;
}

static bool parse_pre_tokenizer(JsonParser& jp, Buf<uint8_t>& tmp, uint32_t& scanner_mode) {
    uint8_t type_kind = 0u;  // 1 = Sequence, 2 = Split
    bool steps_ok = false;
    uint32_t seq_mode = 0u;
    bool split_pat_ok = false;
    bool split_beh_ok = false;
    bool split_inv_ok = false;
    bool saw_split_field = false;
    bool other_key = false;
    auto on_field = [&](const uint8_t* key, uint32_t klen) -> bool {
        if (str_eq(key, klen, "type")) {
            size_t voff = 0;
            uint32_t vlen = 0;
            if (!jp.read_str_val(tmp, voff, vlen, "pre_tokenizer is not a supported Sequence or Split")) {
                return false;
            }
            if (str_eq(tmp.data + voff, vlen, "Sequence")) {
                type_kind = 1u;
            } else if (str_eq(tmp.data + voff, vlen, "Split")) {
                type_kind = 2u;
            } else {
                return jp.fail("pre_tokenizer is not a supported Sequence or Split");
            }
            return true;
        }
        if (str_eq(key, klen, "pretokenizers")) {
            if (!jp.consume('[') || jp.consume(']')) return jp.fail("pre_tokenizer is not a 2-step Sequence");
            if (!parse_split_pretok(jp, tmp, seq_mode)) return false;
            if (!jp.consume(',')) return jp.fail("pre_tokenizer is not a 2-step Sequence");
            if (!parse_bytelevel_pretok(jp, tmp)) return false;
            if (!jp.consume(']')) return jp.fail("pre_tokenizer is not a 2-step Sequence");
            steps_ok = true;
            return true;
        }
        if (str_eq(key, klen, "pattern")) {
            saw_split_field = true;
            if (!parse_space_string_pattern(jp, tmp, "unsupported Split pattern")) return false;
            split_pat_ok = true;
            return true;
        }
        if (str_eq(key, klen, "behavior")) {
            saw_split_field = true;
            bool ok = false;
            if (!jp.read_str_eq(tmp, "MergedWithPrevious", "unsupported Split behavior", ok)) return false;
            if (!ok) return jp.fail("unsupported Split behavior");
            split_beh_ok = true;
            return true;
        }
        if (str_eq(key, klen, "invert")) {
            saw_split_field = true;
            if (!jp.expect_false("unsupported Split invert flag")) return false;
            split_inv_ok = true;
            return true;
        }
        other_key = true;
        return jp.skip_value();
    };
    if (!jp.parse_object(tmp, "pre_tokenizer is not a supported Sequence or Split", on_field)) return false;
    if (type_kind == 1u && steps_ok && !saw_split_field) {
        scanner_mode = seq_mode;
        return true;
    }
    if (type_kind == 2u && !steps_ok && !other_key && split_pat_ok && split_beh_ok && split_inv_ok) {
        scanner_mode = SCANNER_CHAR_SP;
        return true;
    }
    return jp.fail("pre_tokenizer is not a supported Sequence or Split");
}

static bool parse_added_tokens(
    JsonParser& jp,
    Buf<uint8_t>& tmp,
    Buf<uint8_t>& cat,
    Buf<uint8_t>& added_raw,
    Buf<uint32_t>& added_offsets,
    Buf<uint8_t>& added_norm,
    Buf<int32_t>& added_ids,
    bool& has_lstrip_added
) {
    added_raw.clear();
    added_offsets.clear();
    added_norm.clear();
    added_ids.clear();
    has_lstrip_added = false;
    if (!added_offsets.push_back(0u)) return jp.fail("allocation failed");
    if (jp.consume_null()) return true;
    return jp.parse_array("added_tokens is not a list", [&]() -> bool {
        bool saw_content = false;
        bool saw_id = false;
        int32_t tid = kTrieFallback;
        bool lstrip = false;
        bool rstrip = false;
        bool single_word = false;
        uint8_t norm = 2u;
        cat.clear();
        auto on_field = [&](const uint8_t* key, uint32_t klen) -> bool {
            if (str_eq(key, klen, "content")) {
                cat.clear();
                size_t voff = 0;
                uint32_t vlen = 0;
                if (!jp.read_str_val(cat, voff, vlen, "malformed added_tokens entry")) return false;
                saw_content = vlen > 0u;
                return true;
            }
            if (str_eq(key, klen, "id")) {
                if (!jp.read_nonneg_int32(tid)) {
                    return jp.has_err ? false : jp.fail("malformed added_tokens entry");
                }
                saw_id = true;
                return true;
            }
            if (str_eq(key, klen, "lstrip")) return jp.read_bool(lstrip) || jp.fail("malformed added_tokens entry");
            if (str_eq(key, klen, "rstrip")) return jp.read_bool(rstrip) || jp.fail("malformed added_tokens entry");
            if (str_eq(key, klen, "single_word")) return jp.read_bool(single_word) || jp.fail("malformed added_tokens entry");
            if (str_eq(key, klen, "normalized")) {
                bool b = false;
                if (jp.read_bool(b)) {
                    norm = b ? 1u : 0u;
                } else if (jp.consume_null()) {
                    norm = 2u;
                } else {
                    return jp.fail("malformed added_tokens entry");
                }
                return true;
            }
            return jp.skip_value();
        };
        if (!jp.parse_object(tmp, "malformed added_tokens entry", on_field)) return false;
        if (!saw_content) return jp.fail("malformed added_tokens entry");
        if (lstrip) has_lstrip_added = true;
        int32_t native_id = (saw_id && !lstrip && !rstrip && !single_word && norm == 0u) ? tid : kTrieFallback;
        if (added_raw.len + cat.len > 0xFFFFFFFFull) return jp.fail("added_tokens payload exceeds uint32");
        if (!added_raw.append(cat.data, cat.len) || !added_offsets.push_back((uint32_t)added_raw.len) ||
            !added_norm.push_back(norm) || !added_ids.push_back(native_id)) {
            return jp.fail("allocation failed");
        }
        return true;
    });
}

static bool parse_empty_or_null_str(JsonParser& jp, Buf<uint8_t>& tmp, const char* err_msg) {
    if (jp.consume_null()) return true;
    size_t voff = 0;
    uint32_t vlen = 0;
    if (!jp.read_string(tmp, voff, vlen)) return jp.has_err ? false : jp.fail(err_msg);
    if (vlen != 0u) return jp.fail(err_msg);
    return true;
}

static bool parse_model(
    JsonParser& jp,
    Buf<uint8_t>& tmp,
    Buf<uint8_t>& cat,
    VocabStrMap& vmap,
    Buf<int32_t>& merge_left,
    Buf<int32_t>& merge_right,
    Buf<int32_t>& merge_out,
    CharSpSplitInfo& split_info,
    bool& ignore_merges,
    bool& byte_fallback,
    bool& has_unk_token
) {
    bool type_ok = false;
    bool saw_vocab = false;
    bool saw_merges = false;
    bool merges_parsed = false;
    ignore_merges = false;
    byte_fallback = false;
    has_unk_token = false;
    const uint8_t* merges_start = nullptr;
    const uint8_t* merges_end = nullptr;

    auto on_field = [&](const uint8_t* key, uint32_t klen) -> bool {
        if (str_eq(key, klen, "type")) {
            return jp.read_str_eq(tmp, "BPE", "model is not BPE", type_ok);
        }
        if (str_eq(key, klen, "dropout")) {
            return jp.consume_null() || jp.fail("non-null BPE dropout");
        }
        if (str_eq(key, klen, "byte_fallback")) {
            bool b = false;
            if (!jp.read_bool(b)) return jp.fail("invalid BPE byte_fallback flag");
            byte_fallback = b;
            return true;
        }
        if (str_eq(key, klen, "continuing_subword_prefix")) {
            return parse_empty_or_null_str(jp, tmp, "non-empty continuing_subword_prefix");
        }
        if (str_eq(key, klen, "end_of_word_suffix")) {
            return parse_empty_or_null_str(jp, tmp, "non-empty end_of_word_suffix");
        }
        if (str_eq(key, klen, "ignore_merges")) {
            bool b = false;
            if (!jp.read_bool(b)) return jp.fail("invalid BPE ignore_merges flag");
            ignore_merges = b;
            return true;
        }
        if (str_eq(key, klen, "unk_token")) {
            if (jp.consume_null()) {
                has_unk_token = false;
                return true;
            }
            if (!jp.skip_string()) return false;
            has_unk_token = true;
            return true;
        }
        if (str_eq(key, klen, "vocab")) {
            if (!parse_vocab(jp, vmap)) return false;
            saw_vocab = true;
            merges_parsed = false;
            return true;
        }
        if (str_eq(key, klen, "merges")) {
            jp.skip_ws();
            merges_start = jp.p;
            if (saw_vocab) {
                if (!parse_merges_array(jp, vmap, tmp, cat, merge_left, merge_right, merge_out, split_info)) {
                    return false;
                }
                merges_parsed = true;
            } else {
                if (jp.p >= jp.end || *jp.p != '[') return jp.fail("malformed BPE merges");
                if (!jp.skip_value()) return false;
                merges_parsed = false;
            }
            merges_end = jp.p;
            saw_merges = true;
            return true;
        }
        return jp.skip_value();
    };
    if (!jp.parse_object(tmp, "model is not BPE", on_field)) return false;

    if (!type_ok) return jp.fail("model is not BPE");
    if (!saw_vocab) return jp.fail("malformed BPE vocab");
    if (!saw_merges) return jp.fail("malformed BPE merges");
    if (!merges_parsed) {
        JsonParser mp{merges_start, merges_end, jp.err_buf, jp.err_cap, jp.has_err};
        bool ok = parse_merges_array(mp, vmap, tmp, cat, merge_left, merge_right, merge_out, split_info);
        jp.has_err = mp.has_err;
        if (!ok) return false;
    }
    return true;
}

static inline bool has_non_ascii(const uint8_t* ptr, uint32_t len) {
    for (uint32_t i = 0; i < len; ++i) {
        if (ptr[i] >= 0x80u) return true;
    }
    return false;
}

template <typename T>
static inline bool append_pod(Buf<uint8_t>& buf, const T& val) {
    return buf.append(reinterpret_cast<const uint8_t*>(&val), sizeof(T));
}

static bool pack_meta_buf(
    bool has_nfc,
    uint32_t vocab_count,
    uint32_t extra_added,
    const Buf<uint8_t>& added_raw,
    const Buf<uint32_t>& added_offsets,
    const Buf<uint8_t>& added_norm,
    const int32_t* native_added_ids,
    Buf<uint8_t>& out
) {
    uint32_t nfc_u32 = has_nfc ? 1u : 0u;
    size_t n_added = added_norm.len;
    uint32_t num_probes = (uint32_t)((n_added < kMaxSpecialProbes) ? n_added : kMaxSpecialProbes);
    if (!append_pod(out, nfc_u32) || !append_pod(out, num_probes)) {
        return false;
    }
    for (uint32_t i = 0; i < num_probes; ++i) {
        uint32_t off = added_offsets.data[i];
        uint32_t len = added_offsets.data[i + 1u] - off;
        if (!append_pod(out, len) || !out.append(added_raw.data + off, len)) return false;
    }
    size_t nfc_count_off = out.len;
    uint32_t num_nfc_cands = 0u;
    if (!append_pod(out, num_nfc_cands)) return false;
    if (has_nfc) {
        for (size_t i = 0; i < n_added; ++i) {
            uint32_t off = added_offsets.data[i];
            uint32_t len = added_offsets.data[i + 1u] - off;
            if (added_norm.data[i] == 1u && has_non_ascii(added_raw.data + off, len)) {
                ++num_nfc_cands;
                if (!append_pod(out, len) || !out.append(added_raw.data + off, len)) return false;
            }
        }
        std::memcpy(out.data + nfc_count_off, &num_nfc_cands, sizeof(num_nfc_cands));
    }
    if (!append_pod(out, vocab_count) || !append_pod(out, extra_added)) return false;
    size_t simple_count_off = out.len;
    uint32_t num_simple = 0u;
    if (!append_pod(out, num_simple)) return false;
    if (native_added_ids) {
        for (size_t i = 0; i < n_added && num_simple < kMaxSpecialProbes; ++i) {
            if (native_added_ids[i] < 0) continue;
            uint32_t off = added_offsets.data[i];
            uint32_t len = added_offsets.data[i + 1u] - off;
            ++num_simple;
            if (!append_pod(out, native_added_ids[i]) || !append_pod(out, len) ||
                !out.append(added_raw.data + off, len)) {
                return false;
            }
        }
        std::memcpy(out.data + simple_count_off, &num_simple, sizeof(num_simple));
    }
    return out.len <= UINT32_MAX;
}

static bool build_from_json(JsonParser& jp, BpeEncoder*& out_enc, Buf<uint8_t>& meta_buf) {
    Buf<uint8_t> tmp, cat, added_raw, added_norm;
    Buf<uint32_t> added_offsets;
    Buf<int32_t> added_ids;
    if (!added_offsets.push_back(0u)) return jp.fail("allocation failed");
    VocabStrMap vmap;
    Buf<int32_t> merge_left, merge_right, merge_out;
    CharSpSplitInfo split_info;
    NormalizerKind norm_kind = NORM_NONE;
    bool ignore_merges = false;
    bool byte_fallback = false;
    bool has_unk_token = false;
    bool has_lstrip_added = false;
    bool saw_pretok = false;
    bool saw_model = false;
    uint32_t scanner_mode = 0u;

    auto on_root = [&](const uint8_t* key, uint32_t klen) -> bool {
        if (str_eq(key, klen, "padding")) return jp.consume_null() || jp.fail("backend padding is enabled");
        if (str_eq(key, klen, "truncation")) return jp.consume_null() || jp.fail("backend truncation is enabled");
        if (str_eq(key, klen, "normalizer")) return parse_normalizer(jp, tmp, norm_kind);
        if (str_eq(key, klen, "pre_tokenizer")) {
            if (!parse_pre_tokenizer(jp, tmp, scanner_mode)) return false;
            saw_pretok = true;
            return true;
        }
        if (str_eq(key, klen, "model")) {
            if (!parse_model(
                    jp, tmp, cat, vmap, merge_left, merge_right, merge_out, split_info,
                    ignore_merges, byte_fallback, has_unk_token
                )) {
                return false;
            }
            saw_model = true;
            return true;
        }
        if (str_eq(key, klen, "added_tokens")) {
            return parse_added_tokens(jp, tmp, cat, added_raw, added_offsets, added_norm, added_ids, has_lstrip_added);
        }
        return jp.skip_value();
    };
    if (!jp.parse_object(tmp, "malformed JSON: expected root object", on_root)) return false;

    jp.skip_ws();
    if (jp.p != jp.end) return jp.fail("malformed JSON: trailing data");
    if (!saw_pretok) return jp.fail("pre_tokenizer is not a supported Sequence or Split");
    if (!saw_model) return jp.fail("model is not BPE");
    if (merge_left.len > UINT32_MAX || added_norm.len > UINT32_MAX) {
        return jp.fail("table size exceeds uint32");
    }

    uint32_t extra_added = 0u;
    for (size_t i = 0; i < added_norm.len; ++i) {
        uint32_t off = added_offsets.data[i];
        int32_t dummy = 0;
        if (!vmap.find(added_raw.data + off, added_offsets.data[i + 1u] - off, dummy)) ++extra_added;
    }

    int32_t byte_ids[256];
    for (int i = 0; i < 256; ++i) byte_ids[i] = -1;

    if (scanner_mode == SCANNER_CHAR_SP) {
        if (norm_kind != NORM_REPLACE_SPACE_SP) return jp.fail("unsupported normalizer");
        if (!byte_fallback) return jp.fail("char-BPE requires byte_fallback");
        if (ignore_merges) return jp.fail("char-BPE with ignore_merges is unsupported");
        for (size_t i = 0; i < added_norm.len; ++i) {
            if (added_norm.data[i] != 0u) {
                return jp.fail("char-BPE with normalized added_tokens is unsupported");
            }
        }
        Buf<int32_t> bmp_ids;
        Buf<uint32_t> astral_cps;
        Buf<int32_t> astral_ids;
        if (!extract_char_vocab_tables(jp, vmap, byte_ids, bmp_ids, astral_cps, astral_ids)) return false;
        for (int b = 0; b < 256; ++b) {
            if (byte_ids[b] < 0) return jp.fail("vocab missing required <0xXX> byte fallback symbol");
        }
        if (bmp_ids.data[0x2581u] < 0) return jp.fail("vocab missing required U+2581 symbol");
        // Normalizer maps every ASCII space to U+2581; bake it into the BMP lookup table.
        bmp_ids.data[' '] = bmp_ids.data[0x2581u];
        if (astral_cps.len > UINT32_MAX) return jp.fail("table size exceeds uint32");
        if (!pack_meta_buf(false, vmap.count, extra_added, added_raw, added_offsets, added_norm, nullptr, meta_buf)) {
            return jp.fail("allocation failed");
        }
        out_enc = create_encoder_from_tables(
            SCANNER_CHAR_SP,
            0u,
            0u,
            byte_ids,
            (uint32_t)merge_left.len,
            merge_left.len ? merge_left.data : nullptr,
            merge_right.len ? merge_right.data : nullptr,
            merge_out.len ? merge_out.data : nullptr,
            0u,
            nullptr,
            nullptr,
            nullptr,
            (uint32_t)added_norm.len,
            added_raw.len ? added_raw.data : nullptr,
            added_offsets.data,
            bmp_ids.data,
            (uint32_t)astral_cps.len,
            astral_cps.len ? astral_cps.data : nullptr,
            astral_ids.len ? astral_ids.data : nullptr,
            split_info.disabled ? 0u : 1u,
            split_info.disabled ? 0u : split_info.len,
            (!split_info.disabled && split_info.len) ? split_info.cps : nullptr
        );
        return out_enc != nullptr || jp.fail("native BPE encoder initialization failed");
    }

    if (norm_kind != NORM_NONE && norm_kind != NORM_NFC) return jp.fail("unsupported normalizer");
    if (byte_fallback) return jp.fail("BPE byte_fallback is enabled");
    if (has_unk_token) return jp.fail("non-null BPE unk_token");
    bool has_nfc = (norm_kind == NORM_NFC);

    Buf<uint8_t> vocab_raw;
    Buf<uint32_t> vocab_offsets;
    Buf<int32_t> vocab_ids;
    if (!extract_byte_vocab_tables(jp, vmap, ignore_merges, byte_ids, vocab_raw, vocab_offsets, vocab_ids)) {
        return false;
    }
    for (int b = 0; b < 256; ++b) {
        if (byte_ids[b] < 0) return jp.fail("vocab missing required ByteLevel base symbol");
    }

    if (vocab_ids.len > UINT32_MAX) return jp.fail("table size exceeds uint32");
    const int32_t* native_ids = (!has_nfc && !has_lstrip_added && added_ids.len) ? added_ids.data : nullptr;
    if (!pack_meta_buf(has_nfc, vmap.count, extra_added, added_raw, added_offsets, added_norm, native_ids, meta_buf)) {
        return jp.fail("allocation failed");
    }

    out_enc = create_encoder_from_tables(
        scanner_mode,
        has_nfc ? 1u : 0u,
        ignore_merges ? 1u : 0u,
        byte_ids,
        (uint32_t)merge_left.len,
        merge_left.len ? merge_left.data : nullptr,
        merge_right.len ? merge_right.data : nullptr,
        merge_out.len ? merge_out.data : nullptr,
        (uint32_t)vocab_ids.len,
        vocab_raw.len ? vocab_raw.data : nullptr,
        ignore_merges ? vocab_offsets.data : nullptr,
        vocab_ids.len ? vocab_ids.data : nullptr,
        (uint32_t)added_norm.len,
        added_raw.len ? added_raw.data : nullptr,
        added_offsets.data,
        nullptr,
        0u,
        nullptr,
        nullptr,
        0u,
        0u,
        nullptr,
        native_ids,
        has_lstrip_added ? 1u : 0u
    );
    return out_enc != nullptr || jp.fail("native BPE encoder initialization failed");
}

}  // namespace

#pragma GCC visibility push(default)
extern "C" void* halo_bpe_create_from_json(
    const uint8_t* json_bytes,
    uint64_t json_len,
    uint8_t** out_meta_buf,
    uint32_t* out_meta_len,
    char* err_buf,
    uint32_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_meta_buf) *out_meta_buf = nullptr;
    if (out_meta_len) *out_meta_len = 0u;
    JsonParser jp{json_bytes, json_bytes ? (json_bytes + json_len) : nullptr, err_buf, err_cap, false};
    if (!json_bytes || json_len == 0u || !out_meta_buf || !out_meta_len) {
        jp.fail("invalid arguments");
        return nullptr;
    }
    BpeEncoder* enc = nullptr;
    Buf<uint8_t> meta_buf;
    if (!build_from_json(jp, enc, meta_buf)) return nullptr;
    *out_meta_buf = meta_buf.data;
    *out_meta_len = (uint32_t)meta_buf.len;
    meta_buf.data = nullptr;
    return enc;
}
#pragma GCC visibility pop


}  // namespace halo_bpe
