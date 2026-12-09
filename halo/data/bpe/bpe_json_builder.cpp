#include "bpe_internal.h"

namespace halo_bpe {

namespace {

constexpr uint32_t kMaxSpecialProbes = 8u;
constexpr int kMaxJsonDepth = 128;

constexpr char kQwen2Pattern[] =
    R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";
constexpr char kO200kPattern[] =
    R"re([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";
constexpr char kTekkenPattern[] =
    R"re([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";

static inline bool str_eq(const uint8_t* a, uint32_t alen, const char* lit) {
    size_t llen = std::strlen(lit);
    return alen == llen && std::memcmp(a, lit, llen) == 0;
}

struct JsonParser {
    const uint8_t* p;
    const uint8_t* end;
    char* err_buf;
    uint32_t err_cap;
    bool has_err = false;

    bool fail(const char* msg) {
        if (!has_err && err_buf && err_cap > 0u) {
            size_t n = std::strlen(msg);
            if (n >= err_cap) n = err_cap - 1u;
            std::memcpy(err_buf, msg, n);
            err_buf[n] = '\0';
        }
        has_err = true;
        return false;
    }

    inline void skip_ws() {
        while (p < end) {
            uint8_t c = *p;
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++p;
            else break;
        }
    }

    inline bool consume(uint8_t ch) {
        skip_ws();
        if (p < end && *p == ch) {
            ++p;
            return true;
        }
        return false;
    }

    inline bool consume_lit(const char* lit, size_t n) {
        skip_ws();
        if ((size_t)(end - p) >= n && std::memcmp(p, lit, n) == 0) {
            p += n;
            return true;
        }
        return false;
    }

    inline bool consume_null() { return consume_lit("null", 4); }

    inline bool read_bool(bool& out) {
        if (consume_lit("true", 4)) {
            out = true;
            return true;
        }
        if (consume_lit("false", 5)) {
            out = false;
            return true;
        }
        return false;
    }

    static inline int hex_val(uint8_t c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    bool parse_hex4(uint32_t& out) {
        if (end - p < 4) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int d = hex_val(p[i]);
            if (d < 0) return false;
            v = (v << 4) | (uint32_t)d;
        }
        p += 4;
        out = v;
        return true;
    }

    static inline bool append_utf8(Buf<uint8_t>& out, uint32_t cp) {
        if (cp < 0x80u) return out.push_back((uint8_t)cp);
        if (cp < 0x800u) {
            uint8_t b[2] = {(uint8_t)(0xC0u | (cp >> 6)), (uint8_t)(0x80u | (cp & 0x3Fu))};
            return out.append(b, 2);
        }
        if (cp < 0x10000u) {
            uint8_t b[3] = {
                (uint8_t)(0xE0u | (cp >> 12)),
                (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu)),
                (uint8_t)(0x80u | (cp & 0x3Fu)),
            };
            return out.append(b, 3);
        }
        uint8_t b[4] = {
            (uint8_t)(0xF0u | (cp >> 18)),
            (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu)),
            (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu)),
            (uint8_t)(0x80u | (cp & 0x3Fu)),
        };
        return out.append(b, 4);
    }

    bool decode_unicode_escape(uint32_t& cp) {
        if (!parse_hex4(cp)) return fail("malformed JSON: invalid unicode escape");
        if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (end - p < 6 || p[0] != '\\' || p[1] != 'u') {
                return fail("malformed JSON: unpaired high surrogate");
            }
            p += 2;
            uint32_t lo = 0;
            if (!parse_hex4(lo) || lo < 0xDC00u || lo > 0xDFFFu) {
                return fail("malformed JSON: unpaired high surrogate");
            }
            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            return fail("malformed JSON: unpaired low surrogate");
        }
        return true;
    }

    bool parse_string(Buf<uint8_t>* out, size_t* start_off, uint32_t* out_len) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        if (out && start_off) *start_off = out->len;
        const uint8_t* seg = p;
        while (p < end) {
            uint8_t c = *p;
            if (c == '"') {
                if (out) {
                    if (p > seg && !out->append(seg, (size_t)(p - seg))) return fail("allocation failed");
                    size_t total = out->len - *start_off;
                    if (total > UINT32_MAX) return fail("JSON string exceeds 32-bit length");
                    *out_len = (uint32_t)total;
                }
                ++p;
                return true;
            }
            if (c < 0x20u) return fail("malformed JSON: unescaped control character");
            if (c == '\\') {
                if (out && p > seg && !out->append(seg, (size_t)(p - seg))) return fail("allocation failed");
                ++p;
                if (p >= end) return fail("malformed JSON: truncated escape");
                uint8_t e = *p++;
                if (e == 'u') {
                    uint32_t cp = 0;
                    if (!decode_unicode_escape(cp)) return false;
                    if (out && !append_utf8(*out, cp)) return fail("allocation failed");
                    seg = p;
                    continue;
                }
                static const char kEscSrc[] = "\"\\/bfnrt";
                static const char kEscDst[] = "\"\\/\b\f\n\r\t";
                const char* hit = (e != 0) ? std::strchr(kEscSrc, (int)e) : nullptr;
                if (!hit) return fail("malformed JSON: invalid escape");
                if (out && !out->push_back((uint8_t)kEscDst[hit - kEscSrc])) return fail("allocation failed");
                seg = p;
                continue;
            }
            ++p;
        }
        return fail("malformed JSON: unterminated string");
    }

    bool read_string(Buf<uint8_t>& out, size_t& start_off, uint32_t& out_len) {
        return parse_string(&out, &start_off, &out_len);
    }

    bool skip_string() {
        return parse_string(nullptr, nullptr, nullptr) || (has_err ? false : fail("malformed JSON: expected string"));
    }

    bool read_str_val(Buf<uint8_t>& out, size_t& off, uint32_t& len, const char* type_err) {
        if (!read_string(out, off, len)) return has_err ? false : fail(type_err);
        return true;
    }

    bool read_str_eq(Buf<uint8_t>& out, const char* lit, const char* type_err, bool& matched) {
        size_t off = 0;
        uint32_t len = 0;
        if (!read_str_val(out, off, len, type_err)) return false;
        matched = str_eq(out.data + off, len, lit);
        return true;
    }

    bool expect_false(const char* err) {
        bool b = true;
        if (!read_bool(b) || b) return fail(err);
        return true;
    }

    template <typename Fn>
    bool parse_object(Buf<uint8_t>& tmp, const char* open_err, Fn&& on_field) {
        if (!consume('{')) return fail(open_err);
        if (consume('}')) return true;
        while (true) {
            tmp.clear();
            size_t koff = 0;
            uint32_t klen = 0;
            if (!read_string(tmp, koff, klen)) return fail("malformed JSON: expected key");
            if (!consume(':')) return fail("malformed JSON: expected ':'");
            if (!on_field(tmp.data + koff, klen)) return false;
            if (consume(',')) continue;
            if (consume('}')) return true;
            return fail("malformed JSON: expected ',' or '}'");
        }
    }

    template <typename Fn>
    bool parse_array(const char* open_err, Fn&& on_elem) {
        if (!consume('[')) return fail(open_err);
        if (consume(']')) return true;
        while (true) {
            if (!on_elem()) return false;
            if (consume(',')) continue;
            if (consume(']')) return true;
            return fail("malformed JSON: expected ',' or ']'");
        }
    }

    bool read_nonneg_int32(int32_t& out) {
        skip_ws();
        if (p >= end || *p < '0' || *p > '9') return false;
        uint64_t val = 0;
        if (*p == '0') {
            ++p;
            if (p < end && *p >= '0' && *p <= '9') return fail("malformed JSON: leading zero");
        } else {
            while (p < end && *p >= '0' && *p <= '9') {
                val = val * 10u + (uint64_t)(*p - '0');
                if (val > 0x7FFFFFFFull) return fail("BPE vocab token id out of int32 range");
                ++p;
            }
        }
        if (p < end && (*p == '.' || *p == 'e' || *p == 'E')) {
            return fail("non-integer BPE vocab token id");
        }
        out = (int32_t)val;
        return true;
    }

    bool skip_digits(const char* err) {
        if (p >= end || *p < '0' || *p > '9') return fail(err);
        while (p < end && *p >= '0' && *p <= '9') ++p;
        return true;
    }

    bool skip_number() {
        if (p < end && *p == '-') ++p;
        if (p < end && *p == '0') {
            ++p;
        } else if (!skip_digits("malformed JSON: invalid number")) {
            return false;
        }
        if (p < end && *p == '.') {
            ++p;
            if (!skip_digits("malformed JSON: invalid fraction")) return false;
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            if (!skip_digits("malformed JSON: invalid exponent")) return false;
        }
        return true;
    }

    bool skip_value(int depth = 0) {
        if (depth > kMaxJsonDepth) return fail("malformed JSON: nesting too deep");
        skip_ws();
        if (p >= end) return fail("malformed JSON: unexpected end of input");
        uint8_t c = *p;
        if (c == '"') return skip_string();
        if (c == '{') {
            ++p;
            if (consume('}')) return true;
            while (true) {
                if (!skip_string()) return false;
                if (!consume(':')) return fail("malformed JSON: expected ':'");
                if (!skip_value(depth + 1)) return false;
                if (consume(',')) continue;
                if (consume('}')) return true;
                return fail("malformed JSON: expected ',' or '}'");
            }
        }
        if (c == '[') {
            return parse_array("malformed JSON: expected '['", [&]() { return skip_value(depth + 1); });
        }
        if (consume_lit("true", 4) || consume_lit("false", 5) || consume_lit("null", 4)) return true;
        return skip_number();
    }
};

struct VocabStrMap {
    VocabSlot* slots = nullptr;
    uint32_t cap = 0;
    uint32_t mask = 0;
    uint32_t count = 0;
    Buf<uint8_t> arena;

    ~VocabStrMap() { std::free(slots); }

    bool init(uint32_t init_cap) {
        std::free(slots);
        slots = static_cast<VocabSlot*>(std::calloc(init_cap, sizeof(VocabSlot)));
        cap = slots ? init_cap : 0u;
        mask = slots ? (init_cap - 1u) : 0u;
        count = 0;
        arena.clear();
        return slots != nullptr;
    }

    bool grow() {
        uint32_t new_cap = cap ? (cap << 1) : (1u << 18);
        if (new_cap < cap) return false;
        VocabSlot* ns = static_cast<VocabSlot*>(std::calloc(new_cap, sizeof(VocabSlot)));
        if (!ns) return false;
        uint32_t nm = new_cap - 1u;
        for (uint32_t i = 0; i < cap; ++i) {
            if (slots[i].hash_tag == 0u) continue;
            uint32_t idx = (uint32_t)(hash_bytes(arena.data + slots[i].key_off, slots[i].key_len) & nm);
            while (ns[idx].hash_tag != 0u) idx = (idx + 1u) & nm;
            ns[idx] = slots[i];
        }
        std::free(slots);
        slots = ns;
        cap = new_cap;
        mask = nm;
        return true;
    }

    inline VocabSlot* probe(const uint8_t* ptr, uint32_t len, uint32_t& out_tag) const {
        uint64_t h = hash_bytes(ptr, len);
        uint32_t tag = (uint32_t)(h >> 32);
        if (tag == 0u) tag = 1u;
        out_tag = tag;
        uint32_t idx = (uint32_t)(h & mask);
        while (true) {
            VocabSlot& sl = slots[idx];
            if (sl.hash_tag == 0u) return &sl;
            if (sl.hash_tag == tag && sl.key_len == len &&
                (len == 0u || std::memcmp(arena.data + sl.key_off, ptr, len) == 0)) {
                return &sl;
            }
            idx = (idx + 1u) & mask;
        }
    }

    bool insert_ref(uint32_t off, uint32_t len, int32_t val) {
        if ((uint64_t)(count + 1u) * 10u >= (uint64_t)cap * 7u && !grow()) return false;
        uint32_t tag = 0;
        VocabSlot* sl = probe(arena.data + off, len, tag);
        if (sl->hash_tag == 0u) {
            *sl = VocabSlot{tag, off, len, val};
            ++count;
        } else {
            sl->token_id = val;
        }
        return true;
    }

    inline bool find(const uint8_t* ptr, uint32_t len, int32_t& out) const {
        if (!slots) return false;
        uint32_t tag = 0;
        const VocabSlot* sl = probe(ptr, len, tag);
        if (sl->hash_tag == 0u) return false;
        out = sl->token_id;
        return true;
    }
};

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
    Buf<uint8_t>& added_norm
) {
    added_raw.clear();
    added_offsets.clear();
    added_norm.clear();
    if (!added_offsets.push_back(0u)) return jp.fail("allocation failed");
    if (jp.consume_null()) return true;
    return jp.parse_array("added_tokens is not a list", [&]() -> bool {
        bool saw_content = false;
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
        if (added_raw.len + cat.len > 0xFFFFFFFFull) return jp.fail("added_tokens payload exceeds uint32");
        if (!added_raw.append(cat.data, cat.len) ||
            !added_offsets.push_back((uint32_t)added_raw.len) || !added_norm.push_back(norm)) {
            return jp.fail("allocation failed");
        }
        return true;
    });
}

static inline int upper_hex_val(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static inline bool parse_byte_fallback_token(const uint8_t* ptr, uint32_t len, uint8_t& out_byte) {
    if (len != 6u || ptr[0] != '<' || ptr[1] != '0' || ptr[2] != 'x' || ptr[5] != '>') return false;
    int hi = upper_hex_val(ptr[3]);
    int lo = upper_hex_val(ptr[4]);
    if (hi < 0 || lo < 0) return false;
    out_byte = (uint8_t)((hi << 4) | lo);
    return true;
}

struct CharSpSplitInfo {
    bool disabled = false;
    uint32_t cps[kMaxCharSpUnsafeLeft];
    uint32_t len = 0u;

    void add(uint32_t cp) {
        if (disabled) return;
        for (uint32_t i = 0; i < len; ++i) {
            if (cps[i] == cp) return;
        }
        if (len >= kMaxCharSpUnsafeLeft) {
            disabled = true;
            return;
        }
        cps[len++] = cp;
    }
};

static bool parse_merges_array(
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

static bool parse_vocab(JsonParser& jp, VocabStrMap& vmap) {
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
    const Buf<uint8_t>& added_raw,
    const Buf<uint32_t>& added_offsets,
    const Buf<uint8_t>& added_norm,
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
    return out.len <= UINT32_MAX;
}

static bool build_from_json(JsonParser& jp, BpeEncoder*& out_enc, Buf<uint8_t>& meta_buf) {
    Buf<uint8_t> tmp, cat, added_raw, added_norm;
    Buf<uint32_t> added_offsets;
    if (!added_offsets.push_back(0u)) return jp.fail("allocation failed");
    VocabStrMap vmap;
    Buf<int32_t> merge_left, merge_right, merge_out;
    CharSpSplitInfo split_info;
    NormalizerKind norm_kind = NORM_NONE;
    bool ignore_merges = false;
    bool byte_fallback = false;
    bool has_unk_token = false;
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
            return parse_added_tokens(jp, tmp, cat, added_raw, added_offsets, added_norm);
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
        for (int b = 0; b < 256; ++b) {
            if (byte_ids[b] < 0) return jp.fail("vocab missing required <0xXX> byte fallback symbol");
        }
        if (bmp_ids.data[0x2581u] < 0) return jp.fail("vocab missing required U+2581 symbol");
        // Normalizer maps every ASCII space to U+2581; bake it into the BMP lookup table.
        bmp_ids.data[' '] = bmp_ids.data[0x2581u];
        if (astral_cps.len > UINT32_MAX) return jp.fail("table size exceeds uint32");
        if (!pack_meta_buf(false, added_raw, added_offsets, added_norm, meta_buf)) {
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

    uint16_t cp_to_byte[512];
    build_gpt2_cp_to_byte(cp_to_byte);

    Buf<uint8_t> vocab_raw, dec;
    Buf<uint32_t> vocab_offsets;
    Buf<int32_t> vocab_ids;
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
    for (int b = 0; b < 256; ++b) {
        if (byte_ids[b] < 0) return jp.fail("vocab missing required ByteLevel base symbol");
    }

    if (vocab_ids.len > UINT32_MAX) return jp.fail("table size exceeds uint32");
    if (!pack_meta_buf(has_nfc, added_raw, added_offsets, added_norm, meta_buf)) {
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
        added_offsets.data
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
