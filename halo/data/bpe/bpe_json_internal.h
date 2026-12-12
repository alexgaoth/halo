#pragma once

#include "bpe_internal.h"

namespace halo_bpe {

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

bool parse_merges_array(
    JsonParser& jp,
    const VocabStrMap& vmap,
    Buf<uint8_t>& scratch,
    Buf<uint8_t>& cat,
    Buf<int32_t>& merge_left,
    Buf<int32_t>& merge_right,
    Buf<int32_t>& merge_out,
    CharSpSplitInfo& split_info
);
bool parse_vocab(JsonParser& jp, VocabStrMap& vmap);
bool extract_char_vocab_tables(
    JsonParser& jp,
    const VocabStrMap& vmap,
    int32_t byte_ids[256],
    Buf<int32_t>& bmp_ids,
    Buf<uint32_t>& astral_cps,
    Buf<int32_t>& astral_ids
);
bool extract_byte_vocab_tables(
    JsonParser& jp,
    const VocabStrMap& vmap,
    bool ignore_merges,
    int32_t byte_ids[256],
    Buf<uint8_t>& vocab_raw,
    Buf<uint32_t>& vocab_offsets,
    Buf<int32_t>& vocab_ids
);

}  // namespace halo_bpe
