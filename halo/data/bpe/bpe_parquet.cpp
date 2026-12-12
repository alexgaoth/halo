#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace halo_bpe {
namespace {

constexpr uint8_t kCodecUncompressed = 0u, kCodecSnappy = 1u;
constexpr uint8_t kEncPlain = 0u, kEncDict = 1u;
constexpr int32_t kPageDataV1 = 0, kPageDict = 2, kPageDataV2 = 3;
constexpr int32_t kPqPlain = 0, kPqPlainDict = 2, kPqRle = 3, kPqRleDict = 8;
constexpr uint64_t kInt32Max = 0x7FFFFFFFull;

struct ParquetPageDesc {
    uint64_t payload_offset;
    uint32_t compressed_size, uncompressed_size, num_values, def_levels_len;
    uint8_t page_version, encoding, is_compressed, reserved;
};

template <typename T>
struct LocalBuf {
    T* data = nullptr;
    size_t len = 0, cap = 0;
    ~LocalBuf() { std::free(data); }
    bool reserve(size_t need) {
        if (need <= cap) return true;
        if (need > SIZE_MAX / sizeof(T)) return false;
        size_t ncap = cap ? cap : 64u;
        while (ncap < need) ncap = (ncap <= (SIZE_MAX >> 1) / sizeof(T)) ? (ncap << 1) : need;
        T* p = static_cast<T*>(std::realloc(data, ncap * sizeof(T)));
        if (!p) return false;
        data = p;
        cap = ncap;
        return true;
    }
    bool resize(size_t n) { return (n <= cap || reserve(n)) ? ((len = n), true) : false; }
    bool push_back(const T& v) {
        if (__builtin_expect(len == cap, 0) && !reserve(len + 1u)) return false;
        data[len++] = v;
        return true;
    }
    T* release() {
        T* p = data;
        data = nullptr;
        len = cap = 0u;
        return p;
    }
};

static inline uint16_t read_le16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, 2u);
    return v;
}

static inline uint32_t read_le32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4u);
    return v;
}

static inline bool read_varint64(const uint8_t*& p, const uint8_t* end, uint64_t& out) {
    uint64_t res = 0u;
    for (uint32_t shift = 0u; p < end && shift <= 63u; shift += 7u) {
        uint8_t b = *p++;
        if (shift == 63u && (b & 0xFEu) != 0u) return false;
        res |= (uint64_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) return (out = res), true;
    }
    return false;
}

static inline bool read_varint32(const uint8_t*& p, const uint8_t* end, uint32_t& out) {
    uint64_t v = 0u;
    if (!read_varint64(p, end, v) || v > 0xFFFFFFFFull) return false;
    out = (uint32_t)v;
    return true;
}

static inline int32_t zigzag32(uint32_t n) { return (int32_t)((n >> 1u) ^ (uint32_t)(-(int32_t)(n & 1u))); }

static inline bool read_thrift_field(
    const uint8_t*& p, const uint8_t* end, int16_t& last_id, int16_t& fid, uint8_t& ft
) {
    if (p >= end) return false;
    uint8_t b = *p++;
    if (b == 0u) return (ft = 0u), true;
    ft = b & 0x0Fu;
    uint8_t delta = b >> 4u;
    if (delta != 0u) {
        fid = (int16_t)(last_id + delta);
    } else {
        uint32_t zz = 0u;
        if (!read_varint32(p, end, zz)) return false;
        fid = (int16_t)zigzag32(zz);
    }
    last_id = fid;
    return true;
}

static inline bool read_thrift_i32(const uint8_t*& p, const uint8_t* end, uint8_t ft, int32_t& out) {
    uint32_t zz = 0u;
    if (ft != 5u || !read_varint32(p, end, zz)) return false;
    out = zigzag32(zz);
    return true;
}

bool skip_thrift_value(const uint8_t*& p, const uint8_t* end, uint8_t type, int depth, bool in_container) {
    if (depth > 16) return false;
    switch (type) {
        case 1u:
        case 2u:
            return !in_container || (p < end && (++p, true));
        case 3u:
            return p < end && (++p, true);
        case 4u:
        case 5u:
        case 6u: {
            uint64_t tmp = 0u;
            return read_varint64(p, end, tmp);
        }
        case 7u:
        case 13u: {
            size_t nb = (type == 7u) ? 8u : 16u;
            return (size_t)(end - p) >= nb && ((p += nb), true);
        }
        case 8u: {
            uint32_t n = 0u;
            return read_varint32(p, end, n) && n <= (size_t)(end - p) && ((p += n), true);
        }
        case 9u:
        case 10u: {
            if (p >= end) return false;
            uint8_t h = *p++;
            uint32_t sz = h >> 4u;
            if (sz == 15u && !read_varint32(p, end, sz)) return false;
            for (uint32_t i = 0; i < sz; ++i) {
                if (!skip_thrift_value(p, end, h & 0x0Fu, depth + 1, true)) return false;
            }
            return true;
        }
        case 11u: {
            uint32_t sz = 0u;
            if (!read_varint32(p, end, sz)) return false;
            if (sz == 0u) return true;
            if (p >= end) return false;
            uint8_t kv = *p++;
            for (uint32_t i = 0; i < sz; ++i) {
                if (!skip_thrift_value(p, end, kv >> 4u, depth + 1, true) ||
                    !skip_thrift_value(p, end, kv & 0x0Fu, depth + 1, true)) return false;
            }
            return true;
        }
        case 12u: {
            int16_t last = 0, fid = 0;
            uint8_t ft = 0u;
            while (read_thrift_field(p, end, last, fid, ft)) {
                if (ft == 0u) return true;
                if (!skip_thrift_value(p, end, ft, depth + 1, false)) return false;
            }
            return false;
        }
        default:
            return false;
    }
}

struct ParsedPageHeader {
    int32_t type = -1, uncompressed_size = -1, compressed_size = -1;
    int32_t num_values = -1, num_nulls = 0, num_rows = -1;
    int32_t encoding = -1, def_encoding = -1, def_levels_len = 0, rep_levels_len = 0;
    uint8_t is_compressed = 1u;
};

bool parse_sub_header(const uint8_t*& p, const uint8_t* end, int16_t parent_fid, ParsedPageHeader& h) {
    int16_t last = 0, fid = 0;
    uint8_t ft = 0u;
    if (parent_fid == 8) h.is_compressed = 1u;
    while (read_thrift_field(p, end, last, fid, ft)) {
        if (ft == 0u) return true;
        bool ok = false;
        if (parent_fid == 5 || parent_fid == 7) {
            if (fid == 1) ok = read_thrift_i32(p, end, ft, h.num_values);
            else if (fid == 2) ok = read_thrift_i32(p, end, ft, h.encoding);
            else if (parent_fid == 5 && fid == 3) ok = read_thrift_i32(p, end, ft, h.def_encoding);
            else ok = skip_thrift_value(p, end, ft, 1, false);
        } else {
            if (fid == 1) ok = read_thrift_i32(p, end, ft, h.num_values);
            else if (fid == 2) ok = read_thrift_i32(p, end, ft, h.num_nulls);
            else if (fid == 3) ok = read_thrift_i32(p, end, ft, h.num_rows);
            else if (fid == 4) ok = read_thrift_i32(p, end, ft, h.encoding);
            else if (fid == 5) ok = read_thrift_i32(p, end, ft, h.def_levels_len);
            else if (fid == 6) ok = read_thrift_i32(p, end, ft, h.rep_levels_len);
            else if (fid == 7 && (ft == 1u || ft == 2u)) { h.is_compressed = (ft == 1u) ? 1u : 0u; ok = true; }
            else ok = skip_thrift_value(p, end, ft, 1, false);
        }
        if (!ok) return false;
    }
    return false;
}

bool parse_page_header(const uint8_t*& p, const uint8_t* end, ParsedPageHeader& h) {
    int16_t last = 0, fid = 0;
    uint8_t ft = 0u;
    while (read_thrift_field(p, end, last, fid, ft)) {
        if (ft == 0u) return h.uncompressed_size >= 0 && h.compressed_size >= 0;
        bool ok = false;
        if (fid == 1) ok = read_thrift_i32(p, end, ft, h.type);
        else if (fid == 2) ok = read_thrift_i32(p, end, ft, h.uncompressed_size);
        else if (fid == 3) ok = read_thrift_i32(p, end, ft, h.compressed_size);
        else if ((fid == 5 || fid == 7 || fid == 8) && ft == 12u) ok = parse_sub_header(p, end, fid, h);
        else ok = skip_thrift_value(p, end, ft, 1, false);
        if (!ok) return false;
    }
    return false;
}

bool snappy_decompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t expected_len) {
    const uint8_t* p = src;
    const uint8_t* src_end = src + src_len;
    uint32_t uncomp_len = 0u;
    if (!read_varint32(p, src_end, uncomp_len) || (size_t)uncomp_len != expected_len) return false;
    uint8_t* out = dst;
    uint8_t* dst_end = dst + expected_len;

    while (p < src_end) {
        uint8_t tag = *p++, kind = tag & 0x03u;
        if (kind == 0u) {
            uint32_t len = tag >> 2u;
            if (len < 60u) {
                len += 1u;
            } else {
                uint32_t nb = len - 59u;
                if ((size_t)(src_end - p) < nb) return false;
                len = 0u;
                for (uint32_t i = 0; i < nb; ++i) len |= (uint32_t)p[i] << (i * 8u);
                p += nb;
                if (len == 0xFFFFFFFFu) return false;
                len += 1u;
            }
            if ((size_t)(src_end - p) < len || (size_t)(dst_end - out) < len) return false;
            if (len <= 16u && (size_t)(src_end - p) >= 16u && (size_t)(dst_end - out) >= 16u) std::memcpy(out, p, 16u);
            else std::memcpy(out, p, len);
            p += len;
            out += len;
        } else {
            uint32_t len = 0u, off = 0u;
            if (kind == 1u) {
                if (p >= src_end) return false;
                len = ((tag >> 2u) & 0x07u) + 4u;
                off = ((uint32_t)(tag & 0xE0u) << 3u) | *p++;
            } else {
                uint32_t nb = (kind == 2u) ? 2u : 4u;
                if ((size_t)(src_end - p) < nb) return false;
                len = (tag >> 2u) + 1u;
                off = (kind == 2u) ? read_le16(p) : read_le32(p);
                p += nb;
            }
            if (off == 0u || off > (size_t)(out - dst) || len > (size_t)(dst_end - out)) return false;
            if (off >= 16u && len <= 16u && (size_t)(dst_end - out) >= 16u) {
                std::memcpy(out, out - off, 16u);
            } else if (off >= len) {
                std::memcpy(out, out - off, len);
            } else if (off == 1u) {
                std::memset(out, out[-1], len);
            } else if (off >= 8u) {
                uint32_t rem = len;
                uint8_t* q = out;
                while (rem >= 8u) { std::memcpy(q, q - off, 8u); q += 8u; rem -= 8u; }
                if (rem > 0u) std::memcpy(q, q - off, rem);
            } else {
                for (uint32_t i = 0; i < len; ++i) out[i] = (out - off)[i];
            }
            out += len;
        }
    }
    return out == dst_end;
}

bool prepare_payload(
    const uint8_t* raw, size_t c_len, size_t u_len, bool is_snappy, LocalBuf<uint8_t>& scratch,
    const uint8_t*& out_ptr, const uint8_t*& out_end
) {
    if (is_snappy) {
        if (!scratch.resize(u_len) || !snappy_decompress(raw, c_len, scratch.data, u_len)) return false;
        out_ptr = scratch.data;
    } else {
        if (c_len != u_len) return false;
        out_ptr = raw;
    }
    out_end = out_ptr + u_len;
    return true;
}

bool verify_all_ones_rle(const uint8_t* src, uint32_t len, uint32_t num_values) {
    const uint8_t* p = src;
    const uint8_t* end = src + len;
    uint32_t decoded = 0u;
    while (decoded < num_values) {
        uint32_t header = 0u;
        if (!read_varint32(p, end, header)) return false;
        if ((header & 1u) == 0u) {
            uint32_t run = header >> 1u;
            if (run == 0u || p >= end || *p++ != 1u || run > num_values - decoded) return false;
            decoded += run;
        } else {
            uint32_t groups = header >> 1u, max_groups = ((num_values - decoded) + 7u) >> 3u;
            if (groups == 0u || groups > max_groups || groups > (size_t)(end - p)) return false;
            for (uint32_t g = 0; g < groups; ++g) {
                uint8_t byte = *p++;
                uint32_t rem = num_values - decoded;
                if (rem >= 8u) {
                    if (byte != 0xFFu) return false;
                    decoded += 8u;
                } else {
                    uint8_t mask = (uint8_t)((1u << rem) - 1u);
                    if ((byte & mask) != mask || g + 1u != groups) return false;
                    decoded += rem;
                }
            }
        }
    }
    return decoded == num_values;
}

bool decode_plain_page(
    const uint8_t* val_ptr, const uint8_t* val_end, uint32_t n, LocalBuf<uint8_t>& out_buf,
    int32_t* offsets, uint32_t& row_idx
) {
    size_t avail = (size_t)(val_end - val_ptr);
    if (avail < (uint64_t)n * 4u) return false;
    size_t max_payload = avail - (size_t)n * 4u;
    if (out_buf.len + max_payload > kInt32Max) return false;
    if (max_payload > 0u && !out_buf.reserve(out_buf.len + max_payload)) return false;
    uint8_t* dst = out_buf.data + out_buf.len;
    size_t cur_off = out_buf.len;
    for (uint32_t i = 0; i < n; ++i) {
        if ((size_t)(val_end - val_ptr) < 4u) return false;
        uint32_t slen = read_le32(val_ptr);
        val_ptr += 4u;
        if ((size_t)(val_end - val_ptr) < slen) return false;
        if (slen > 0u) { std::memcpy(dst, val_ptr, slen); dst += slen; val_ptr += slen; }
        cur_off += slen;
        offsets[++row_idx] = (int32_t)cur_off;
    }
    out_buf.len = cur_off;
    return true;
}

bool append_dict_run(
    const uint8_t* dict_data, const uint32_t* dict_offsets, uint32_t idx, uint32_t run_len,
    LocalBuf<uint8_t>& out_buf, int32_t* offsets, uint32_t& row_idx
) {
    uint32_t d_off = dict_offsets[idx], d_len = dict_offsets[idx + 1u] - d_off;
    uint64_t add_bytes = (uint64_t)run_len * d_len;
    if (out_buf.len + add_bytes > kInt32Max) return false;
    if (add_bytes > 0u && !out_buf.reserve(out_buf.len + (size_t)add_bytes)) return false;
    uint8_t* dst = out_buf.data + out_buf.len;
    size_t cur_off = out_buf.len;
    const uint8_t* src = dict_data + d_off;
    for (uint32_t i = 0; i < run_len; ++i) {
        if (d_len > 0u) { std::memcpy(dst, src, d_len); dst += d_len; cur_off += d_len; }
        offsets[++row_idx] = (int32_t)cur_off;
    }
    out_buf.len = cur_off;
    return true;
}

bool decode_dict_page(
    const uint8_t* val_ptr, const uint8_t* val_end, uint32_t n, const uint8_t* dict_data,
    const uint32_t* dict_offsets, uint32_t dict_count, LocalBuf<uint8_t>& out_buf,
    int32_t* offsets, uint32_t& row_idx
) {
    if (dict_count == 0u || !dict_offsets || val_ptr >= val_end) return false;
    uint8_t bit_width = *val_ptr++;
    if (bit_width > 32u) return false;
    if (bit_width == 0u) return append_dict_run(dict_data, dict_offsets, 0u, n, out_buf, offsets, row_idx);

    uint32_t width_bytes = (bit_width + 7u) >> 3u, decoded = 0u;
    uint32_t mask = (bit_width == 32u) ? 0xFFFFFFFFu : ((1u << bit_width) - 1u);
    while (decoded < n) {
        uint32_t header = 0u;
        if (!read_varint32(val_ptr, val_end, header)) return false;
        if ((header & 1u) == 0u) {
            uint32_t run_len = header >> 1u, idx = 0u;
            if (run_len == 0u || run_len > n - decoded || (size_t)(val_end - val_ptr) < width_bytes) return false;
            for (uint32_t b = 0; b < width_bytes; ++b) idx |= (uint32_t)val_ptr[b] << (b * 8u);
            val_ptr += width_bytes;
            if (idx >= dict_count || !append_dict_run(dict_data, dict_offsets, idx, run_len, out_buf, offsets, row_idx)) {
                return false;
            }
            decoded += run_len;
        } else {
            uint32_t groups = header >> 1u, max_groups = ((n - decoded) + 7u) >> 3u;
            if (groups == 0u || groups > max_groups || (uint64_t)groups * bit_width > (uint64_t)(val_end - val_ptr)) {
                return false;
            }
            for (uint32_t g = 0; g < groups; ++g) {
                uint32_t vals[8], bits = 0u;
                uint64_t acc = 0u, group_bytes = 0u;
                for (uint32_t j = 0; j < 8u; ++j) {
                    while (bits < bit_width) { acc |= (uint64_t)(*val_ptr++) << bits; bits += 8u; }
                    vals[j] = (uint32_t)(acc & mask);
                    acc >>= bit_width;
                    bits -= bit_width;
                }
                uint32_t take = (n - decoded < 8u) ? (n - decoded) : 8u;
                for (uint32_t j = 0; j < take; ++j) {
                    if (vals[j] >= dict_count) return false;
                    group_bytes += dict_offsets[vals[j] + 1u] - dict_offsets[vals[j]];
                }
                if (out_buf.len + group_bytes > kInt32Max) return false;
                if (group_bytes > 0u && !out_buf.reserve(out_buf.len + (size_t)group_bytes)) return false;
                uint8_t* dst = out_buf.data + out_buf.len;
                size_t cur_off = out_buf.len;
                for (uint32_t j = 0; j < take; ++j) {
                    uint32_t d_off = dict_offsets[vals[j]], d_len = dict_offsets[vals[j] + 1u] - d_off;
                    if (d_len > 0u) { std::memcpy(dst, dict_data + d_off, d_len); dst += d_len; cur_off += d_len; }
                    offsets[++row_idx] = (int32_t)cur_off;
                }
                out_buf.len = cur_off;
                decoded += take;
            }
        }
    }
    return decoded == n;
}

}  // namespace

#pragma GCC visibility push(default)
extern "C" {

int halo_parquet_scan_column(
    const uint8_t* file_data, uint64_t file_size, uint64_t chunk_start, uint64_t chunk_end,
    uint64_t dict_offset, uint8_t has_dict, uint64_t data_offset, uint32_t expected_rows,
    uint8_t codec, uint8_t max_def_level, void** out_pages, uint32_t* out_num_pages,
    uint8_t** out_dict_data, uint32_t** out_dict_offsets, uint32_t* out_dict_count
) {
    if (!file_data || !out_pages || !out_num_pages || !out_dict_data || !out_dict_offsets || !out_dict_count) return -1;
    if ((codec != kCodecUncompressed && codec != kCodecSnappy) || max_def_level > 1u ||
        chunk_start > chunk_end || chunk_end > file_size || data_offset < chunk_start || data_offset > chunk_end) {
        return -1;
    }

    LocalBuf<uint8_t> dict_buf, tmp;
    LocalBuf<int32_t> dict_offs;
    uint32_t dict_count = 0u;
    if (has_dict) {
        if (dict_offset < chunk_start || dict_offset >= chunk_end) return -1;
        const uint8_t* p = file_data + dict_offset;
        ParsedPageHeader dh{};
        if (!parse_page_header(p, file_data + chunk_end, dh) || dh.type != kPageDict || dh.num_values < 0 ||
            (dh.encoding != kPqPlain && dh.encoding != kPqPlainDict) ||
            (size_t)(file_data + chunk_end - p) < (size_t)dh.compressed_size) return -1;
        const uint8_t *raw = nullptr, *raw_end = nullptr;
        if (!prepare_payload(p, (size_t)dh.compressed_size, (size_t)dh.uncompressed_size,
                             codec == kCodecSnappy, tmp, raw, raw_end)) return -1;
        dict_count = (uint32_t)dh.num_values;
        if (!dict_offs.resize((size_t)dict_count + 1u)) return -1;
        dict_offs.data[0] = 0;
        uint32_t d_row = 0u;
        if (!decode_plain_page(raw, raw_end, dict_count, dict_buf, dict_offs.data, d_row)) return -1;
        if (data_offset == dict_offset) data_offset = (uint64_t)(p - file_data) + (uint64_t)dh.compressed_size;
    }

    LocalBuf<ParquetPageDesc> pages;
    uint64_t pos = data_offset, seen_rows = 0u;
    while (seen_rows < expected_rows && pos < chunk_end) {
        const uint8_t* p = file_data + pos;
        ParsedPageHeader ph{};
        if (!parse_page_header(p, file_data + chunk_end, ph)) return -1;
        uint64_t payload_off = (uint64_t)(p - file_data);
        if ((uint64_t)ph.compressed_size > chunk_end - payload_off) return -1;

        ParquetPageDesc desc{payload_off, (uint32_t)ph.compressed_size, (uint32_t)ph.uncompressed_size, 0u, 0u, 0u, 0u, 0u, 0u};
        if (ph.type == kPageDataV1) {
            if (ph.num_values < 0 || (max_def_level == 1u && ph.def_encoding != kPqRle)) return -1;
            desc.page_version = 1u;
            desc.num_values = (uint32_t)ph.num_values;
            desc.is_compressed = (codec == kCodecSnappy) ? 1u : 0u;
        } else if (ph.type == kPageDataV2) {
            if (ph.num_values < 0 || ph.num_nulls != 0 || ph.num_rows != ph.num_values || ph.rep_levels_len != 0 ||
                ph.def_levels_len < 0 || ph.def_levels_len > ph.compressed_size ||
                ph.def_levels_len > ph.uncompressed_size) return -1;
            desc.page_version = 2u;
            desc.num_values = (uint32_t)ph.num_values;
            desc.def_levels_len = (uint32_t)ph.def_levels_len;
            desc.is_compressed = ph.is_compressed;
        } else {
            return -1;
        }

        if (ph.encoding == kPqPlain) desc.encoding = kEncPlain;
        else if ((ph.encoding == kPqRleDict || ph.encoding == kPqPlainDict) && has_dict) desc.encoding = kEncDict;
        else return -1;

        if (!pages.push_back(desc)) return -1;
        seen_rows += desc.num_values;
        pos = payload_off + (uint64_t)ph.compressed_size;
    }

    if (seen_rows != expected_rows) return -1;
    *out_num_pages = (uint32_t)pages.len;
    *out_pages = pages.release();
    *out_dict_data = (dict_buf.len > 0u) ? dict_buf.release() : nullptr;
    *out_dict_offsets = has_dict ? reinterpret_cast<uint32_t*>(dict_offs.release()) : nullptr;
    *out_dict_count = dict_count;
    return 0;
}

int halo_parquet_decode_batch(
    const uint8_t* file_data, uint64_t file_size, const void* pages_ptr, uint32_t start_page, uint32_t end_page,
    uint8_t codec, uint8_t max_def_level, const uint8_t* dict_data, const uint32_t* dict_offsets,
    uint32_t dict_count, int32_t** out_offsets, uint8_t** out_data, uint32_t* out_num_rows, uint64_t* out_total_bytes
) {
    if (!file_data || !pages_ptr || start_page > end_page || !out_offsets || !out_data || !out_num_rows ||
        !out_total_bytes) return -1;
    const ParquetPageDesc* pages = static_cast<const ParquetPageDesc*>(pages_ptr);
    uint64_t batch_rows = 0u, est_bytes = 0u;
    for (uint32_t p = start_page; p < end_page; ++p) {
        batch_rows += pages[p].num_values;
        est_bytes += pages[p].uncompressed_size;
    }
    if (batch_rows > kInt32Max) return -1;

    LocalBuf<int32_t> offsets_buf;
    LocalBuf<uint8_t> out_buf, scratch;
    if (!offsets_buf.resize((size_t)batch_rows + 1u)) return -1;
    offsets_buf.data[0] = 0;
    if (est_bytes > 0u && !out_buf.reserve(est_bytes > kInt32Max ? (size_t)kInt32Max : (size_t)est_bytes)) return -1;

    uint32_t row_idx = 0u;
    for (uint32_t p = start_page; p < end_page; ++p) {
        const ParquetPageDesc& d = pages[p];
        if (d.num_values == 0u) continue;
        if (d.payload_offset > file_size || d.compressed_size > file_size - d.payload_offset) return -1;
        const uint8_t *raw = file_data + d.payload_offset, *val_ptr = nullptr, *val_end = nullptr;

        if (d.page_version == 1u) {
            if (!prepare_payload(raw, d.compressed_size, d.uncompressed_size, codec == kCodecSnappy,
                                 scratch, val_ptr, val_end)) return -1;
            if (max_def_level == 1u) {
                if ((size_t)(val_end - val_ptr) < 4u) return -1;
                uint32_t def_len = read_le32(val_ptr);
                val_ptr += 4u;
                if ((size_t)(val_end - val_ptr) < def_len || !verify_all_ones_rle(val_ptr, def_len, d.num_values)) {
                    return -1;
                }
                val_ptr += def_len;
            }
        } else {
            if (max_def_level == 1u &&
                (d.def_levels_len == 0u || !verify_all_ones_rle(raw, d.def_levels_len, d.num_values))) return -1;
            if (!prepare_payload(raw + d.def_levels_len, d.compressed_size - d.def_levels_len,
                                 d.uncompressed_size - d.def_levels_len, codec == kCodecSnappy && d.is_compressed != 0u,
                                 scratch, val_ptr, val_end)) return -1;
        }

        bool ok = (d.encoding == kEncPlain)
                      ? decode_plain_page(val_ptr, val_end, d.num_values, out_buf, offsets_buf.data, row_idx)
                      : decode_dict_page(val_ptr, val_end, d.num_values, dict_data, dict_offsets, dict_count,
                                         out_buf, offsets_buf.data, row_idx);
        if (!ok) return -1;
    }

    *out_offsets = offsets_buf.release();
    *out_num_rows = row_idx;
    *out_total_bytes = (uint64_t)out_buf.len;
    *out_data = (out_buf.len > 0u) ? out_buf.release() : nullptr;
    return 0;
}

void halo_parquet_free(void* ptr) {
    std::free(ptr);
}

}  // extern "C"
#pragma GCC visibility pop

}  // namespace halo_bpe
