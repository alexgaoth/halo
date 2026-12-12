#include "bpe_internal.h"

namespace halo_bpe {

namespace {

uint8_t encode_doc_dispatch(
    BpeEncoder& enc, const uint8_t* data, uint32_t len, bool check_nfc, bool truncate, OutSink& sink
) {
    uint32_t mode = enc.tables->scanner_mode;
#ifdef HALO_SCANNER_QWEN2
    if (mode == SCANNER_QWEN2) return enc.encode_doc_qwen2(data, len, check_nfc, truncate, sink);
#endif
#ifdef HALO_SCANNER_O200K
    if (mode == SCANNER_O200K) return enc.encode_doc_o200k(data, len, check_nfc, truncate, sink);
#endif
#ifdef HALO_SCANNER_TEKKEN
    if (mode == SCANNER_TEKKEN) return enc.encode_doc_tekken(data, len, check_nfc, truncate, sink);
#endif
#ifdef HALO_SCANNER_CHAR_SP
    if (mode == SCANNER_CHAR_SP) return enc.encode_doc_char_sp(data, len, truncate, sink);
#endif
    (void)data;
    (void)len;
    (void)check_nfc;
    (void)truncate;
    (void)sink;
    (void)mode;
    enc.oom = true;
    return FALLBACK_HF;
}

bool valid_scanner_mode(uint32_t mode) {
    return false
#ifdef HALO_SCANNER_QWEN2
           || mode == SCANNER_QWEN2
#endif
#ifdef HALO_SCANNER_O200K
           || mode == SCANNER_O200K
#endif
#ifdef HALO_SCANNER_TEKKEN
           || mode == SCANNER_TEKKEN
#endif
#ifdef HALO_SCANNER_CHAR_SP
           || mode == SCANNER_CHAR_SP
#endif
        ;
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
