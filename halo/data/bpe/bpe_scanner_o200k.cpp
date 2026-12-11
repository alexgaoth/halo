#include "bpe_o200k_internal.h"

namespace halo_bpe {

uint8_t BpeEncoder::encode_doc_o200k(
    const uint8_t* data, uint32_t len, bool check_nfc, bool truncate, OutSink& sink
) {
    return encode_doc_with_scanner(
        *this, data, len, check_nfc, truncate, sink, scan_next_piece_o200k_family<true, true>
    );
}

int scan_debug_o200k(
    const uint8_t* data,
    uint32_t len,
    const uint32_t** out_offsets,
    uint32_t* out_num,
    uint8_t* out_fb,
    bool has_nfc
) {
    return scan_debug_with_scanner(
        data, len, out_offsets, out_num, out_fb, has_nfc, scan_next_piece_o200k_family<true, true>
    );
}

}  // namespace halo_bpe
