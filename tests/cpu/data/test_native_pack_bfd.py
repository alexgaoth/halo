#!/usr/bin/env python
"""TRL oracle tests for the native C++ BFD packer (``halo_pack_bfd`` / ``pack_bfd_table``)."""

from __future__ import annotations

import functools
import random

import pyarrow as pa
import pytest
from trl.data_utils import _pack_bfd

from halo.data.bpe.encoder import pack_bfd_table

_TRL_PACKERS = {
    "bfd": _pack_bfd,
    "bfd_split": functools.partial(_pack_bfd, on_seq_length_overflow="split"),
}


def _make_table(rows: list[list[int]], *, large: bool = False) -> pa.Table:
    list_type = pa.large_list(pa.int32()) if large else pa.list_(pa.int32())
    return pa.table({"input_ids": pa.array(rows, type=list_type)})


def _assert_matches_trl(rows: list[list[int]], seq_length: int, strategy: str, *, large: bool = False) -> None:
    tbl = _make_table(rows, large=large)
    expected = _TRL_PACKERS[strategy](tbl, seq_length)
    actual = pack_bfd_table(tbl, seq_length, strategy)
    assert actual.column_names == ["input_ids", "seq_lengths"]
    assert actual.to_pydict() == expected.to_pydict()
    if not large:
        assert actual.schema == expected.schema


def test_fifo_among_equal_space_bins_fails_under_lifo():
    """Two bins open with equal remaining space 4; the next item of length 4 must land in bin 0 (FIFO), not bin 1."""
    # seq_length = 10:
    # row 0 (len 6) -> opens bin 0 (rem 4)
    # row 1 (len 6) -> opens bin 1 (rem 4)
    # row 2 (len 4) -> must join bin 0 (FIFO popleft), leaving bin 1 with rem 4
    # row 3 (len 3) -> joins bin 1 (rem 1)
    rows = [
        [10, 11, 12, 13, 14, 15],
        [20, 21, 22, 23, 24, 25],
        [30, 31, 32, 33],
        [40, 41, 42],
    ]
    _assert_matches_trl(rows, seq_length=10, strategy="bfd")
    actual = pack_bfd_table(_make_table(rows), seq_length=10, strategy="bfd").to_pydict()
    assert actual["input_ids"] == [
        [10, 11, 12, 13, 14, 15, 30, 31, 32, 33],
        [20, 21, 22, 23, 24, 25, 40, 41, 42],
    ]
    assert actual["seq_lengths"] == [[6, 4], [6, 3]]


def test_heavy_ties_preserve_ascending_original_index():
    """Stable descending sort: tied lengths keep strictly ascending original row index."""
    # 12 rows of length 3, 8 rows of length 5, 10 rows of length 2 (all with unique token IDs).
    rows: list[list[int]] = []
    for i in range(30):
        length = [3, 5, 2][i % 3]
        base = (i + 1) * 100
        rows.append([base + k for k in range(length)])
    for seq_length in (7, 10, 13):
        _assert_matches_trl(rows, seq_length=seq_length, strategy="bfd")
    # At seq_length=7 (5+5 > 7), all 10 length-5 rows (indices 1, 4, 7, ..., 28) open bins 0..9 in ascending order.
    actual_7 = pack_bfd_table(_make_table(rows), seq_length=7, strategy="bfd").to_pydict()
    assert [bin_ids[0] for bin_ids in actual_7["input_ids"][:10]] == [(idx + 1) * 100 for idx in range(1, 30, 3)]


@pytest.mark.parametrize("seq_length", [1, 3, 5, 7, 100, 1000, 4096])
@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
def test_non_power_of_two_and_exact_fit_seq_lengths(seq_length, strategy):
    """Segment tree sizing and packing match TRL for non-power-of-two seq_length, exact fits, and complements."""
    rng = random.Random(seq_length * 31 + (1 if strategy == "bfd_split" else 0))
    rows: list[list[int]] = []
    # Exact fit, seq_length - 1 + 1 complement, half + half, and overflow rows.
    candidate_lens = [
        seq_length,
        max(1, seq_length - 1),
        1,
        max(1, seq_length // 2),
        max(1, seq_length - seq_length // 2),
        seq_length + 1,
        2 * seq_length,
        2 * seq_length + 1,
    ]
    tok = 1
    for length in candidate_lens:
        rows.append(list(range(tok, tok + length)))
        tok += length
    for _ in range(40):
        length = rng.randint(0, min(seq_length + 5, 128) if seq_length > 64 else seq_length * 3 + 2)
        rows.append(list(range(tok, tok + length)))
        tok += length
    _assert_matches_trl(rows, seq_length=seq_length, strategy=strategy)


def test_overflow_truncate_drops_eos_and_split_handles_exact_multiples_and_remainders():
    """bfd truncates to [:seq_length] (dropping trailing EOS when len > L); bfd_split emits exact multiples and k*L+1."""
    eos = 9999
    seq_length = 5
    rows = [
        [1, 2, 3, 4, eos],  # len == L (EOS kept at index L-1)
        [10, 11, 12, 13, 14, eos],  # len == L + 1 (bfd drops EOS; bfd_split splits 5 + 1)
        [20, 21, 22, 23, 24, 25, 26, 27, 28, 29],  # len == 2*L
        [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44],  # len == 3*L
        [50, 51, 52, 53, 54, 55, 56, 57, 58, 59, eos],  # len == 2*L + 1
        [60, eos],  # short row
    ]
    _assert_matches_trl(rows, seq_length=seq_length, strategy="bfd")
    _assert_matches_trl(rows, seq_length=seq_length, strategy="bfd_split")

    bfd_out = pack_bfd_table(_make_table(rows), seq_length=seq_length, strategy="bfd").to_pydict()
    assert [10, 11, 12, 13, 14] in bfd_out["input_ids"]  # EOS dropped on row of len 6
    assert [1, 2, 3, 4, eos] in bfd_out["input_ids"]  # EOS preserved on row of len 5

    split_out = pack_bfd_table(_make_table(rows), seq_length=seq_length, strategy="bfd_split").to_pydict()
    assert sum(len(b) for b in split_out["input_ids"]) == sum(len(r) for r in rows)


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
def test_empty_single_row_sliced_and_large_list_batches(strategy):
    """Empty and all-empty batches return an empty typed table cleanly; 1-row, sliced, and large_list match TRL."""
    # Empty table and all-empty rows (TRL's pc.take crashes on empty bins, C++ returns a clean empty typed table).
    for empty_rows in ([], [[], [], []]):
        out = pack_bfd_table(_make_table(empty_rows), seq_length=16, strategy=strategy)
        assert out.num_rows == 0
        assert out.schema == pa.schema(
            [pa.field("input_ids", pa.list_(pa.int32())), pa.field("seq_lengths", pa.list_(pa.int32()))]
        )

    # 1-row batch (short and overflowing)
    _assert_matches_trl([[7, 8, 9]], seq_length=16, strategy=strategy)
    _assert_matches_trl([[1, 2, 3, 4, 5, 6, 7]], seq_length=3, strategy=strategy)

    # Mixed empty and non-empty rows + large_list
    mixed = [[], [1, 2], [], [3, 4, 5, 6, 7], [], [8], []]
    _assert_matches_trl(mixed, seq_length=4, strategy=strategy, large=False)
    _assert_matches_trl(mixed, seq_length=4, strategy=strategy, large=True)

    # Sliced Arrow table (non-zero offset)
    full = _make_table([[99, 98, 97], *mixed, [42, 43]])
    sliced = full.slice(1, len(mixed))
    expected = _TRL_PACKERS[strategy](sliced, 4)
    actual = pack_bfd_table(sliced, 4, strategy)
    assert actual.to_pydict() == expected.to_pydict()
    assert actual.schema == expected.schema


def test_pack_bfd_rejects_invalid_inputs():
    """Invalid strategy, non-positive seq_length, null rows, and wrong column type fail loud."""
    tbl = _make_table([[1, 2, 3]])
    with pytest.raises(ValueError, match="Native BFD packer supports only"):
        pack_bfd_table(tbl, seq_length=4, strategy="wrapped")
    with pytest.raises(ValueError, match="seq_length must be positive"):
        pack_bfd_table(tbl, seq_length=0, strategy="bfd")
    with pytest.raises(ValueError, match="null input_ids"):
        pack_bfd_table(pa.table({"input_ids": pa.array([[1, 2], None], type=pa.list_(pa.int32()))}), 4, "bfd")
    with pytest.raises(TypeError, match="list or large_list"):
        pack_bfd_table(pa.table({"input_ids": pa.array(["abc"])}), 4, "bfd")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
