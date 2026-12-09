# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gemma4-26b-a4b-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @alexgaoth
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

Halo's text-mode data bake on Gemma 4 replaces the Python and Rust round trip through HuggingFace tokenizers with a native C++ char-level BPE encoder (`halo/data/bpe/`, compiled with `g++` at run time into a content-hashed cache) for Gemma 4's exact tokenizer shape (normalizer replacing ASCII space with `▁`, a no-op `Split` after it, and BPE with `<0xXX>` byte fallback), verified against HuggingFace tokenizers on probe texts before use. The C++ JSON table builder parses the serialized tokenizer JSON directly and derives the characters that any merge joins to a following `▁` (for Gemma 4, only `>` from `>` + `▁</`). At encode time, each document is split before any `▁` or space whose left neighbour is neither `▁` nor in that set so no merge crosses a cut, and each piece runs through the piece cache and the small/heap merge paths (falling back to HuggingFace only on added tokens or invalid UTF-8). The native library compiles in parallel as 4 translation units with hidden visibility (exporting only the 10 `halo_*` C API symbols). The encoder reads Arrow string buffers and writes Arrow list arrays directly. On local `.parquet` text-mode rows, native encode and pack run on threads in the bake's own process over shared BPE tables with a bit-identical C++ port of TRL's `_pack_bfd` (same 1,000-kept-row blocks, no worker pool, no intermediate tokenized shards); PyArrow `pq.read_table` reads the Parquet input on a thread overlapped with tokenizer load, encoder setup, and the parallel `g++` build; the packed table is fingerprinted from its map cache key; and bake-scoped tokenizer serialization memoization avoids repeated serialization and sha256 hashing. The baked rows stay bit-identical: the reference kit's batch digests match on every repeat, and exact token-ID parity was verified on all 100,000 FineWeb-Edu documents (100,000 native, 0 fallback, 0 mismatches across 103,427,061 tokens).

## Result

- Metric: rows per second over the whole pinned text sample, on 16 pinned CPUs (`rows/s`)
- Headline: `2807.3` -> `28137.3` rows/s (gain `10.0228`, `+902.28%`, outside noise)
- Conditions: reference row `gemma4-26b-a4b-data-processing-cpu16` (`scripts/benchmarks/reference/rows.yaml`), `HuggingFaceFW/fineweb-edu` (`sample-10BT`), model `google/gemma-4-26B-A4B-it`, CPU only with 16 map workers on CPUs 0-15 on a 1x H100 node (`NVIDIA H100 80GB HBM3` via `nvidia-smi`, Intel Xeon host in a Modal gVisor container), cold run of the whole sample per launch, one discarded warm-up launch per side, 5 interleaved repeats per side, seed `null`, vs base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`. Checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`. Median launch-to-exit seconds: `56.6`/`24.0` (head warm-up `25.1`); median seconds saved: `32.1` in clock, `32.6` launch-to-exit; head warm-up ratio `1.11`; median process-tree CPU share `0.57`/`0.29`.
- Point `whole sample`: baseline `2807.3` rows/s, head `28137.3` rows/s.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

Run in a clean checkout of `base_commit` (`f08583f65e4bb927f0f3d61d6d16daaa01ef7824`) and in branch `opt-gemma` on 1x H100 (row config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`). Cold wall time from empty caches on the official H100 node was `1.79` min (`107.46` s) for HEAD (`2` minutes rounded up) and `2.30` min (`137.86` s) for BASE.

## What it builds on

Nothing. All changes extend Halo's existing data-preparation pipeline and HuggingFace `tokenizers` integration.

## Limits

Other SentencePiece-style tokenizer shapes (outside Gemma 4's exact space-to-`▁` normalizer, no-op `Split`, and byte-fallback BPE shape) still decline the native path and stay on HuggingFace; splitting is also disabled if more than 8 characters can merge into a following `▁` or if a byte-fallback token is a merge operand. VLM and chat-mode bakes keep their existing paths. The native path needs `g++` in the image; without it, the bake warns once and falls back to HuggingFace. Native fused tokenize-and-pack runs on in-process threads for text-mode splits with `append_eos=true`, a non-null EOS token, string text columns, and `bfd` or `bfd_split` packing; other packing modes keep the two-step path. The direct PyArrow Parquet read applies only to one local `.parquet` file with no test split; local `.arrow` files stay on `load_dataset`. Gains are largest on CPU-bound bakes, where the cold `g++` compile and single-row-group PyArrow Parquet read running side by side still bound load. Measured on Modal gVisor containers, where process forks and write syscalls cost more than on bare metal.

## Acknowledgment

- Rules read and accepted by: @alexgaoth, 2026-12-01
