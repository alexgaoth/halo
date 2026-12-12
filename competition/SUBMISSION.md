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

Halo's text-mode data bake runs end-to-end on a native C++ char-level BPE encoder (`halo/data/bpe/`, compiled with `g++` at run time into a content-hashed cache) for Gemma 4's exact tokenizer shape (normalizer replacing ASCII space with `▁`, a no-op `Split` after it, and BPE with `<0xXX>` byte fallback), verified before use. At table-build time, the C++ JSON table builder parses serialized tokenizer JSON directly and derives the set of characters that any merge joins to a following `▁` (for Gemma 4, only `>` from `> + ▁</`). At encode time, each document splits before any `▁` or space whose left neighbour is neither `▁` nor in that set so no merge crosses a cut, and each piece runs through the piece cache and small/heap merge paths; simple added tokens (`lstrip=rstrip=single_word=normalized=False`) split natively via leftmost-longest matching in C++, falling back per document to HuggingFace only on non-simple added tokens or invalid UTF-8. The native library compiles in parallel as 10 translation units linked via `gcc` + `gold` with hidden visibility (exporting only the 12 `halo_*` C API symbols). For local fast-tokenizer checkpoints whose `tokenizer_config.json` and `tokenizer.json` pass equivalence checks, `LazyFastTokenizer` defers `AutoTokenizer.from_pretrained` off the timed bake clock (`run_dataset_preparation` still loads `AutoConfig.from_pretrained`), self-probes the native encoder without HuggingFace, and loads the real tokenizer once, under a lock, on any other attribute access. Across `head-1..5.log`, native library wait dropped to `0.02` s median (`0.00-0.09` s) and native encoder ready time to `0.15` s median (`0.12-0.23` s). The encoder reads Arrow string buffers and writes Arrow list arrays directly without building Python lists. On local `.parquet` text-mode rows, native encode and pack run on threads in the bake's own process over shared BPE tables with a bit-identical C++ port of TRL's `_pack_bfd` (same 1,000-kept-row blocks, same packed rows, no worker pool and no intermediate tokenized shards); the Parquet input is read with PyArrow `pq.read_table` on a thread overlapped with tokenizer load, encoder setup, and the 10-unit parallel `g++` build; the packed table is fingerprinted from its map cache key so `datasets` no longer hashes the whole table; and reentrant `tokenizer_memo_scope` avoids repeated serialization and hashing. Exact token-ID parity was verified against HuggingFace `encode_batch_fast` on all 100,000 FineWeb-Edu documents (100,000 native, 0 fallback, 0 mismatches across 103,427,061 tokens), and the reference kit's batch digests match on every repeat.

## Result

- Metric: rows per second over the whole pinned text sample, on 16 pinned CPUs (`rows/s`)
- Headline: `3447.6` -> `57670.1` rows/s (gain `16.7278`, `+1572.78%`, outside noise)
- Conditions: reference row `gemma4-26b-a4b-data-processing-cpu16` (`scripts/benchmarks/reference/rows.yaml`), `HuggingFaceFW/fineweb-edu` (`sample-10BT`), model `google/gemma-4-26B-A4B-it`, CPU only with 16 map workers on CPUs 0-15 on a 1x H100 node (`NVIDIA H100 80GB HBM3` via `nvidia-smi`, Intel Xeon host `GenuineIntel` family `6` model `143` in a Modal gVisor container), cold run of the whole sample per launch, one discarded warm-up launch per side, 5 interleaved repeats per side, seed `null`, vs base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`. Checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`. Median launch-to-exit seconds: `46.8`/`19.5` (head warm-up `19.9`); median seconds saved: `27.3` in clock, `27.3` launch-to-exit; head warm-up ratio `0.97`; median process-tree CPU share `0.60`/`0.48`; in-clock median total time `29.006` s -> `1.734` s (`load 0.972` s, `fused 0.592` s, `write 0.119` s).
- Point `whole sample`: baseline `3447.6` rows/s, head `57670.1` rows/s.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

Run in a clean checkout of `base_commit` (`f08583f65e4bb927f0f3d61d6d16daaa01ef7824`) and in branch `opt-gemma` on 1x H100 (row config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`). Cold wall time from empty caches on the official H100 node was `1.10` min (`65.93` s) for HEAD (`2` minutes rounded up) and `1.56` min (`93.69` s) for BASE.

## What it builds on

Nothing. The encoder applies Gemma 4's own merges, normalizer rules, and simple added-token patterns, and checks its output on probe texts before activation.

## Limits

`LazyFastTokenizer` activates only for local text-mode bakes (not VLM, completion-only, a chat-template override, remote code or `gigatoken`) of fast-tokenizer directories whose `tokenizer_config.json` and `tokenizer.json` pass equivalence checks (allowlisted unmodified fast classes, no disallowed flags or mismatched overrides); every other tokenizer loads through `AutoTokenizer.from_pretrained` eagerly as before, and `run_dataset_preparation` still loads `AutoConfig.from_pretrained`. Other SentencePiece-style tokenizer shapes (outside Gemma 4's exact space-to-`▁` normalizer, no-op `Split`, and byte-fallback BPE shape) still decline the native path and stay on HuggingFace; splitting is also disabled if more than 8 characters can merge into a following `▁` or if a byte-fallback token is a merge operand. Native added-token splitting handles only simple added tokens (`lstrip=rstrip=single_word=normalized=False`); non-simple added tokens or invalid UTF-8 still fall back per document to HuggingFace. VLM and chat-mode bakes keep their existing paths. The native path needs `g++` in the image; without it, the bake warns once and falls back to HuggingFace. Native fused tokenize-and-pack runs on in-process threads for both disk-backed and in-memory text-mode splits with `append_eos=true`, a non-null EOS token, string text columns, and `bfd` or `bfd_split` packing, executing a bit-identical C++ port of TRL's `_pack_bfd`; the non-native forked fused path still requires a disk-backed split, and other packing modes keep the two-step path. This data-processing row reads its local `.parquet` input with PyArrow `pq.read_table` on a single local `.parquet` file with no test split (the native C++ Parquet reader in `bpe_parquet.cpp` is not used on packed `prepare_dataset` rows); multi-file, test-split, and local `.json`/`.csv` inputs keep the local-reader path, and local `.arrow` files stay on `load_dataset`. Gains are largest on CPU-bound bakes, where PyArrow's single-row-group Parquet decode and the cold `g++` compile running side by side still bound load. Measured on Modal gVisor containers, where process forks and write syscalls cost more than on bare metal.

## Acknowledgment

- Rules read and accepted by: @alexgaoth, 2026-12-01
