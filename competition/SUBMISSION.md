# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): inkling2-small-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @alexgaoth
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

Halo's text-mode data bake runs end-to-end on a native C++ byte-level BPE encoder (`halo/data/bpe/`, compiled with `g++` at run time into a content-hashed cache) using the `o200k` pre-tokenizer with `ignore_merges` (covering Qwen2, o200k, and tekken byte-level pre-tokenizers), verified before use. The native library compiles in parallel as 10 translation units linked via `gcc` + `gold` with hidden visibility (exporting only the 12 `halo_*` C API symbols), and builds vocab and merges tables directly in C++ from serialized tokenizer JSON bytes instead of parsing in Python. For local fast-tokenizer checkpoints whose `tokenizer_config.json` and `tokenizer.json` pass equivalence checks, `LazyFastTokenizer` defers `AutoTokenizer.from_pretrained` off the timed bake clock (`run_dataset_preparation` still loads `AutoConfig.from_pretrained`), self-probes the native encoder without HuggingFace, and loads the real tokenizer once, under a lock, on any other attribute access. Across `head-1..5.log`, native library wait was `0.13` s median (`0.11-0.16` s) and native encoder ready time was `0.26` s median (`0.25-0.28` s). The encoder reads Arrow string buffers and writes Arrow list arrays directly without building Python lists, splits simple added tokens (`lstrip=rstrip=single_word=normalized=False`) natively via leftmost-longest matching in C++, normalizes NFC fallback text with Rust `tokenizers.normalizers.NFC()` when NFC is configured, and sends a document to HuggingFace only when it holds a non-simple added token or text the native scanner does not accept. On local `.parquet` text-mode rows, native encode and pack run on threads in the bake's own process over shared BPE tables with a bit-identical C++ port of TRL's `_pack_bfd` (same 1,000-kept-row blocks, same packed rows, no worker pool and no intermediate tokenized shards); the Parquet input is read with PyArrow `pq.read_table` on a thread overlapped with tokenizer load, encoder setup, and the 10-unit parallel `g++` build; the packed table is fingerprinted from its map cache key so `datasets` no longer hashes the whole table; and reentrant `tokenizer_memo_scope` avoids repeated serialization and hashing. The baked rows stay bit-identical and the reference kit's batch digests match on every repeat.

## Result

- Metric: rows per second over the whole pinned text sample, on 16 pinned CPUs (`rows/s`)
- Headline: `3511.4` -> `46082.9` rows/s (gain `13.1240`, `+1212.40%`, outside noise)
- Conditions: reference row `inkling2-small-data-processing-cpu16` (`scripts/benchmarks/reference/rows.yaml`), `HuggingFaceFW/fineweb-edu` (`sample-10BT`), model `thinkingmachines/Inkling-2-Small`, CPU only with 16 map workers on CPUs 0-15 on a 1x H100 node (`NVIDIA H100 80GB HBM3` via `nvidia-smi`, Intel Xeon host `GenuineIntel` family `6` model `143` in a Modal gVisor container), cold run of the whole sample per launch, one discarded warm-up launch per side, 5 interleaved repeats per side, seed `null`, vs base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`. Checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`. Median launch-to-exit seconds: `47.7`/`22.2` (head warm-up `21.8`); median seconds saved: `26.3` in clock, `25.5` launch-to-exit; head warm-up ratio `1.00`; median process-tree CPU share `0.68`/`0.42`; in-clock median total time `28.479` s -> `2.170` s (`load 1.348` s, `fused 0.605` s, `write 0.212` s).
- Point `whole sample`: baseline `3511.4` rows/s, head `46082.9` rows/s.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

Run in a clean checkout of `base_commit` (`f08583f65e4bb927f0f3d61d6d16daaa01ef7824`) and in branch `opt-inkling` on 1x H100 (row config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`). Cold wall time from empty caches on the official H100 node was `1.68` min (`101.03` s) for HEAD (`2` minutes rounded up) and `2.18` min (`131.04` s) for BASE.

## What it builds on

Nothing. The encoder applies each tokenizer's own merges, pre-tokenizer rules, and simple added-token patterns, and checks its output on probe texts before activation.

## Limits

`LazyFastTokenizer` activates only for local text-mode bakes (not VLM, completion-only, a chat-template override, remote code or `gigatoken`) of fast-tokenizer directories whose `tokenizer_config.json` and `tokenizer.json` pass equivalence checks (allowlisted unmodified fast classes, no disallowed flags or mismatched overrides); every other tokenizer loads through `AutoTokenizer.from_pretrained` eagerly as before, and `run_dataset_preparation` still loads `AutoConfig.from_pretrained`. Native added-token splitting handles only simple added tokens (`lstrip=rstrip=single_word=normalized=False`); non-simple added tokens or unsupported text still fall back per document to HuggingFace. VLM and chat-mode bakes keep their existing paths. The native path needs `g++` in the image; without it, the bake warns once and falls back to HuggingFace. Native fused tokenize-and-pack runs on in-process threads for both disk-backed and in-memory text-mode splits with `append_eos=true`, a non-null EOS token, string text columns, and `bfd` or `bfd_split` packing, executing a bit-identical C++ port of TRL's `_pack_bfd`; the non-native forked fused path still requires a disk-backed split, and other packing modes keep the two-step path. This data-processing row reads its local `.parquet` input with PyArrow `pq.read_table` on a single local `.parquet` file with no test split (the native C++ Parquet reader in `bpe_parquet.cpp` is not used on packed `prepare_dataset` rows); multi-file, test-split, and local `.json`/`.csv` inputs keep the local-reader path, and local `.arrow` files stay on `load_dataset`. Gains are largest on CPU-bound bakes, where PyArrow's single-row-group Parquet decode and the cold `g++` compile running side by side still bound load. Measured on Modal gVisor containers, where process forks and write syscalls cost more than on bare metal.

## Acknowledgment

- Rules read and accepted by: @alexgaoth, 2026-12-01
