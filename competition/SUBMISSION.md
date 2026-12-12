# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @alexgaoth
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

Halo's text-mode tokenization stage runs end-to-end on a native C++ pipeline (`halo/data/bpe/`, compiled on demand with `g++` into a content-hashed cache) instead of the Python and Rust round trip through HuggingFace `tokenizers` and multiprocessing shards. Inside `load_tokenizer`, `LazyFastTokenizer` probes the top-level `pre_tokenizer` field of `tokenizer.json`, maps it to the Tekken scanner, and immediately starts a detached combined `/bin/sh` build wave with hidden visibility linked via `gcc` + `gold` (aborting the build if no lazy tokenizer is returned; at exit only the launching process drains it). The page-parallel C++ Parquet reader (`bpe_parquet.cpp`, 1 translation unit at `-O1`, 3 exported `halo_*` symbols, `UNCOMPRESSED`/`SNAPPY` single-row-group null-free flat string files) links as its own standalone library as soon as its unit compiles and renames atomically into place, so `load_input_dataset` decodes without waiting for the BPE units (`waited 0.07` s median across `head-1..5.log`). The BPE library compiles only the probed Tekken scanner alongside the 5 common units (6 translation units instead of all 9 BPE units: `-O3` encoder, Tekken scanner, batch, and packer; `-O1` JSON builder; `-O0` lookup tables; 7 units total across the combined probed build wave; 10 exported `halo_*` symbols; BPE library `waited 0.00` s on all 5 repeats; native encoder `ready in 0.07` s median), keys the cache by scanner set so a library built without a tokenizer's scanner refuses to encode rather than falling back, and parses vocab and merges directly in C++ from serialized tokenizer JSON bytes. For local fast-tokenizer checkpoints whose `tokenizer_config.json` and `tokenizer.json` pass equivalence checks, `LazyFastTokenizer` defers `AutoTokenizer.from_pretrained` off the timed tokenization clock, self-probes the native encoder without HuggingFace, and loads the real tokenizer once, under a lock, on any other attribute access. Simple added tokens (Mistral-4's 1,000 added tokens, all with `lstrip=rstrip=single_word=normalized=False`) split natively via leftmost-longest matching in C++, so all 100,000 FineWeb-Edu documents encode in C++ with zero HuggingFace fallbacks; NFC fallback text is normalized with Rust `tokenizers.normalizers.NFC()`. Raw text-mode tokenization (`coordinated_native_text_map`) then runs in-process on threads over shared `BpeTables`, folding empty-row filtering inline, reusing output buffers from a pool (returned only after each table is written), and streaming 512-row `int32` Arrow batches into one Arrow cache file under `HF_DATASETS_CACHE`. Reentrant `tokenizer_memo_scope` caches serialization and hashes across the run. This tokenization row does not pack (fused threaded encode-and-pack with C++ `_pack_bfd` applies only to packed `prepare_dataset` runs); the tokenized rows stay bit-identical and the reference kit's batch digests match on every repeat.

## Result

- Metric: text-tokens per second over the whole pinned text sample, on 16 pinned CPUs (`text-tokens/s`)
- Headline: `4791826.1` -> `91357646.3` text-tokens/s (gain `19.0653`, `+1806.53%`, outside noise)
- Conditions: reference row `mistral-small-4-tokenization-cpu16` (`scripts/benchmarks/reference/rows.yaml`), `HuggingFaceFW/fineweb-edu` (`sample-10BT`), model `mistralai/Mistral-Small-4-119B-2603`, CPU only with 16 map workers on CPUs 0-15 on a 1x H100 node (`NVIDIA H100 80GB HBM3` via `nvidia-smi`, Intel Xeon host `GenuineIntel` family `6` model `143` in a Modal gVisor container), cold run of the whole sample per launch, one discarded warm-up launch per side, 5 interleaved repeats per side, seed `null`, vs base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`. Checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`. Median launch-to-exit seconds: `38.7`/`18.2` (head warm-up `17.9`); median seconds saved: `20.7` in clock, `20.5` launch-to-exit; head warm-up ratio `1.05`; median process-tree CPU share `0.71`/`0.51`; in-clock median tokenization time `21.837` s -> `1.145` s.
- Point `whole sample`: baseline `4791826.1` text-tokens/s, head `91357646.3` text-tokens/s.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Run in a clean checkout of `base_commit` (`f08583f65e4bb927f0f3d61d6d16daaa01ef7824`) and in branch `opt-mistral` on 1x H100 (row config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`). Cold wall time from empty caches on the official H100 node was `1.81` min (`108.57` s) for HEAD (`2` minutes rounded up) and `1.99` min (`119.14` s) for BASE.

## What it builds on

Nothing. The encoder applies each tokenizer's own merges, pre-tokenizer rules, and simple added-token patterns, and checks its output on probe texts before activation.

## Limits

`LazyFastTokenizer` activates only for local text-mode bakes (not VLM, completion-only, a chat-template override, remote code or `gigatoken`) of fast-tokenizer directories whose `tokenizer_config.json` and `tokenizer.json` pass equivalence checks (allowlisted unmodified fast classes, no disallowed flags or mismatched overrides); every other tokenizer loads through `AutoTokenizer.from_pretrained` eagerly as before, and the proxy loads the real tokenizer once, under a lock, on any attribute it does not implement. If `tokenizer.json` has no top-level `pre_tokenizer`, has it more than once, or has one that no native scanner matches, or when a caller does not probe, the build compiles all 4 scanners (9 BPE translation units) instead of a single probed scanner; a scanner-selective library built without a tokenizer's scanner refuses to encode instead of falling back. Native added-token splitting handles only simple added tokens (`lstrip=rstrip=single_word=normalized=False`); complex added tokens or unsupported text still fall back per document to HuggingFace. The standalone page-parallel native Parquet reader handles only a single local single-row-group, null-free flat string `.parquet` file (`UNCOMPRESSED` or `SNAPPY`, `PLAIN`/`RLE`/dictionary encodings); other Parquet layouts, multi-file, test-split, and local `.json`/`.csv` inputs fall back to PyArrow or the local-reader path, and `.arrow` files stay on `load_dataset`. Other SentencePiece-style tokenizers (outside Gemma 4's shape), VLM, and chat-mode tokenization keep their existing paths. The native path needs `g++` in the image; without it, tokenization warns once and falls back to HuggingFace. This tokenization row calls `tokenize_dataset` directly without packing, so fused in-process threaded encode-and-pack (`_pack_bfd`) applies only to packed `prepare_dataset` runs and does not run on this row. Measured on Modal gVisor containers, where process forks and write syscalls cost more than on bare metal.

## Acknowledgment

- Rules read and accepted by: @alexgaoth, 2026-12-01
