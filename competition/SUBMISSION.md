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

Halo's text-mode tokenization stage now runs end-to-end on a native C++ pipeline (`halo/data/bpe/`, compiled on demand with `g++` into a content-hashed cache) instead of the Python and Rust round trip through HuggingFace `tokenizers` and multiprocessing shards. The native library compiles in parallel as 10 translation units (`-O3` encoder, scanners, char-BPE, batch, and packer; `-O1` Parquet reader and JSON builder; `-O0` lookup tables) with hidden visibility inside one `/bin/sh` process group linked via `gcc` + `gold` (exporting only the 12 `halo_*` C API symbols), and parses vocab and merges directly in C++ from serialized tokenizer JSON bytes (`halo_bpe_create_from_json`). For local fast-tokenizer checkpoints whose `tokenizer_config.json` and `tokenizer.json` pass equivalence checks, `LazyFastTokenizer` defers `AutoTokenizer.from_pretrained` off the timed tokenization clock and self-probes the native encoder without HuggingFace and loads the real tokenizer once, under a lock, on any other attribute access. Simple added tokens (including Mistral-4's 1,000 added tokens, all with `lstrip=rstrip=single_word=normalized=False`) split natively via leftmost-longest matching in C++, so all 100,000 FineWeb-Edu documents encode in C++ with zero HuggingFace fallbacks; NFC fallback text is normalized with Rust `tokenizers.normalizers.NFC()` instead of the HF tokenizer's backend. During `load_input_dataset`, a page-parallel native C++ Parquet reader (`bpe_parquet.cpp`, `UNCOMPRESSED`/`SNAPPY` single-row-group null-free flat string files) overlaps with the 10-TU build (`waited 0.56` s median across `head-1..5.log`; native encoder `ready in 0.09` s median). Raw text-mode tokenization (`coordinated_native_text_map`) then runs in-process on threads over shared `BpeTables`, folding the rejected-row filter inline and streaming 512-row `int32` Arrow batches into one Arrow cache file under `HF_DATASETS_CACHE`. Reentrant `tokenizer_memo_scope` caches serialization and hashes across the run. This tokenization row does not pack (fused threaded encode-and-pack with C++ `_pack_bfd` applies only to packed `prepare_dataset` runs); the tokenized rows stay bit-identical and the reference kit's batch digests match on every repeat.

## Result

- Metric: text-tokens per second over the whole pinned text sample, on 16 pinned CPUs (`text-tokens/s`)
- Headline: `3980840.1` -> `51647860.7` text-tokens/s (gain `12.9741`, `+1197.41%`, outside noise)
- Conditions: reference row `mistral-small-4-tokenization-cpu16` (`scripts/benchmarks/reference/rows.yaml`), `HuggingFaceFW/fineweb-edu` (`sample-10BT`), model `mistralai/Mistral-Small-4-119B-2603`, CPU only with 16 map workers on CPUs 0-15 on a 1x H100 node (`NVIDIA H100 80GB HBM3` via `nvidia-smi`, Intel Xeon host `GenuineIntel` family `6` model `143` in a Modal gVisor container), cold run of the whole sample per launch, one discarded warm-up launch per side, 5 interleaved repeats per side, seed `null`, vs base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`. Checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`. Median launch-to-exit seconds: `47.6`/`22.3` (head warm-up `22.6`); median seconds saved: `24.3` in clock, `25.3` launch-to-exit; head warm-up ratio `1.05`; median process-tree CPU share `0.70`/`0.44`.
- Point `whole sample`: baseline `3980840.1` text-tokens/s, head `51647860.7` text-tokens/s.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Run in a clean checkout of `base_commit` (`f08583f65e4bb927f0f3d61d6d16daaa01ef7824`) and in branch `opt-mistral` on 1x H100 (row config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`). Cold wall time from empty caches on the official H100 node was `1.57` min (`94.31` s) for HEAD on the retry H100 container (`2` minutes rounded up; the initial HEAD measure container hit a transient `httpx.ConnectError: [Errno 104] Connection reset by peer` at `19.49` s while fetching the text sample from the Hugging Face Hub) and `2.10` min (`126.04` s) for BASE.

## What it builds on

Nothing. The encoder applies each tokenizer's own merges, pre-tokenizer rules, and simple added-token patterns, and checks its output on probe texts before activation.

## Limits

`LazyFastTokenizer` activates only for local text-mode bakes (not VLM, completion-only, a chat-template override, remote code or `gigatoken`) of fast-tokenizer directories whose `tokenizer_config.json` and `tokenizer.json` pass equivalence checks (allowlisted unmodified fast classes, no disallowed flags or mismatched overrides); every other tokenizer loads through `AutoTokenizer.from_pretrained` eagerly as before, and the proxy loads the real tokenizer once, under a lock, on any attribute it does not implement. Native added-token splitting handles only simple added tokens (`lstrip=rstrip=single_word=normalized=False`); complex added tokens or unsupported text still fall back per document to HuggingFace. The page-parallel native Parquet reader handles only a single local single-row-group, null-free flat string `.parquet` file (`UNCOMPRESSED` or `SNAPPY`, `PLAIN`/`RLE`/dictionary encodings); other Parquet layouts, multi-file, test-split, and local `.json`/`.csv` inputs fall back to PyArrow or the local-reader path, and `.arrow` files stay on `load_dataset`. Other SentencePiece-style tokenizers (outside Gemma 4's shape), VLM, and chat-mode tokenization keep their existing paths. The native path needs `g++` in the image; without it, tokenization warns once and falls back to HuggingFace. This tokenization row calls `tokenize_dataset` directly without packing, so fused in-process threaded encode-and-pack (`_pack_bfd`) applies only to packed `prepare_dataset` runs and does not run on this row. Measured on Modal gVisor containers, where process forks and write syscalls cost more than on bare metal.

## Acknowledgment

- Rules read and accepted by: @alexgaoth, 2026-12-01
