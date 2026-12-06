# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): nemotron-3.5-lightning-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @alexgaoth
- Branch of the public fork that holds the final code: opt-nemotron

## What changed and why

Halo's text-mode data bake now tokenizes with a native C++ byte-level BPE encoder (`halo/data/bpe/`, compiled with `g++` at run time into a content-hashed cache) instead of the Python and Rust round trip through HuggingFace `tokenizers`, using the tekken pre-tokenizer with `ignore_merges` (the encoder covers the Qwen2, o200k and tekken pre-tokenizers) and checking its IDs against HuggingFace `tokenizers` on probe texts before use. The encoder reads Arrow string buffers and writes Arrow list arrays directly without building Python lists, normalizes text that needs NFC with the tokenizer's own Rust normalizer when NFC is configured, and sends a document to HuggingFace only when it holds an added token or text the native scanner does not accept. On local `.parquet` text-mode rows, native encode and pack run on threads in the bake's own process over shared BPE tables with a bit-identical C++ port of TRL's `_pack_bfd` (same 1,000-kept-row blocks, same packed rows, no worker pool and no intermediate tokenized shards). The Parquet input is read with PyArrow `pq.read_table` on a thread overlapped with tokenizer load, encoder setup, and `g++` compilation; the packed in-memory table is fingerprinted from its map cache key so `datasets` no longer hashes the whole table; and bake-scoped tokenizer serialization memoization avoids repeated `backend.to_str()` and `len(tokenizer)` calls. Other inputs keep the forked-child loader, local-reader path, and unpickled forked map callables. The baked rows stay bit-identical: the reference kit's batch digests match on every repeat.

## Result

- Metric: rows per second over the whole pinned text sample, on 16 pinned CPUs (`rows/s`)
- Headline: `4105.3` -> `46210.7` rows/s (gain `11.2565`, `+1025.65%`, outside noise)
- Conditions: reference row `nemotron-3.5-lightning-data-processing-cpu16` (`scripts/benchmarks/reference/rows.yaml`), `HuggingFaceFW/fineweb-edu` (`sample-10BT`), model `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, CPU only with 16 map workers on CPUs 0-15 on a 1x H100 node (`NVIDIA H100 80GB HBM3` via `nvidia-smi`, Intel Xeon host in a Modal gVisor container), cold run of the whole sample per launch, one discarded warm-up launch per side, 5 interleaved repeats per side, seed `null`, vs base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`. Checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`. Median launch-to-exit seconds: `42.9`/`20.6` (head warm-up `20.2`); median seconds saved: `22.2` in clock, `22.3` launch-to-exit; head warm-up ratio `0.97`; median process-tree CPU share `0.69`/`0.30`.
- Point `whole sample`: baseline `4105.3` rows/s, head `46210.7` rows/s.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

Run in a clean checkout of `base_commit` (`f08583f65e4bb927f0f3d61d6d16daaa01ef7824`) and in branch `opt-nemotron` on 1x H100 (row config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`). Cold wall time from empty caches on the official H100 node was `1.27` min (`76.10` s) for HEAD (`2` minutes rounded up) and `1.70` min (`102.03` s) for BASE.

## What it builds on

Nothing. The encoder applies each tokenizer's own merges and pre-tokenizer rules and checks its output against HuggingFace `tokenizers`.

## Limits

SentencePiece-style tokenizers (Gemma 4) stay on the HuggingFace tokenizer path, and VLM and chat-mode bakes keep their existing paths. The native path needs `g++` in the image; without it, the bake warns once and falls back to HuggingFace. Native fused tokenize-and-pack runs on in-process threads for both disk-backed and in-memory text-mode splits with `append_eos=true`, a non-null EOS token, string text columns, and `bfd` or `bfd_split` packing, executing a bit-identical C++ port of TRL's `_pack_bfd`; the non-native forked fused path still requires a disk-backed split, and other packing modes keep the two-step path. The direct PyArrow Parquet read applies only to one local `.parquet` file with no test split; multi-file, test-split, and local `.json`/`.csv` inputs keep the local-reader path, and local `.arrow` files stay on `load_dataset`. Gains are largest on CPU-bound bakes, where the cold `g++` compile and PyArrow Parquet read running side by side now take most of `load`. Measured on Modal gVisor containers, where process forks and write syscalls cost more than on bare metal.

## Acknowledgment

- Rules read and accepted by: @alexgaoth, 2026-12-01
