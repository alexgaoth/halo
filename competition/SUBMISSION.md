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

Halo's text-mode tokenization stage now encodes with a native C++ byte-level BPE encoder (`halo/data/bpe/`, compiled with `g++` at run time into a content-hashed cache) instead of the Python and Rust round trip through HuggingFace `tokenizers`, using the tekken pre-tokenizer with `ignore_merges` (the encoder covers the Qwen2, o200k and tekken pre-tokenizers) and checking its IDs against HuggingFace `tokenizers` on probe texts before use. The native library compiles in parallel as 4 translation units with hidden visibility (encoder, scanners, and tables at `-O3`, JSON table builder at `-O1`, exporting only the 9 `halo_*` C API symbols), and builds the vocab and merges tables directly in C++ from the serialized tokenizer JSON bytes instead of parsing in Python, cutting cold encoder setup (`0.70` s median `ready in` across `head-1..5.log`, `0.64` s compile). The encoder reads Arrow string buffers and writes `int32` Arrow list arrays directly without building Python lists, normalizes text that needs NFC with the tokenizer's own Rust normalizer when NFC is configured, and sends a document to HuggingFace only when it holds an added token or text the native scanner does not accept. Around the encoder, batched text mapping folds the rejected-row filter inline, byte-balanced shard splitting evens worker load, unpickled forked map callables avoid re-pickling the tokenizer per worker, fast map cache-key hashing avoids redundant tokenizer serialization, and local parquet/json/csv inputs load through `Dataset.from_parquet`/`from_json`/`from_csv` instead of `load_dataset` to skip the download-count request. This tokenization row does not pack (fused in-process threaded encode-and-pack, direct PyArrow `pq.read_table`, and overlapped warm `g++` build do not run on this row); the tokenized rows stay bit-identical and the reference kit's batch digests match on every repeat.

## Result

- Metric: text-tokens per second over the whole pinned text sample, on 16 pinned CPUs (`text-tokens/s`)
- Headline: `4445230.5` -> `23767655.8` text-tokens/s (gain `5.3468`, `+434.68%`, outside noise)
- Conditions: reference row `mistral-small-4-tokenization-cpu16` (`scripts/benchmarks/reference/rows.yaml`), `HuggingFaceFW/fineweb-edu` (`sample-10BT`), model `mistralai/Mistral-Small-4-119B-2603`, CPU only with 16 map workers on CPUs 0-15 on a 1x H100 node (`NVIDIA H100 80GB HBM3` via `nvidia-smi`, Intel Xeon host `GenuineIntel` family `6` model `143` in a Modal gVisor container), cold run of the whole sample per launch, one discarded warm-up launch per side, 5 interleaved repeats per side, seed `null`, vs base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`. Checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`. Median launch-to-exit seconds: `41.5`/`21.7` (head warm-up `21.2`); median seconds saved: `19.1` in clock, `19.8` launch-to-exit; head warm-up ratio `0.97`; median process-tree CPU share `0.70`/`0.22`.
- Point `whole sample`: baseline `4445230.5` text-tokens/s, head `23767655.8` text-tokens/s.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Run in a clean checkout of `base_commit` (`f08583f65e4bb927f0f3d61d6d16daaa01ef7824`) and in branch `opt-mistral` on 1x H100 (row config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`). Cold wall time from empty caches on the official H100 node was `1.70` min (`102.11` s) for HEAD (`2` minutes rounded up) and `1.93` min (`115.67` s) for BASE.

## What it builds on

Nothing. The encoder applies each tokenizer's own merges and pre-tokenizer rules and checks its output against HuggingFace `tokenizers`.

## Limits

SentencePiece-style tokenizers (Gemma 4) stay on the HuggingFace tokenizer path, and VLM and chat-mode tokenization keep their existing paths. The native path needs `g++` in the image; without it, tokenization warns once and falls back to HuggingFace. This tokenization row calls `tokenize_dataset` directly without packing, so fused in-process threaded encode-and-pack (`_pack_bfd`), direct PyArrow `pq.read_table`, overlapped warm `g++` build during tokenizer load, and forked-child dataset load apply only to full `prepare_dataset` runs and do not run on this row. Local `.arrow` files stay on `load_dataset`. Measured on Modal gVisor containers, where process forks and write syscalls cost more than on bare metal.

## Acknowledgment

- Rules read and accepted by: @alexgaoth, 2026-12-01
