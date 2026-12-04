# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): qwen3-4b-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @alexgaoth
- Branch of the public fork that holds the final code: work

## What changed and why

Halo's text-mode data bake now tokenizes with a native C++ byte-level BPE encoder (`halo/data/bpe/`, compiled with `g++` at run time into a content-hashed cache) instead of the Python and Rust round trip through HuggingFace `tokenizers`, covering the Qwen2, o200k and tekken pre-tokenizers and checking its IDs against HuggingFace `tokenizers` on probe texts before use. The encoder reads Arrow string buffers and writes Arrow list arrays directly without building Python lists, normalizes text that needs NFC with the tokenizer's own Rust normalizer, and sends a document to HuggingFace only when it holds an added token or text the native scanner does not accept. Around the encoder, the map splits rows into byte-balanced shards and passes its callable to forked workers without pickling, the `g++` build overlaps with tokenizer load, the input dataset loads in a forked child during tokenizer and encoder setup, and the tokenizer is serialized once per bake. Every change keeps the baked rows bit-identical: the reference kit's batch digests match on every repeat.

## Result

- Metric: rows per second over the whole pinned text sample, on 16 pinned CPUs (`rows/s`)
- Headline: `3147.3` -> `23657.4` rows/s (gain `7.5167`, `+651.67%`, outside noise)
- Conditions: reference row `qwen3-4b-data-processing-cpu16` (`scripts/benchmarks/reference/rows.yaml`), `HuggingFaceFW/fineweb-edu` (`sample-10BT`), model `Qwen/Qwen3-4B-Instruct-2507`, CPU only with 16 map workers on CPUs 0-15 on a 1x H100 node (`NVIDIA H100 80GB HBM3` via `nvidia-smi`, Modal gVisor container), cold run of the whole sample per launch, one discarded warm-up launch per side, 5 interleaved repeats per side, seed `null`, vs base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`. Checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`. Median launch-to-exit seconds: `54.1`/`25.6` (head warm-up `24.9`); median seconds saved: `27.6` in clock, `28.5` launch-to-exit; head warm-up ratio `0.94`; median process-tree CPU share `0.70`/`0.36`.
- Point `whole sample`: baseline `3147.3` rows/s, head `23657.4` rows/s.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Run in a clean checkout of `base_commit` (`f08583f65e4bb927f0f3d61d6d16daaa01ef7824`) and in this branch on 1x H100 (row config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`). Cold HEAD wall time from empty caches was `1.32` min on the official H100 node and `2.81` min on the rehearsal H100 node (`3` minutes rounded up).

## What it builds on

Nothing. The encoder applies each tokenizer's own merges and pre-tokenizer rules and checks its output against HuggingFace `tokenizers`.

## Limits

SentencePiece-style tokenizers (Gemma 4) stay on the HuggingFace path, and VLM and chat-mode bakes keep their existing paths. The native path needs `g++` in the image; without it, the bake warns once and falls back to HuggingFace. Gains are largest on CPU-bound bakes, while packing and the two worker-pool start-ups are unchanged and now take a larger share of the time. Measured on Modal gVisor containers, where process forks cost more than on bare metal.

## Acknowledgment

- Rules read and accepted by: @alexgaoth, 2026-12-01
