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

Halo's text-mode data bake on Gemma 4 runs on the HuggingFace tokenizer path and speeds up every stage around it without changing the baked tokens. Batched text mapping calls `backend_tokenizer.encode_batch_fast` directly with `int32` features, skips `attention_mask` generation when packing, and folds the rejected-row filter into the map stage. Tokenize workers pack their own rows along byte-balanced 1,000-kept-row worker shards so text-mode packing runs in one worker pool with no intermediate tokenized shards, while fork-inherited map callables avoid pickling the tokenizer per worker. During setup, local parquet/json/csv inputs load through `Dataset.from_parquet`/`from_json`/`from_csv` instead of `load_dataset` to skip the download-count request, input dataset loading runs in a forked child overlapped with tokenizer setup, and single-per-bake tokenizer serialization cuts redundant serializer calls. The baked rows stay bit-identical: the reference kit's batch digests match on every repeat.

## Result

- Metric: rows per second over the whole pinned text sample, on 16 pinned CPUs (`rows/s`)
- Headline: `3036.7` -> `7027.4` rows/s (gain `2.3142`, `+131.42%`, outside noise)
- Conditions: reference row `gemma4-26b-a4b-data-processing-cpu16` (`scripts/benchmarks/reference/rows.yaml`), `HuggingFaceFW/fineweb-edu` (`sample-10BT`), model `google/gemma-4-26B-A4B-it`, CPU only with 16 map workers on CPUs 0-15 on a 1x H100 node (`NVIDIA H100 80GB HBM3` via `nvidia-smi`, Intel Xeon host in a Modal gVisor container), cold run of the whole sample per launch, one discarded warm-up launch per side, 5 interleaved repeats per side, seed `null`, vs base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`. Checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`. Median launch-to-exit seconds: `51.8`/`32.9` (head warm-up `34.3`); median seconds saved: `18.7` in clock, `18.9` launch-to-exit; head warm-up ratio `1.03`; median process-tree CPU share `0.59`/`0.66`.
- Point `whole sample`: baseline `3036.7` rows/s, head `7027.4` rows/s.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

Run in a clean checkout of `base_commit` (`f08583f65e4bb927f0f3d61d6d16daaa01ef7824`) and in branch `opt-gemma` on 1x H100 (row config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`). Cold wall time from empty caches on the official H100 node was `2.04` min (`122.61` s) for HEAD (`3` minutes rounded up) and `2.43` min (`145.53` s) for BASE.

## What it builds on

Nothing. All changes extend Halo's existing data-preparation pipeline and HuggingFace `tokenizers` integration.

## Limits

Gemma 4 uses a SentencePiece-style tokenizer and stays on the HuggingFace tokenizer path (`encode_batch_fast`); it does not use the repository's byte-level BPE fast path. VLM and chat-mode bakes keep their existing paths. Fused single-pool tokenize-and-pack applies to disk-backed text-mode bakes with `append_eos=true`, a non-null EOS token, string text columns, and `bfd` or `bfd_split` packing; other packing modes keep the two-step path, and TRL's `_pack_bfd` algorithm itself is unchanged. Local `.arrow` files stay on `load_dataset`. Measured on Modal gVisor containers, where process forks and write syscalls cost more than on bare metal.

## Acknowledgment

- Rules read and accepted by: @alexgaoth, 2026-12-01
