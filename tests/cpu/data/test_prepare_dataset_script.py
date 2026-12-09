#!/usr/bin/env python
"""``prepare_dataset.py`` runs the invocations the docs publish and fails fast when it cannot, through the real
``main()`` in a fresh subprocess so the accelerate singleton starts unset. A ``--num_shards N`` publish must be
what the sharded loader hands ``N`` DP ranks, every row exactly once."""

import contextlib
import json
import logging
import multiprocessing
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, DatasetDict, load_from_disk
from datasets.table import MemoryMappedTable
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.bpe.encoder import QWEN2_PATTERN, resolve_cached_encoder_key
from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig, load_preprocessed_metadata
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.sources.loading import load_preprocessed_dataset
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import word_level_tokenizer

_SCRIPT = REPO_ROOT / "scripts/before_training/prepare_dataset.py"

# A real fast tokenizer built in-process, so the unstubbed run needs no download: one id per word.
_WORDS = ("doc", *(str(i) for i in range(32)))

# Runs in a subprocess: stub only the tokenizer load and preprocessing. Reaching the stubbed preprocess proves the load
# ran; the stubbed load reports whether a rejection came before the input was fetched.
_DRIVER = """
import sys, traceback, types

from halo.data.preprocessed import prepare_dataset_tool
from tests.common.repo import load_script_module

mod = load_script_module("scripts/before_training/prepare_dataset.py")


class _ReachedPreprocess(Exception):
    pass


prepare_dataset_tool.load_tokenizer = lambda args: object()  # never used (preprocess is stubbed) — avoids any download
prepare_dataset_tool.AutoConfig = types.SimpleNamespace(
    from_pretrained=lambda *args, **kwargs: types.SimpleNamespace(model_type="qwen3")
)

real_load = prepare_dataset_tool.load_input_dataset


def _load(args):
    print("REACHED_LOAD")
    return real_load(args)


def _boom(**kwargs):
    raise _ReachedPreprocess()


prepare_dataset_tool.load_input_dataset = _load
prepare_dataset_tool.preprocess_dataset = _boom
{prelude}
sys.argv = ["prepare_dataset.py"] + {argv!r}
try:
    mod.main()
except _ReachedPreprocess:
    print("REACHED_PREPROCESS")
except SystemExit as e:
    # Mirror the interpreter: a string payload is the message of an exit-status-1 exit.
    print(f"EXIT:1:{{e.code}}" if isinstance(e.code, str) else f"EXIT:{{e.code}}")
except Exception as e:
    print(f"RAISED:{{type(e).__name__}}:{{e}}")
    traceback.print_exc()
"""


def _run(argv: list[str], prelude: str = "") -> str:
    """Drive ``main()`` with ``argv`` over a two-row local dataset and return what it printed; ``prelude`` runs
    against the loaded module first."""
    with tempfile.TemporaryDirectory() as directory:
        raw = os.path.join(directory, "raw")
        out = os.path.join(directory, "out")  # not created; the local-save branch is never reached
        Dataset.from_dict(
            {
                "prompt": [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]],
                "text": ["a raw document"],
            }
        ).save_to_disk(raw)

        driver = _DRIVER.format(argv=["--input", raw, "--output", out, *argv], prelude=prelude)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run([sys.executable, "-c", driver], capture_output=True, text=True, env=env, cwd=REPO_ROOT)
        return proc.stdout + proc.stderr


# The published pre-training command (agent-docs/training-methods/pretraining.md), minus the S3 paths.
_DOC_TEXT_ARGV = [
    "--model_name_or_path",
    "dummy-model",
    "--mode",
    "text",
    "--text_field",
    "text",
    "--max_length",
    "8192",
    "--pack_sequences",
    "--packing_strategy",
    "bfd",
    "--num_shards",
    "2",
]

# The published SFT pre-processing command (agent-docs/training-methods/sft.md): chat mode, no marker.
_DOC_CHAT_ARGV = [
    "--model_name_or_path",
    "dummy-model",
    "--max_length",
    "8192",
    "--num_shards",
    "2",
    "--pack_sequences",
]


def test_the_documented_pretraining_invocation_runs():
    """It reaches preprocessing: no flag the user never passed is carried into a mode that rejects it."""
    output = _run(_DOC_TEXT_ARGV)

    assert "REACHED_PREPROCESS" in output, (
        f"the documented pre-training command did not reach preprocessing:\n{output}"
    )


def test_asking_for_completion_masking_in_text_mode_still_fails():
    """Raw text renders no chat template, so there are no user turns to mask and the request is a mistake."""
    output = _run([*_DOC_TEXT_ARGV, "--train_on_completions_only", "--assistant_message_template", "<a>"])

    assert "REACHED_PREPROCESS" not in output, output
    assert "not applicable to mode='text'" in output, output


def test_chat_mode_without_a_response_marker_fails_before_the_input_is_fetched():
    """The labels are baked here, so the marker is required, and the run is refused while that costs nothing."""
    output = _run(_DOC_CHAT_ARGV)

    assert "requires assistant_message_template" in output, output
    assert "REACHED_LOAD" not in output, f"the refusal came after the input dataset was fetched:\n{output}"
    assert "REACHED_PREPROCESS" not in output, output


def test_the_documented_sft_invocation_runs_once_the_marker_is_supplied():
    """With the marker, the same command runs: the guard is about an unbuildable pair."""
    output = _run([*_DOC_CHAT_ARGV, "--assistant_message_template", "<|im_start|>assistant\n"])

    assert "REACHED_PREPROCESS" in output, output


@pytest.mark.parametrize(
    ("argv", "knob", "column"),
    [
        (
            [*_DOC_CHAT_ARGV, "--assistant_message_template", "<a>", "--conversation_field", "messages"],
            "conversation_field",
            "messages",
        ),
        ([*_DOC_TEXT_ARGV, "--text_field", "body"], "text_field", "body"),
        ([*_DOC_CHAT_ARGV, "--assistant_message_template", "<a>", "--tools_field", "tools"], "tools_field", "tools"),
        (
            [*_DOC_CHAT_ARGV, "--assistant_message_template", "<a>", "--reasoning_effort_field", "effort"],
            "reasoning_effort_field",
            "effort",
        ),
    ],
    ids=["conversation", "text", "tools", "level"],
)
def test_a_column_flag_naming_no_input_column_is_refused_before_tokenization(argv, knob, column):
    """Otherwise a bare ``KeyError`` in a map worker, or every row baked without the column."""
    output = _run(argv)

    assert "REACHED_LOAD" in output, output
    assert "REACHED_PREPROCESS" not in output, f"the input reached tokenization with {knob}={column}:\n{output}"
    assert f"{knob}='{column}' names a column" in output, output
    assert "available columns: ['prompt', 'text']" in output, output


@pytest.mark.parametrize(
    ("splits", "refused"), [(("train", "validation"), True), (("train", "test", "validation"), False)]
)
def test_the_held_out_split_the_artifact_bakes_is_checked(splits, refused):
    """A source with no ``test`` bakes its ``validation`` as the test split, so a column missing only there is
    caught; a ``validation`` beside a ``test`` is never baked."""
    conversation = [[{"role": "user", "content": "hi"}]]
    dataset = DatasetDict(
        {name: Dataset.from_dict({"messages" if name == "validation" else "prompt": conversation}) for name in splits}
    )
    config = PreprocessingConfig(model_name_or_path="m")

    if not refused:
        prepare_dataset_tool.require_declared_columns(dataset, config, "src")
        return
    with pytest.raises(ValueError, match=r"conversation_field='prompt' .*\['validation'\]"):
        prepare_dataset_tool.require_declared_columns(dataset, config, "src")


def test_a_multi_process_launch_is_refused_before_the_input_is_fetched():
    """Every rank would run the publish against the same destination."""
    output = _run(
        _DOC_TEXT_ARGV, prelude="prepare_dataset_tool.PartialState = lambda: types.SimpleNamespace(num_processes=2)"
    )

    assert "EXIT:1" in output, output
    assert "single-process tool" in output, output
    assert "REACHED_LOAD" not in output, f"the refusal came after the input dataset was fetched:\n{output}"


def test_sigterm_runs_the_cleanup_that_removes_the_scratch(tmp_path):
    """scancel and docker stop send SIGTERM, whose default action skips every finally block: the scratch, up to twice
    the output, would stay behind with the map workers."""
    prelude = (
        "import time\n"
        "from halo.data.pipeline import coordinated_map\n"
        "def _slow_bake(**kwargs):\n"
        "    print('BAKING', coordinated_map.ensure_cache_dir(), flush=True)\n"
        "    time.sleep(120)\n"
        "prepare_dataset_tool.preprocess_dataset = _slow_bake\n"
    )
    raw = tmp_path / "raw"
    Dataset.from_dict({"text": ["a raw document"]}).save_to_disk(raw)
    driver = _DRIVER.format(
        argv=["--input", str(raw), "--output", str(tmp_path / "out"), *_DOC_TEXT_ARGV], prelude=prelude
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "HF_DATASETS_CACHE": str(tmp_path / "cache"),
    }
    with subprocess.Popen(
        [sys.executable, "-c", driver], stdout=subprocess.PIPE, text=True, env=env, cwd=REPO_ROOT
    ) as proc:
        line = proc.stdout.readline()
        while line and not line.startswith("BAKING"):
            line = proc.stdout.readline()
        assert line, "the bake never started"
        scratch = line.split()[1]
        assert os.path.isdir(scratch)
        proc.send_signal(signal.SIGTERM)
        output = proc.communicate(timeout=60)[0]

    assert f"EXIT:{128 + signal.SIGTERM}" in output, f"the process died without its cleanup: {proc.returncode}"
    assert not os.path.exists(scratch), "the scratch survived the SIGTERM"


def test_packing_a_compressed_kv_model_is_refused_before_the_input_is_fetched():
    """A compressor whose windows cut by row index trains nothing the collator would accept from an offline-packed
    artifact."""
    prelude = (
        "from transformers.models.deepseek_v4 import DeepseekV4Config\n"
        "from tests.common.models import TINY_DSV4_CONFIG\n"
        "prepare_dataset_tool.AutoConfig = types.SimpleNamespace(\n"
        "    from_pretrained=lambda *a, **k: DeepseekV4Config(**TINY_DSV4_CONFIG)\n"
        ")"
    )
    output = _run(_DOC_TEXT_ARGV, prelude=prelude)

    assert "--pack_sequences is refused" in output, output
    assert "REACHED_LOAD" not in output, f"the refusal came after the input dataset was fetched:\n{output}"


_RING_PRELUDE = (
    "from tests.common.tiny_models import TINY_BAILING_RING_FAMILY, tiny_family_model\n"
    "prepare_dataset_tool.AutoConfig = types.SimpleNamespace(\n"
    "    from_pretrained=lambda *a, **k: tiny_family_model(TINY_BAILING_RING_FAMILY).config\n"
    ")"
)


def test_packing_a_model_training_refuses_is_refused_at_the_bake_unless_opted_in():
    refused = _run(_DOC_TEXT_ARGV, prelude=_RING_PRELUDE)
    assert "allow_cross_document_linear_attention" in refused, refused
    assert "REACHED_LOAD" not in refused, f"the refusal came after the input dataset was fetched:\n{refused}"

    opted_in = _run([*_DOC_TEXT_ARGV, "--allow_cross_document_linear_attention", "true"], prelude=_RING_PRELUDE)
    assert "REACHED_LOAD" in opted_in or "REACHED_PREPROCESS" in opted_in, opted_in


def test_the_bake_opt_in_needs_packed_rows():
    argv = [arg for arg in _DOC_TEXT_ARGV if arg != "--pack_sequences"]
    output = _run([*argv, "--allow_cross_document_linear_attention", "true"])
    assert "needs --pack_sequences" in output, output


def test_a_sharded_publish_is_partitioned_disjointly_across_data_parallel_ranks():
    """The real script, unstubbed, with ``--num_shards 4``: a gap silently drops data and an overlap double-trains
    it."""
    num_shards, num_docs = 4, 16
    with tempfile.TemporaryDirectory() as directory:
        raw, tokenizer_dir, out = (os.path.join(directory, name) for name in ("raw", "tok", "out"))
        word_level_tokenizer(_WORDS).save_pretrained(tokenizer_dir)
        # Each document tokenizes to a distinct id sequence, so a row is identifiable after tokenization.
        Dataset.from_dict({"text": [f"doc {i}" for i in range(num_docs)]}).save_to_disk(raw)
        argv = [
            sys.executable,
            _SCRIPT,
            *("--input", raw, "--output", out, "--model_name_or_path", tokenizer_dir),
            *("--mode", "text", "--text_field", "text", "--max_length", "8"),
            *("--num_shards", str(num_shards), "--test_size", "0.25"),
        ]
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
        proc = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=REPO_ROOT)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        with open(os.path.join(out, "metadata.json")) as f:
            assert json.load(f)["num_shards"] == num_shards

        seen: dict[str, list[tuple[int, ...]]] = {"train": [], "test": []}
        for rank in range(num_shards):
            loaded = load_preprocessed_dataset(out, data_parallel_rank=rank, data_parallel_size=num_shards)
            for split in seen:
                rows = [tuple(ids) for ids in loaded[split]["input_ids"]]
                assert rows, f"rank {rank} was handed an empty {split} split"
                seen[split].extend(rows)
        for split, rows in seen.items():
            assert len(rows) == len(set(rows)), f"{split}: a row reached two ranks"
        assert len(seen["train"]) + len(seen["test"]) == num_docs, "the ranks' slices do not add up to the corpus"


def test_the_bake_leaves_no_map_cache_behind_and_stores_no_full_sequence_labels():
    """Each map writes a full corpus copy that nothing reuses in HF_DATASETS_CACHE. A packed full-sequence
    artifact's collator derives labels and mask from ``input_ids``, so stored copies would double it."""
    with tempfile.TemporaryDirectory() as directory:
        raw, tokenizer_dir, out, cache = (os.path.join(directory, name) for name in ("raw", "tok", "out", "cache"))
        word_level_tokenizer(_WORDS).save_pretrained(tokenizer_dir)
        # --pack_sequences reads the model config (the compressed-KV refusal); a stock family's suffices.
        with open(os.path.join(tokenizer_dir, "config.json"), "w") as f:
            json.dump({"model_type": "qwen3"}, f)
        Dataset.from_dict({"text": [f"doc {i}" for i in range(16)]}).save_to_disk(raw)
        os.makedirs(cache)
        argv = [
            sys.executable,
            _SCRIPT,
            *("--input", raw, "--output", out, "--model_name_or_path", tokenizer_dir),
            *("--mode", "text", "--text_field", "text", "--max_length", "8", "--pack_sequences"),
        ]
        env = {
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
            "HF_DATASETS_CACHE": cache,
        }
        proc = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=REPO_ROOT)
        assert proc.returncode == 0, proc.stdout + proc.stderr

        left = [name for name in os.listdir(cache) if not name.endswith(".lock")]
        assert left == [], f"the bake left map caches behind: {left}"
        features = load_preprocessed_dataset(out)["train"].features
        assert set(features) == {"input_ids", "seq_lengths"}, features


@pytest.mark.parametrize(
    ("mode", "is_vlm", "tokenizer_backend", "should_warm"),
    [
        ("text", False, "hf", True),
        ("chat", False, "hf", False),
        ("chat", True, "hf", False),
        ("text", True, "hf", False),
        ("text", False, "gigatoken", False),
    ],
    ids=["text-hf", "chat-hf", "vlm-chat", "vlm-text", "text-gigatoken"],
)
def test_warm_native_bpe_build_gate(tmp_path, monkeypatch, mode, is_vlm, tokenizer_backend, should_warm):
    events: list[str] = []

    @contextlib.contextmanager
    def _fake_warm():
        events.append("warm_enter")
        try:
            yield
        finally:
            events.append("warm_exit")

    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    ds = DatasetDict({"train": Dataset.from_dict({"text": ["hi"], "prompt": [msgs]})})
    monkeypatch.setattr(prepare_dataset_tool, "PartialState", lambda: types.SimpleNamespace(num_processes=1))
    monkeypatch.setattr(prepare_dataset_tool, "warm_native_bpe_build", _fake_warm)
    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", lambda c: events.append("load_tokenizer") or object())
    monkeypatch.setattr(prepare_dataset_tool, "load_vlm_processor", lambda c: events.append("load_vlm") or object())
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", lambda a: ds)
    monkeypatch.setattr(
        prepare_dataset_tool, "resolve_cached_encoder_key", lambda tok: events.append("resolve_encoder")
    )
    monkeypatch.setattr(prepare_dataset_tool, "bake", lambda *a, **k: events.append("bake"))
    monkeypatch.setattr(prepare_dataset_tool, "publish_local_output", lambda s, d: None)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))

    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(tmp_path / "raw"), output=str(tmp_path / "out"))
    config = PreprocessingConfig(
        model_name_or_path="dummy-model", mode=mode, is_vlm=is_vlm, tokenizer_backend=tokenizer_backend
    )
    prepare_dataset_tool.run_dataset_preparation(args, config)

    if should_warm:
        assert events == ["warm_enter", "load_tokenizer", "resolve_encoder", "bake", "warm_exit"]
    else:
        assert "warm_enter" not in events and "warm_exit" not in events and "resolve_encoder" not in events
        assert "bake" in events


def test_input_dataset_loads_concurrently_and_preserves_mmap_across_fork(tmp_path, monkeypatch):
    """Child dataset load overlaps parent tokenizer load and returns a memory-mapped ``DatasetDict`` unchanged."""
    raw = tmp_path / "raw"
    Dataset.from_dict({"text": ["alpha", "beta"]}).save_to_disk(raw)
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(raw), output=str(tmp_path / "out"))
    expected = prepare_dataset_tool.load_input_dataset(args)["train"]

    ctx = multiprocessing.get_context("fork")
    child_started, parent_started, child_saw_parent = ctx.Event(), ctx.Event(), ctx.Event()
    parent_saw_child, captured = {"ok": False}, {}
    real_load = prepare_dataset_tool.load_input_dataset

    def _load_dataset(a):
        child_started.set()
        if parent_started.wait(timeout=5.0):
            child_saw_parent.set()
        return real_load(a)

    def _load_tokenizer(c):
        parent_started.set()
        parent_saw_child["ok"] = child_started.wait(timeout=5.0)
        return object()

    monkeypatch.setattr(prepare_dataset_tool, "PartialState", lambda: types.SimpleNamespace(num_processes=1))
    monkeypatch.setattr(prepare_dataset_tool, "warm_native_bpe_build", contextlib.nullcontext)
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _load_dataset)
    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", _load_tokenizer)
    monkeypatch.setattr(prepare_dataset_tool, "resolve_cached_encoder_key", lambda tok: None)
    monkeypatch.setattr(prepare_dataset_tool, "bake", lambda ds, *a, **k: captured.setdefault("ds", ds))
    monkeypatch.setattr(prepare_dataset_tool, "publish_local_output", lambda s, d: None)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))

    prepare_dataset_tool.run_dataset_preparation(args, PreprocessingConfig(model_name_or_path="dummy", mode="text"))
    got = captured["ds"]["train"]
    assert child_saw_parent.is_set() and parent_saw_child["ok"]
    assert isinstance(got._data, MemoryMappedTable)
    assert got.cache_files == expected.cache_files and got._fingerprint == expected._fingerprint


def test_forked_load_propagates_child_error_and_reaps_child_on_parent_error(tmp_path, monkeypatch):
    """Child load errors reach the caller, and a failing tokenizer load reaps the forked child before unwinding."""
    monkeypatch.setattr(prepare_dataset_tool, "PartialState", lambda: types.SimpleNamespace(num_processes=1))
    monkeypatch.setattr(prepare_dataset_tool, "warm_native_bpe_build", contextlib.nullcontext)
    monkeypatch.setattr(prepare_dataset_tool, "resolve_cached_encoder_key", lambda tok: None)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(tmp_path / "raw"), output=str(tmp_path / "out"))
    config = PreprocessingConfig(model_name_or_path="dummy", mode="text")

    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", lambda c: object())
    monkeypatch.setattr(
        prepare_dataset_tool, "load_input_dataset", lambda a: (_ for _ in ()).throw(FileNotFoundError("missing input"))
    )
    with pytest.raises(FileNotFoundError, match="missing input"):
        prepare_dataset_tool.run_dataset_preparation(args, config)

    class _LocalError(Exception):
        pass

    monkeypatch.setattr(
        prepare_dataset_tool, "load_input_dataset", lambda a: (_ for _ in ()).throw(_LocalError("unpicklable"))
    )
    with pytest.raises(RuntimeError, match="exited with code 1"):
        prepare_dataset_tool.run_dataset_preparation(args, config)

    ctx = multiprocessing.get_context("fork")
    started, child_pid = ctx.Event(), ctx.Value("i", 0)

    def _slow_load(a):
        child_pid.value = os.getpid()
        started.set()
        time.sleep(0.05)
        return DatasetDict({"train": Dataset.from_dict({"text": ["hello"]})})

    def _failing_tokenizer(c):
        assert started.wait(timeout=5.0)
        raise RuntimeError("tokenizer unavailable")

    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _slow_load)
    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", _failing_tokenizer)
    with pytest.raises(RuntimeError, match="tokenizer unavailable"):
        prepare_dataset_tool.run_dataset_preparation(args, config)
    assert child_pid.value > 0
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid.value, 0)


_OPERATION_LOG_RE = re.compile(r"^\[(?P<operation>.+)\] Main \(rank \d+\)(?P<end>\.\.\.| completed)$")


def _make_fast_bpe_tokenizer(*, native: bool) -> PreTrainedTokenizerFast:
    corpus = [
        "The quick brown fox jumps over the lazy dog.",
        "Alpha beta gamma delta epsilon zeta eta theta.",
        "One two three four five six seven eight nine ten.",
    ]
    backend = Tokenizer(models.BPE())
    if native:
        backend.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(QWEN2_PATTERN), behavior="isolated", invert=False),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
    else:
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=512,
        special_tokens=["<|im_end|>", "<|pad|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(corpus, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|im_end|>", pad_token="<|pad|>")
    assert (resolve_cached_encoder_key(tok) is not None) == native
    return tok


def _write_sample_parquet(path, n_rows: int = 1_250) -> None:
    texts = [
        None if i % 41 == 0 else ("" if i % 53 == 0 else f"row {i} alpha beta gamma delta {(i % 7) * 'fox '}")
        for i in range(n_rows)
    ]
    tbl = pa.table({"id": pa.array(range(n_rows), type=pa.int64()), "text": pa.array(texts, type=pa.string())})
    pq.write_table(tbl, path, row_group_size=400)


def _stub_prep_env(monkeypatch, tmp_path, tokenizer) -> None:
    monkeypatch.setattr(prepare_dataset_tool, "PartialState", lambda: types.SimpleNamespace(num_processes=1))
    monkeypatch.setattr(
        prepare_dataset_tool,
        "AutoConfig",
        types.SimpleNamespace(from_pretrained=lambda *a, **k: types.SimpleNamespace(model_type="qwen3")),
    )
    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", lambda _c: tokenizer)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_cache"))


def test_direct_parquet_native_bpe_overlaps_projects_matches_base_and_clock(tmp_path, monkeypatch, caplog):
    """Eligible local Parquet reads only ``text_field`` on a thread overlapped with tokenizer load, emits
    OperationClock load/map/write spans, matches ``Dataset.from_parquet`` output bit-for-bit, and writes
    ``metadata.json`` identical (excluding ``created_at``) to the forked loader."""
    pq_path = tmp_path / "sample.parquet"
    _write_sample_parquet(pq_path)
    tok = _make_fast_bpe_tokenizer(native=True)

    # Base reference through Dataset.from_parquet (disk-backed).
    base_cfg = PreprocessingConfig(
        model_name_or_path="dummy", mode="text", max_length=64, pack_sequences=True, packing_strategy="bfd", num_proc=2
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "base_cache"))
    base_ds = Dataset.from_parquet(str(pq_path), keep_in_memory=False)
    expected = preprocess_dataset(base_ds, tok, base_cfg)["train"]

    _stub_prep_env(monkeypatch, tmp_path, tok)
    reader_started, tok_started = threading.Event(), threading.Event()
    overlap_seen, projected_cols = {"reader": False, "tok": False}, []
    real_read_table = pq.read_table

    def _spy_read_table(source, columns=None, **kwargs):
        projected_cols.append(columns)
        reader_started.set()
        overlap_seen["reader"] = tok_started.wait(timeout=5.0)
        return real_read_table(source, columns=columns, **kwargs)

    def _spy_load_tok(_cfg):
        tok_started.set()
        overlap_seen["tok"] = reader_started.wait(timeout=5.0)
        return tok

    monkeypatch.setattr(prepare_dataset_tool.pq, "read_table", _spy_read_table)
    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", _spy_load_tok)
    real_load_input = prepare_dataset_tool.load_input_dataset
    monkeypatch.setattr(
        prepare_dataset_tool,
        "load_input_dataset",
        lambda _a: (_ for _ in ()).throw(AssertionError("forked loader must not run for eligible local parquet")),
    )

    out_1 = tmp_path / "out_unsharded"
    args_1 = prepare_dataset_tool.PrepareDatasetArguments(input=str(pq_path), output=str(out_1))
    caplog.clear()
    t0 = time.time()
    with caplog.at_level(logging.INFO, logger="halo"):
        prepare_dataset_tool.run_dataset_preparation(args_1, base_cfg)
    t1 = time.time()

    assert overlap_seen == {"reader": True, "tok": True}
    assert projected_cols == [["text"]]
    loaded_1 = load_from_disk(str(out_1))["train"]
    meta_1 = load_preprocessed_metadata(str(out_1))
    assert meta_1 is not None and meta_1.num_shards == 1 and meta_1.total_train_examples == len(expected)
    assert loaded_1.column_names == expected.column_names
    assert loaded_1["input_ids"] == expected["input_ids"]
    assert loaded_1["seq_lengths"] == expected["seq_lengths"]

    # OperationClock spans: load before first op, map op logged start+end, write after last op.
    starts, spans = {}, []
    for rec in caplog.records:
        m = _OPERATION_LOG_RE.match(rec.getMessage())
        if m is None:
            continue
        if m["end"] == "...":
            starts[m["operation"]] = rec.created
        elif m["operation"] in starts:
            spans.append((m["operation"], starts.pop(m["operation"]), rec.created))
    assert len(spans) == 1 and "tokenizing and packing train" in spans[0][0]
    assert spans[0][1] >= t0 and spans[0][2] <= t1

    monkeypatch.setattr(prepare_dataset_tool.pq, "read_table", real_read_table)
    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", lambda _c: tok)
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", real_load_input)
    monkeypatch.setattr(prepare_dataset_tool, "_find_direct_parquet_path", lambda _a, _c: None)
    out_forked = tmp_path / "out_forked"
    prepare_dataset_tool.run_dataset_preparation(
        prepare_dataset_tool.PrepareDatasetArguments(input=str(pq_path), output=str(out_forked)), base_cfg
    )
    direct_meta = json.loads((out_1 / "metadata.json").read_text())
    forked_meta = json.loads((out_forked / "metadata.json").read_text())
    direct_meta.pop("created_at")
    forked_meta.pop("created_at")
    assert direct_meta == forked_meta


def test_direct_parquet_unsupported_tokenizer_spills_arrow_reaches_forked_fused_and_matches_base(
    tmp_path, monkeypatch
):
    """An unsupported tokenizer (Gemma-like, ``encoder_key is None``) spills the direct-read Parquet table to a
    single Arrow file so ``cache_files`` is non-empty for the forked fused path, cleans it up on exit, and matches
    ``Dataset.from_parquet`` output bit-for-bit."""
    pq_path = tmp_path / "gemma_like.parquet"
    _write_sample_parquet(pq_path)
    tok = _make_fast_bpe_tokenizer(native=False)

    cfg = PreprocessingConfig(
        model_name_or_path="dummy", mode="text", max_length=64, pack_sequences=True, packing_strategy="bfd", num_proc=2
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "base_cache"))
    expected = preprocess_dataset(Dataset.from_parquet(str(pq_path), keep_in_memory=False), tok, cfg)["train"]

    _stub_prep_env(monkeypatch, tmp_path, tok)
    seen: dict[str, object] = {}
    real_bake = prepare_dataset_tool.bake

    def _spy_bake(dataset, tokenizer_or_processor, config, output_dir, scratch):
        train_split = dataset["train"]
        seen["cache_files"] = list(train_split.cache_files)
        seen["table_type"] = type(train_split._data)
        seen["cache_exists_during_bake"] = bool(train_split.cache_files) and os.path.isfile(
            train_split.cache_files[0]["filename"]
        )
        return real_bake(dataset, tokenizer_or_processor, config, output_dir, scratch)

    monkeypatch.setattr(prepare_dataset_tool, "bake", _spy_bake)
    out = tmp_path / "out_gemma"
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(pq_path), output=str(out))
    prepare_dataset_tool.run_dataset_preparation(args, cfg)

    assert seen["cache_files"] and seen["cache_exists_during_bake"] is True
    assert seen["table_type"] is MemoryMappedTable
    assert not os.path.exists(seen["cache_files"][0]["filename"])

    loaded = load_from_disk(str(out))["train"]
    assert loaded["input_ids"] == expected["input_ids"]
    assert loaded["seq_lengths"] == expected["seq_lengths"]

    monkeypatch.setattr(prepare_dataset_tool, "bake", real_bake)
    monkeypatch.setattr(prepare_dataset_tool, "_find_direct_parquet_path", lambda _a, _c: None)
    out_forked = tmp_path / "out_gemma_forked"
    prepare_dataset_tool.run_dataset_preparation(
        prepare_dataset_tool.PrepareDatasetArguments(input=str(pq_path), output=str(out_forked)), cfg
    )
    direct_meta = json.loads((out / "metadata.json").read_text())
    forked_meta = json.loads((out_forked / "metadata.json").read_text())
    direct_meta.pop("created_at")
    forked_meta.pop("created_at")
    assert direct_meta == forked_meta


@pytest.mark.parametrize("image_col", ["image", "images", "pixel_values"])
def test_direct_parquet_refuses_unconsumed_image_columns(tmp_path, monkeypatch, image_col):
    """Unconsumed image columns in a local Parquet file are rejected from its schema before reading data."""
    pq_path = tmp_path / f"with_{image_col}.parquet"
    pq.write_table(pa.table({"text": ["hello", "world"], image_col: [b"x", b"y"]}), pq_path)
    _stub_prep_env(monkeypatch, tmp_path, _make_fast_bpe_tokenizer(native=True))
    monkeypatch.setattr(
        prepare_dataset_tool.pq,
        "read_table",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("read_table must not run when schema is refused")),
    )
    cfg = PreprocessingConfig(model_name_or_path="dummy", mode="text", max_length=64, pack_sequences=True, num_proc=2)
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(pq_path), output=str(tmp_path / "out"))
    with pytest.raises(ValueError, match="carries the image column"):
        prepare_dataset_tool.run_dataset_preparation(args, cfg)


def test_direct_parquet_refuses_missing_text_field(tmp_path, monkeypatch):
    """A local Parquet file lacking ``text_field`` fails loud from its schema before reading data."""
    pq_path = tmp_path / "no_text.parquet"
    pq.write_table(pa.table({"body": ["hello", "world"]}), pq_path)
    _stub_prep_env(monkeypatch, tmp_path, _make_fast_bpe_tokenizer(native=True))
    monkeypatch.setattr(
        prepare_dataset_tool.pq,
        "read_table",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("read_table must not run when text_field is missing")),
    )
    cfg = PreprocessingConfig(model_name_or_path="dummy", mode="text", max_length=64, pack_sequences=True, num_proc=2)
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(pq_path), output=str(tmp_path / "out"))
    with pytest.raises(ValueError, match="text_field='text' names a column"):
        prepare_dataset_tool.run_dataset_preparation(args, cfg)


def test_direct_parquet_propagates_reader_error_and_joins_reader_on_tokenizer_error(tmp_path, monkeypatch):
    """Reader-thread exceptions propagate to the caller, and tokenizer errors still join the reader thread."""
    pq_path = tmp_path / "err.parquet"
    pq.write_table(pa.table({"text": ["hello", "world"]}), pq_path)
    tok = _make_fast_bpe_tokenizer(native=True)
    _stub_prep_env(monkeypatch, tmp_path, tok)
    cfg = PreprocessingConfig(model_name_or_path="dummy", mode="text", max_length=64, pack_sequences=True, num_proc=2)
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(pq_path), output=str(tmp_path / "out"))

    monkeypatch.setattr(
        prepare_dataset_tool.pq, "read_table", lambda *a, **k: (_ for _ in ()).throw(OSError("corrupt parquet"))
    )
    with pytest.raises(OSError, match="corrupt parquet"):
        prepare_dataset_tool.run_dataset_preparation(args, cfg)

    started, finished = threading.Event(), threading.Event()
    real_read_table = pq.read_table

    def _slow_read(source, columns=None, **kwargs):
        started.set()
        time.sleep(0.05)
        try:
            return real_read_table(source, columns=columns, **kwargs)
        finally:
            finished.set()

    def _failing_tok(_cfg):
        assert started.wait(timeout=5.0)
        raise RuntimeError("tokenizer load failed")

    monkeypatch.setattr(prepare_dataset_tool.pq, "read_table", _slow_read)
    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", _failing_tok)
    with pytest.raises(RuntimeError, match="tokenizer load failed"):
        prepare_dataset_tool.run_dataset_preparation(args, cfg)
    assert finished.is_set(), "reader thread must be joined before tokenizer error unwinds"


@pytest.mark.parametrize("ext", [".json", ".csv"])
def test_local_json_and_csv_stay_on_forked_path(tmp_path, monkeypatch, ext):
    """Non-Parquet local data files (``.json``, ``.csv``) continue using the forked ``load_input_dataset`` path."""
    data_path = tmp_path / f"sample{ext}"
    if ext == ".json":
        data_path.write_text("\n".join(json.dumps({"text": f"alpha beta {i}"}) for i in range(8)) + "\n")
    else:
        data_path.write_text("text\n" + "\n".join(f"alpha beta {i}" for i in range(8)) + "\n")

    tok = _make_fast_bpe_tokenizer(native=True)
    _stub_prep_env(monkeypatch, tmp_path, tok)
    monkeypatch.setattr(
        prepare_dataset_tool.pq,
        "read_table",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("direct parquet path must not run for non-parquet")),
    )
    ctx = multiprocessing.get_context("fork")
    forked_called = ctx.Event()
    real_load = prepare_dataset_tool.load_input_dataset

    def _spy_load(a):
        forked_called.set()
        return real_load(a)

    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _spy_load)
    cfg = PreprocessingConfig(model_name_or_path="dummy", mode="text", max_length=64, pack_sequences=True, num_proc=2)
    out = tmp_path / f"out_{ext.lstrip('.')}"
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(data_path), output=str(out))
    prepare_dataset_tool.run_dataset_preparation(args, cfg)

    assert forked_called.is_set()
    assert load_preprocessed_metadata(str(out)) is not None
    assert len(load_from_disk(str(out))["train"]) > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
