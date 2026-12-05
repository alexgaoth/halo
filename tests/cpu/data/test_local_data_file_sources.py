"""A local path classified as a data file loads, the form the rejection-sampling scripts emit; a
``load_from_disk``-only route reads just ``save_to_disk`` directories."""

import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

import datasets.config
import datasets.load
import httpx
import pytest
import requests
from datasets import Dataset, DatasetDict, load_dataset
from datasets.exceptions import DatasetGenerationError

from halo.data.sources import loading
from halo.data.sources.loading import _LOCAL_FILE_READERS, load_dataset_from_source, load_datasets
from halo.data.sources.paths import DATA_FILE_BUILDERS, parse_dataset_source

ROWS = [
    {"prompt": "a", "label": 0, "score": 1.5},
    {"prompt": "b", "label": 1, "score": 2.5},
    {"prompt": "c", "label": 2, "score": 3.5},
]
EXTRA_ROWS = [{"prompt": "d", "label": 3, "score": 4.5}]
CAST_ERROR = "Couldn't cast array of type struct<role: string, content: string, thinking: string>"
DIRECT_READER_SUFFIXES = (".parquet", ".json", ".jsonl", ".csv")
ALL_SUFFIXES = (*DIRECT_READER_SUFFIXES, ".arrow")


def _write_data_file(path: Path, rows: list[dict], suffix: str) -> None:
    if suffix == ".json":
        path.write_text(json.dumps(rows))
    elif suffix == ".jsonl":
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    elif suffix == ".parquet":
        Dataset.from_list(rows).to_parquet(str(path))
    elif suffix == ".csv":
        Dataset.from_list(rows).to_csv(str(path))
    elif suffix == ".arrow":
        saved = path.parent / f".arrow-src-{path.stem}"
        Dataset.from_list(rows).save_to_disk(str(saved))
        path.write_bytes(next(saved.glob("*.arrow")).read_bytes())
    else:
        raise AssertionError(f"unexpected suffix {suffix!r}")


def _forbid_network_and_download_count(monkeypatch) -> None:
    def reject(*args, **kwargs):
        raise AssertionError(f"unexpected download-count or HTTP call: {args} {kwargs}")

    monkeypatch.setattr(datasets.load, "increase_load_count", reject)
    monkeypatch.setattr(httpx.Client, "send", reject)
    monkeypatch.setattr(httpx.Client, "request", reject)
    monkeypatch.setattr(requests.Session, "request", reject)


def test_local_file_readers_subset_data_file_builders():
    """The direct-reader map names only builders declared in ``DATA_FILE_BUILDERS``."""
    assert set(_LOCAL_FILE_READERS) <= set(DATA_FILE_BUILDERS.values())
    assert set(_LOCAL_FILE_READERS) == {"parquet", "json", "csv"}
    assert "arrow" in DATA_FILE_BUILDERS.values()


def test_jsonl_file_loads_the_rows_it_contains(tmp_path):
    path = tmp_path / "samples.jsonl"
    _write_data_file(path, ROWS, ".jsonl")

    assert parse_dataset_source(str(path))[0] == "local"
    loaded = load_dataset_from_source(str(path))

    assert isinstance(loaded, DatasetDict)
    train = loaded["train"]
    assert len(train) == len(ROWS), f"expected {len(ROWS)} rows, got {len(train)}"
    assert train["prompt"] == ["a", "b", "c"]


@pytest.mark.parametrize("suffix", ALL_SUFFIXES)
@pytest.mark.parametrize("use_glob", [False, True], ids=["single", "glob"])
def test_every_data_file_format_matches_load_dataset_and_caches_under_hf_cache(
    tmp_path, monkeypatch, suffix, use_glob
):
    """Direct local readers match ``load_dataset`` on rows, columns, features and cache location,
    and make no download-count or HTTP request (``.arrow`` stays on ``load_dataset``)."""
    cache_dir = tmp_path / "hf_cache"
    cache_dir.mkdir()
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache_dir))
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", str(cache_dir))

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    first = data_dir / f"part0{suffix}"
    _write_data_file(first, ROWS, suffix)
    if use_glob:
        _write_data_file(data_dir / f"part1{suffix}", EXTRA_ROWS, suffix)
    target = str(data_dir / f"*{suffix}") if use_glob else str(first)

    builder = DATA_FILE_BUILDERS[suffix]
    expected = load_dataset(builder, data_files=target, keep_in_memory=False)["train"]

    if suffix in DIRECT_READER_SUFFIXES:
        _forbid_network_and_download_count(monkeypatch)
    loaded = load_dataset_from_source(target)

    assert isinstance(loaded, DatasetDict)
    assert list(loaded.keys()) == ["train"]
    train = loaded["train"]
    assert train.to_list() == expected.to_list()
    assert train.column_names == expected.column_names
    assert train.features == expected.features

    cache_files = [Path(entry["filename"]).resolve() for entry in train.cache_files]
    assert cache_files, "expected memory-mapped Arrow cache files on disk"
    assert all(path.is_relative_to(cache_dir.resolve()) for path in cache_files), cache_files


def _fingerprints_in_fresh_process(paths: dict[str, str], cache_dir: Path) -> dict[str, str]:
    probe = (
        "import json; "
        "from halo.data.sources.loading import load_dataset_from_source; "
        f"paths = {paths!r}; "
        "fps = {s: load_dataset_from_source(p)['train']._fingerprint for s, p in paths.items()}; "
        "print('FP_JSON:' + json.dumps(fps))"
    )
    env = {**os.environ, "HF_DATASETS_CACHE": str(cache_dir)}
    output = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
    for line in reversed(output.splitlines()):
        if line.startswith("FP_JSON:"):
            return json.loads(line.removeprefix("FP_JSON:"))
    raise AssertionError(f"missing FP_JSON marker in output:\n{output}")


def test_local_data_file_fingerprint_is_deterministic_across_processes_and_tracks_edits(tmp_path):
    """Downstream map and split caches key on ``_fingerprint``; it must agree across fresh
    processes and change when the source file changes."""
    cache_dir = tmp_path / "hf_cache"
    cache_dir.mkdir()
    paths = {}
    for suffix in DIRECT_READER_SUFFIXES:
        path = tmp_path / f"samples{suffix}"
        _write_data_file(path, ROWS, suffix)
        paths[suffix] = str(path)

    first = _fingerprints_in_fresh_process(paths, cache_dir)
    second = _fingerprints_in_fresh_process(paths, cache_dir)
    assert first == second

    for suffix, path in paths.items():
        _write_data_file(Path(path), [*ROWS, *EXTRA_ROWS], suffix)
    after_edit = _fingerprints_in_fresh_process(paths, cache_dir)
    for suffix in DIRECT_READER_SUFFIXES:
        assert after_edit[suffix] != first[suffix], f"{suffix} fingerprint did not change after edit"


def test_saved_directory_still_loads_through_load_from_disk(tmp_path):
    """The file branch must not capture the directory form it shares a source type with."""
    directory = tmp_path / "saved"
    Dataset.from_list(ROWS).save_to_disk(str(directory))

    loaded = load_dataset_from_source(str(directory))
    assert len(loaded) == len(ROWS)


@pytest.mark.parametrize("suffix", ALL_SUFFIXES)
def test_a_missing_data_file_raises_a_named_error(tmp_path, suffix):
    """Fail loud and say which forms are legal: a silent empty dataset trains on nothing."""
    with pytest.raises(FileNotFoundError, match="save_to_disk"):
        load_dataset_from_source(str(tmp_path / f"absent{suffix}"))


def test_a_failed_data_file_load_shows_the_error_datasets_chained(tmp_path, monkeypatch):
    """``datasets`` raises ``DatasetGenerationError`` over the error that names the problem, here a message key first
    seen after the loader's first chunk; without it the traceback only says the generation failed."""

    def late_key_load(*args, **kwargs):
        try:
            raise TypeError(CAST_ERROR)
        except TypeError as cast:
            raise DatasetGenerationError("An error occurred while generating the dataset") from cast

    monkeypatch.setitem(loading._LOCAL_FILE_READERS, "json", late_key_load)
    path = tmp_path / "late-key.jsonl"
    path.write_text(json.dumps(ROWS[0]))

    with pytest.raises(DatasetGenerationError) as raised:
        load_datasets(str(path), None, None, conversation_field="prompt", template_columns={})
    assert CAST_ERROR in "".join(traceback.format_exception(raised.value))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
