"""The offline preparation tool's run around the bake, behind ``scripts/before_training/prepare_dataset.py``:
arguments, input, staging and the publish to a local path, S3 or the Hub."""

import contextlib
import hashlib
import logging
import multiprocessing
import os
import shutil
import sys
import threading
from dataclasses import dataclass, field
from multiprocessing.connection import Connection

import pyarrow as pa
import pyarrow.parquet as pq
from accelerate import PartialState
from datasets import Dataset, DatasetDict, disable_progress_bar
from datasets.arrow_writer import ArrowWriter
from datasets.table import InMemoryTable
from filelock import FileLock, Timeout
from huggingface_hub import HfApi, upload_folder
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
from transformers import AutoConfig, AutoProcessor, AutoTokenizer, PreTrainedTokenizer

from halo.checkpoint.atomic import DISPLACED_SUFFIX, clear_staging_path
from halo.data.bpe.encoder import resolve_cached_encoder_key, warm_native_bpe_build
from halo.data.bpe.lazy_tokenizer import find_lazy_tokenizer
from halo.data.bpe.parquet import load_native_parquet_table
from halo.data.collators.collator_rules import reject_unpackable_family
from halo.data.conversation import TEMPLATE_COLUMN_KNOBS
from halo.data.pipeline.coordinated_map import (
    FUSED_PACK_STRATEGIES,
    dataset_num_proc_override,
    ensure_cache_dir,
    scratch_dataset_maps,
    supports_native_fused_text_pack,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset, reject_unconsumed_image_columns
from halo.data.render_columns import reject_missing_render_column
from halo.data.sources.loading import load_dataset_from_source, split_train_test
from halo.data.sources.paths import (
    EVAL_SPLIT_NAMES,
    METADATA_FILE,
    data_file_builder,
    parse_dataset_destination,
    parse_dataset_source,
    parse_s3_uri,
)
from halo.data.sources.s3_client import S3Client
from halo.data.tokenizer_memo import tokenizer_length, tokenizer_memo_scope
from halo.data.vlm_render import apply_image_pixel_bounds
from halo.hardware import available_cpu_count
from halo.model_loading.tokenizer_setup import adopt_tokenizer_chat_template, resolve_tokenizer, set_run_chat_template

logger = logging.getLogger(__name__)

# CPUs the bake's default worker count leaves to the tool's own process and the host.
_BAKE_RESERVED_CPUS = 2

# Set in forked _send_input_dataset children so an InMemoryTable never crosses the pipe.
_prefer_disk_backed_load: bool = False


@dataclass
class PrepareDatasetArguments:
    """The tool's own flags; the bake's are :class:`PreprocessingConfig`'s."""

    input: str = field(metadata={"help": "Input dataset: an S3 URI, a Hub ID or a local path."})
    output: str = field(metadata={"help": "Destination: an S3 URI, hf://org/name or a local path."})
    test_size: float | None = field(
        default=None, metadata={"help": "Fraction of a single-split input held out as the test split."}
    )
    private: bool = field(default=False, metadata={"help": "Make a Hub dataset private."})
    overwrite: bool = field(default=False, metadata={"help": "Replace an existing output."})
    dry_run: bool = field(default=False, metadata={"help": "Show what would be done without processing."})
    verbose: bool = field(default=False, metadata={"help": "Log at DEBUG."})
    allow_cross_document_linear_attention: bool = field(
        default=False,
        metadata={
            "help": "Bake --pack_sequences rows for a model whose linear-attention layers or other sequence mixers "
            "receive no document boundary. Training them takes the same opt-in; off, the bake is refused as training "
            "would refuse its rows."
        },
    )


def bake_num_proc() -> int:
    """``HALO_DATASET_NUM_PROC``, else every CPU but :data:`_BAKE_RESERVED_CPUS`: the tool runs alone on its host, so
    the training default's share and cap would idle most of a large one."""
    override = dataset_num_proc_override()
    return override if override is not None else max(1, available_cpu_count() - _BAKE_RESERVED_CPUS)


def apply_tokenizer_overrides(tokenizer, config: PreprocessingConfig) -> None:
    """Apply recorded pad/eos/bos/chat-template overrides, then guarantee a pad token; both load paths share it."""
    if config.pad_token:
        tokenizer.pad_token = config.pad_token
    if config.eos_token:
        tokenizer.eos_token = config.eos_token
    if config.bos_token:
        tokenizer.bos_token = config.bos_token
    if config.chat_template:
        set_run_chat_template(tokenizer, config.chat_template)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


def load_tokenizer(config: PreprocessingConfig) -> PreTrainedTokenizer:
    logger.info(f"Loading tokenizer from {config.model_name_or_path}")

    def _load_hf() -> PreTrainedTokenizer:
        loaded = AutoTokenizer.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)
        apply_tokenizer_overrides(loaded, config)
        return loaded

    tokenizer = None
    if (
        config.mode == "text"
        and not config.is_vlm
        and not config.train_on_completions_only
        and config.tokenizer_backend != "gigatoken"
    ):
        tokenizer = find_lazy_tokenizer(
            config.model_name_or_path,
            eos_token=config.eos_token,
            pad_token=config.pad_token,
            bos_token=config.bos_token,
            chat_template=config.chat_template,
            trust_remote_code=config.trust_remote_code,
            hf_loader=_load_hf,
        )
    if tokenizer is None:
        tokenizer = _load_hf()

    logger.info(f"Tokenizer vocab size: {tokenizer_length(tokenizer)}")
    logger.info(f"Pad token: {tokenizer.pad_token}")
    logger.info(f"EOS token: {tokenizer.eos_token}")

    return tokenizer


def load_vlm_processor(config: PreprocessingConfig):
    logger.info(f"Loading VLM processor from {config.model_name_or_path}")
    processor = AutoProcessor.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)
    apply_image_pixel_bounds(processor, config.min_pixels, config.max_pixels)
    tokenizer = resolve_tokenizer(processor)
    apply_tokenizer_overrides(tokenizer, config)
    adopt_tokenizer_chat_template(processor)

    logger.info(f"VLM processor type: {type(processor).__name__}")
    logger.info(f"Tokenizer vocab size: {tokenizer_length(tokenizer)}")

    return processor


def _find_native_parquet_path(args: PrepareDatasetArguments) -> str | None:
    if _prefer_disk_backed_load or args.test_size is not None:
        return None
    source_type, _bucket, key = parse_dataset_source(args.input)
    if source_type != "local" or data_file_builder(key) != "parquet" or not os.path.isfile(key):
        return None
    return key


def load_input_dataset(args: PrepareDatasetArguments) -> DatasetDict:
    """A DatasetDict with a ``train`` split, its test split cut by ``test_size`` when set."""
    logger.info(f"Loading dataset from {args.input}")

    native_path = _find_native_parquet_path(args)
    if native_path is not None:
        table = load_native_parquet_table(native_path)
        if table is not None:
            stat = os.stat(native_path)
            fingerprint = hashlib.md5(
                f"{os.path.abspath(native_path)}:{stat.st_size}:{stat.st_mtime_ns}".encode()
            ).hexdigest()[:16]
            logger.info(f"Loading dataset from local file: {native_path}")
            logger.info("No test split, using entire dataset as train")
            dataset = DatasetDict({"train": Dataset(InMemoryTable(table), fingerprint=fingerprint)})
            for split, ds in dataset.items():
                logger.info(f"  {split}: {len(ds)} examples")
                if ds.column_names:
                    logger.info(f"    columns: {ds.column_names}")
            return dataset

    dataset = load_dataset_from_source(args.input)

    if isinstance(dataset, Dataset):
        if args.test_size:
            logger.info(f"Creating train/test split with test_size={args.test_size}")
            dataset = split_train_test(dataset, args.test_size)
        else:
            logger.info("No test split, using entire dataset as train")
            dataset = DatasetDict({"train": dataset})
    elif "train" not in dataset:
        # Only train and test are baked, so a split set without train would publish an artifact holding no rows.
        raise ValueError(
            f"{args.input} has no 'train' split ({sorted(dataset)}). Point --input at the split to "
            "prepare: an '@<split>' suffix on a Hub ID, or the split's own directory of a saved DatasetDict."
        )
    elif args.test_size:
        # The most common input form loads as a DatasetDict; splitting only a bare Dataset would drop --test_size.
        held_out = [name for name in EVAL_SPLIT_NAMES if name in dataset]
        if held_out:
            raise ValueError(
                f"--test_size was given but {args.input} already carries an eval split ({held_out}). "
                "Drop the flag, or point --input at the train split alone."
            )
        logger.info(f"Creating train/test split with test_size={args.test_size}")
        dataset = DatasetDict({**dataset, **split_train_test(dataset["train"], args.test_size)})

    for split, ds in dataset.items():
        logger.info(f"  {split}: {len(ds)} examples")
        if ds.column_names:
            logger.info(f"    columns: {ds.column_names}")

    return dataset


def require_declared_columns(dataset: DatasetDict, config: PreprocessingConfig, source: str) -> None:
    """Refuse a column knob naming no column of the baked splits, before a map worker dies on a bare ``KeyError`` or an
    optional column is silently left out."""
    rendered = "text_field" if config.mode == "text" else "conversation_field"
    for knob in (rendered, *TEMPLATE_COLUMN_KNOBS, "images_field"):
        column = getattr(config, knob)
        if column:
            reject_missing_render_column(dataset, source, knob, column)


def save_to_s3(output_dir: str, s3_uri: str, overwrite: bool = False):
    logger.info(f"Uploading to S3: {s3_uri}")
    bucket, key = parse_s3_uri(s3_uri)
    S3Client(bucket=bucket).push_folder(output_dir, key, subfolder=None, overwrite=overwrite, show_progress=True)
    logger.info(f"Uploaded to {s3_uri}")


def stage_local_output(dest: str, overwrite: bool = False) -> str:
    """The sibling of ``dest`` a local output bakes into, on its filesystem so the publish is a rename. An existing
    ``dest`` without ``overwrite`` raises here, before the bake."""
    if os.path.exists(dest) and not overwrite:
        raise FileExistsError(f"Output path already exists: {dest}. Use --overwrite to replace.")
    return clear_staging_path(dest)


def stage_remote_output(output_type: str, output_key: str, scratch: str, args: PrepareDatasetArguments) -> str:
    """The directory an S3 or Hub output bakes into, beside ``scratch``. The destination is probed first, so an existing
    one without ``--overwrite``, and on S3 a missing bucket or credentials that may not read it, raise before the bake;
    credentials that may read but not write fail at the upload."""
    if output_type == "s3":
        bucket, key = parse_s3_uri(args.output)
        exists = S3Client(bucket=bucket).exists(key)
    else:
        exists = HfApi().repo_exists(output_key, repo_type="dataset")
    if exists and not args.overwrite:
        raise FileExistsError(f"Dataset already exists at {args.output}. Use --overwrite to replace.")
    return clear_staging_path(scratch)


def publish_local_output(staged: str, dest: str) -> None:
    """Swap the baked ``staged`` tree in as ``dest`` whole: removing the old one first, a run dying mid-write would
    leave a partial tree whose ``metadata.json`` still reads as preprocessed."""
    previous = clear_staging_path(dest, DISPLACED_SUFFIX)
    rotated = os.path.exists(dest)
    if rotated:
        os.rename(dest, previous)
    try:
        os.rename(staged, dest)
    except OSError:
        # Never leave the destination missing while the old dataset sits under a scratch name.
        if rotated:
            os.rename(previous, dest)
        raise
    shutil.rmtree(previous, ignore_errors=True)
    logger.info(f"Saved to {dest}")


def save_to_hf_hub(output_dir: str, repo_id: str, private: bool = False):
    """Upload the staged dataset to the Hub, ``metadata.json`` (the completion marker) cleared first and uploaded
    last, so an interrupted upload reads as raw rather than as a truncated preprocessed dataset. The old bake's files
    the new one lacks go with the upload."""
    logger.info(f"Uploading to HuggingFace Hub: {repo_id}")

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)

    with contextlib.suppress(EntryNotFoundError, RepositoryNotFoundError):
        api.delete_file(METADATA_FILE, repo_id=repo_id, repo_type="dataset")

    upload_folder(
        folder_path=output_dir,
        repo_id=repo_id,
        repo_type="dataset",
        ignore_patterns=[METADATA_FILE],
        # A sharded bake replaced by an unsharded one would otherwise keep its shard index, which the loader reads
        # first. The dataset card stays.
        delete_patterns=["dataset_dict.json", "train/*", "test/*"],
    )
    api.upload_file(
        path_or_fileobj=os.path.join(output_dir, METADATA_FILE),
        path_in_repo=METADATA_FILE,
        repo_id=repo_id,
        repo_type="dataset",
    )
    logger.info(f"Uploaded to https://huggingface.co/datasets/{repo_id}")


def publish_remote_output(staged: str, output_type: str, output_key: str, args: PrepareDatasetArguments) -> None:
    """Upload ``staged`` and remove it. A failed upload keeps it and names it: only the upload is left to redo."""
    try:
        if output_type == "s3":
            save_to_s3(staged, args.output, args.overwrite)
        else:
            save_to_hf_hub(staged, output_key, args.private)
    except Exception as e:
        finish = (
            f" `python scripts/before_training/s3.py push {staged} {args.output} --overwrite` finishes the publish."
            if output_type == "s3"
            else ""
        )
        raise RuntimeError(
            f"Publishing the bake to {args.output} failed ({type(e).__name__}: {e}). The baked dataset is kept at "
            f"{staged} until the next run to this output.{finish}"
        ) from e
    shutil.rmtree(staged)


def bake_scratch_path(destination: str) -> str:
    """The directory a bake holds intermediate maps in, named after the destination so a rerun reaps a killed one's."""
    return os.path.join(ensure_cache_dir(), f"prepare-dataset-{hashlib.md5(destination.encode()).hexdigest()}")


def bake(
    dataset: DatasetDict, tokenizer_or_processor, config: PreprocessingConfig, output_dir: str, scratch: str
) -> None:
    """Every intermediate map writes ``scratch``, cleared of a killed bake's first and removed afterwards, since no
    later run re-reads them."""
    logger.info(f"Processing dataset into {output_dir}")
    shutil.rmtree(scratch, ignore_errors=True)
    with scratch_dataset_maps(scratch):
        metadata = preprocess_dataset(
            dataset=dataset, tokenizer_or_processor=tokenizer_or_processor, config=config, output_dir=output_dir
        )["metadata"]

    logger.info("=" * 60)
    logger.info("Preprocessing Complete")
    logger.info("=" * 60)
    logger.info(f"Train examples: {metadata.total_train_examples}")
    logger.info(f"Test examples: {metadata.total_test_examples}")
    logger.info(f"Num shards: {metadata.num_shards}")
    if config.is_vlm:
        logger.info(f"VLM mode: {metadata.is_vlm}")
        logger.info(f"Has pixel_values: {metadata.has_pixel_values}")
    else:
        logger.info(f"Packed: {metadata.packed}")
    logger.info("=" * 60)


def _send_input_dataset(args: PrepareDatasetArguments, recv_conn: Connection, send_conn: Connection) -> None:
    """Forked child: send ``load_input_dataset(args)``, or the exception it raised, to the parent."""
    global _prefer_disk_backed_load
    recv_conn.close()
    # The child's progress bars would run into the parent's log lines on the shared stderr.
    disable_progress_bar()
    # Keep forked-child loads disk-backed so an InMemoryTable never crosses the multiprocessing pipe.
    _prefer_disk_backed_load = True
    try:
        result = load_input_dataset(args)
    except Exception as exc:
        result = exc
    finally:
        _prefer_disk_backed_load = False
    with contextlib.suppress(BrokenPipeError):
        send_conn.send(result)


def _find_direct_parquet_path(args: PrepareDatasetArguments, config: PreprocessingConfig) -> str | None:
    """Local ``.parquet`` path eligible for direct PyArrow read overlapped with tokenizer setup, else ``None``."""
    if not (
        not config.is_vlm
        and config.mode == "text"
        and config.pack_sequences
        and config.append_eos
        and config.packing_strategy in FUSED_PACK_STRATEGIES
        and config.tokenizer_backend != "gigatoken"
        and args.test_size is None
    ):
        return None
    source_type, _bucket, key = parse_dataset_source(args.input)
    if source_type != "local" or data_file_builder(key) != "parquet" or not os.path.isfile(key):
        return None
    return key


def _load_parquet_and_tokenizer(
    args: PrepareDatasetArguments,
    config: PreprocessingConfig,
    local_path: str,
    *,
    use_native_bpe: bool,
    input_scratch: str,
) -> tuple[DatasetDict, object]:
    """Read a local Parquet file on a worker thread overlapped with tokenizer and native-BPE setup. Native-BPE runs
    stay in memory; unsupported tokenizers spill once to a single Arrow file so the forked fused path can mmap it."""
    logger.info(f"Loading dataset from {args.input}")
    logger.info(f"Loading dataset from local file: {local_path}")
    # Check full Parquet schema before column projection so unconsumed image columns and missing fields fail loud.
    schema = pq.ParquetFile(local_path).schema_arrow
    schema_ds = DatasetDict({"train": Dataset(InMemoryTable(schema.empty_table()), fingerprint="schema")})
    reject_unconsumed_image_columns(schema_ds, config)
    require_declared_columns(schema_ds, config, args.input)

    projected = list(
        dict.fromkeys(
            column
            for knob in ("text_field", *TEMPLATE_COLUMN_KNOBS, "images_field")
            if (column := getattr(config, knob))
        )
    )
    reader_out: list[pa.Table | BaseException] = []

    def _read_parquet() -> None:
        try:
            reader_out.append(pq.read_table(local_path, columns=projected))
        except BaseException as exc:
            reader_out.append(exc)

    reader = threading.Thread(target=_read_parquet, name="halo-parquet-reader")
    reader.start()
    try:
        tokenizer = load_tokenizer(config)
        encoder_key = resolve_cached_encoder_key(tokenizer) if use_native_bpe else None
    finally:
        reader.join()
    if isinstance(reader_out[0], BaseException):
        raise reader_out[0]
    table = reader_out[0]

    stat = os.stat(local_path)
    fingerprint = hashlib.md5(
        f"{os.path.abspath(local_path)}:{stat.st_size}:{stat.st_mtime_ns}:{projected}".encode()
    ).hexdigest()[:16]
    train_ds = Dataset(InMemoryTable(table), fingerprint=fingerprint)
    if not (
        encoder_key is not None
        and tokenizer.eos_token_id is not None
        and supports_native_fused_text_pack(train_ds, config.text_field, config.packing_strategy)
    ):
        shutil.rmtree(input_scratch, ignore_errors=True)
        os.makedirs(input_scratch, exist_ok=True)
        arrow_path = os.path.join(input_scratch, "train.arrow")
        with ArrowWriter(path=arrow_path) as writer:
            writer.write_table(table)
        train_ds = Dataset.from_file(arrow_path)

    logger.info("No test split, using entire dataset as train")
    dataset = DatasetDict({"train": train_ds})
    for split, ds in dataset.items():
        logger.info(f"  {split}: {len(ds)} examples")
        if ds.column_names:
            logger.info(f"    columns: {ds.column_names}")
    return dataset, tokenizer


def _load_input_and_tokenizer(
    args: PrepareDatasetArguments,
    config: PreprocessingConfig,
    *,
    use_native_bpe: bool,
    input_scratch: str,
) -> tuple[DatasetDict, object]:
    """The input dataset and the tokenizer or processor. Eligible local Parquet bakes read directly into Arrow on a
    thread (PyArrow releases the GIL); every other input loads in a forked child and crosses the pipe as mmap paths."""
    local_parquet = _find_direct_parquet_path(args, config)
    if local_parquet is not None:
        return _load_parquet_and_tokenizer(
            args, config, local_parquet, use_native_bpe=use_native_bpe, input_scratch=input_scratch
        )

    ctx = multiprocessing.get_context("fork")
    recv_conn, send_conn = ctx.Pipe(duplex=False)
    child = ctx.Process(target=_send_input_dataset, args=(args, recv_conn, send_conn))
    child.start()
    send_conn.close()
    try:
        tokenizer_or_processor = load_vlm_processor(config) if config.is_vlm else load_tokenizer(config)
        if use_native_bpe:
            resolve_cached_encoder_key(tokenizer_or_processor)
        try:
            dataset = recv_conn.recv()
        except EOFError as exc:
            child.join()
            raise RuntimeError(
                f"The input dataset loader process exited with code {child.exitcode} before sending the dataset; "
                "its traceback is in the log above."
            ) from exc
    finally:
        recv_conn.close()
        child.join()
    if isinstance(dataset, Exception):
        raise dataset
    return dataset, tokenizer_or_processor


def run_dataset_preparation(args: PrepareDatasetArguments, config: PreprocessingConfig) -> None:
    """Refused under a multi-process launch and while another run bakes the same output; a dry run stops after the
    summary. The destination is checked before the input loads; a local output is baked beside it and swapped in."""
    state = PartialState()
    if state.num_processes > 1:
        # The publish does not coordinate: every rank would push one artifact to one S3 key, directory or Hub repo.
        sys.exit(
            f"prepare_dataset.py is a single-process tool but was launched with {state.num_processes} "
            "processes. Launch it with plain python, not torchrun/accelerate."
        )

    # Output-side classification: a bare "org/name" stays local; only an explicit hf:// uploads.
    output_type, output_bucket, output_key = parse_dataset_destination(args.output)

    if args.allow_cross_document_linear_attention and not config.pack_sequences:
        raise ValueError("--allow_cross_document_linear_attention needs --pack_sequences: only packed rows cross.")
    if config.pack_sequences:
        hf_config = AutoConfig.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)
        reject_unpackable_family(
            hf_config,
            allow_cross_document_linear_attention=args.allow_cross_document_linear_attention,
            flag="--pack_sequences",
        )

    logger.info("=" * 60)
    logger.info(f"Dataset Preprocessing ({'VLM' if config.is_vlm else 'Text SFT'})")
    logger.info("=" * 60)
    logger.info(f"Input: {args.input}")
    logger.info(f"Output: {args.output} (type: {output_type})")
    logger.info(f"Model: {config.model_name_or_path}")
    logger.info(f"Max length: {config.max_length}")
    if not config.is_vlm:
        logger.info(f"Pack sequences: {config.pack_sequences}")
    logger.info(f"Num shards: {config.num_shards}")
    logger.info("=" * 60)

    if args.dry_run:
        logger.info("DRY RUN - no changes will be made")
        return

    # The parsed key, not args.output: the parser strips a file:// prefix and an S3 key's trailing slashes, so every
    # spelling of one output takes one lock.
    if output_type == "local":
        destination = os.path.abspath(output_key)
    elif output_type == "s3":
        destination = f"s3://{output_bucket}/{output_key}"
    else:
        destination = args.output
    scratch = bake_scratch_path(destination)
    try:
        held = FileLock(f"{scratch}.lock").acquire(timeout=0)
    except Timeout:
        sys.exit(
            f"Another prepare_dataset.py is baking {args.output}: two bakes of one output remove each other's scratch "
            "and staged output. Wait for it to finish, or bake to another --output."
        )
    with held:
        if output_type == "local":
            staged = stage_local_output(destination, args.overwrite)
        else:
            staged = stage_remote_output(output_type, output_key, scratch, args)
        use_native_bpe = not config.is_vlm and config.mode == "text" and config.tokenizer_backend != "gigatoken"
        input_scratch = f"{scratch}-input"
        try:
            with (
                warm_native_bpe_build() if use_native_bpe else contextlib.nullcontext(),
                tokenizer_memo_scope(),
            ):
                dataset, tokenizer_or_processor = _load_input_and_tokenizer(
                    args, config, use_native_bpe=use_native_bpe, input_scratch=input_scratch
                )
                require_declared_columns(dataset, config, args.input)
                try:
                    bake(dataset, tokenizer_or_processor, config, staged, scratch)
                    if output_type == "local":
                        publish_local_output(staged, destination)
                except BaseException:
                    shutil.rmtree(staged, ignore_errors=True)
                    raise
        finally:
            shutil.rmtree(input_scratch, ignore_errors=True)
        if output_type != "local":
            publish_remote_output(staged, output_type, output_key, args)

    logger.info("Done!")
