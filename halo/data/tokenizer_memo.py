"""Bake-scoped memo for expensive tokenizer reads (``backend.to_str()``, its UTF-8/sha256, and ``len(tokenizer)``)."""

import contextlib
import hashlib
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from typing import Any

_active_memo: ContextVar[dict[tuple[str, int], tuple[Any, Any]] | None] = ContextVar(
    "_active_tokenizer_memo", default=None
)


def _memoized(kind: str, obj: Any, read: Callable[[Any], Any]) -> Any:
    memo = _active_memo.get()
    if memo is None:
        return read(obj)
    key = (kind, id(obj))
    if key in memo:
        return memo[key][1]
    value = read(obj)
    # Keep a strong reference to ``obj`` while the scope is open so its ``id`` cannot be reused.
    memo[key] = (obj, value)
    return value


@contextlib.contextmanager
def tokenizer_memo_scope() -> Iterator[None]:
    """Reuse ``backend.to_str()``, its UTF-8/sha256, and ``len(tokenizer)`` per object within a block; nested scopes
    reuse the active memo."""
    if _active_memo.get() is not None:
        yield
        return
    token = _active_memo.set({})
    try:
        yield
    finally:
        _active_memo.reset(token)


def tokenizer_backend_str(backend: Any) -> str:
    return _memoized("to_str", backend, lambda b: b.to_str())


def _read_backend_utf8_and_sha256(backend: Any) -> tuple[bytes, str]:
    raw = tokenizer_backend_str(backend).encode("utf-8")
    return raw, hashlib.sha256(raw).hexdigest()


def tokenizer_backend_utf8_and_sha256(backend: Any) -> tuple[bytes, str]:
    """Return ``(utf8_bytes, sha256_hexdigest)`` of ``backend.to_str()``, memoized per scope."""
    return _memoized("utf8_sha256", backend, _read_backend_utf8_and_sha256)


def tokenizer_length(tokenizer: Any) -> int:
    return _memoized("len", tokenizer, len)
