"""Bake-scoped memo for expensive tokenizer reads (``backend.to_str()`` and ``len(tokenizer)``)."""

import contextlib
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
    """Reuse ``backend.to_str()`` and ``len(tokenizer)`` per object within a block where tokenizers are immutable."""
    token = _active_memo.set({})
    try:
        yield
    finally:
        _active_memo.reset(token)


def tokenizer_backend_str(backend: Any) -> str:
    return _memoized("to_str", backend, lambda b: b.to_str())


def tokenizer_length(tokenizer: Any) -> int:
    return _memoized("len", tokenizer, len)
