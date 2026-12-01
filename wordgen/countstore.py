"""Compact count tables for the next-token model.

The model needs millions of counted (context -> token) cells.  A Python
dictionary of tuples would cost hundreds of megabytes for that many entries, so
the counts are packed into two integer arrays:

* every context is identified by a 44-bit hash of its token ids;
* every token has a 20-bit id;
* a cell is one 64-bit integer ``(context_hash << 20) | token_id``.

Cells are counted in dictionary chunks and merged into sorted arrays, which is
how an on-disk search index is built.  Lookups are binary searches, and the
per-context totals and type counts are precomputed in a second pair of arrays
so the interpolated probability needs two searches instead of a scan.

Nothing here is learned in the neural sense: these are integer occurrence
counts, exactly as before, stored more compactly so the same mechanism can hold
millions of them.
"""

from __future__ import annotations

from array import array
from bisect import bisect_left
from typing import Iterator, Sequence

TOKEN_BITS = 20
TOKEN_MASK = (1 << TOKEN_BITS) - 1
CONTEXT_MASK = (1 << (64 - TOKEN_BITS)) - 1

_MASK64 = (1 << 64) - 1
_SEED = 0x9E3779B97F4A7C15
_PRIME = 0x100000001B3
_LENGTH_MIX = 0xBF58476D1CE4E5B9


def fold_context(current: int, token: int, length: int) -> int:
    """Fold one older token into a context hash.

    ``length`` is the number of tokens in the context *after* the fold, and it
    is mixed in so contexts of different lengths cannot collide.
    """
    h = ((current ^ (token + _SEED)) * _PRIME) & _MASK64
    h ^= (length + 1) * _LENGTH_MIX & _MASK64
    return h & CONTEXT_MASK


EMPTY_CONTEXT = _SEED & CONTEXT_MASK


def context_hash(ids: Sequence[int]) -> int:
    """Hash a context, folding its tokens from last to first."""
    current = EMPTY_CONTEXT
    length = 0
    for value in reversed(ids):
        length += 1
        current = fold_context(current, value, length)
    return current


class CountStore:
    """Sorted, array-backed counts for ``(context, token)`` cells."""

    def __init__(self, chunk_size: int = 900_000) -> None:
        self.chunk_size = chunk_size
        self._pending: dict[int, int] = {}
        self._chunks: list[tuple[array, array]] = []
        self._keys = array("Q")
        self._values = array("I")
        self._ctx_keys = array("Q")
        self._ctx_totals = array("I")
        self._ctx_types = array("I")
        self.cells = 0
        self.contexts = 0
        self._finalized = False

    # ------------------------------------------------------------------
    # counting
    # ------------------------------------------------------------------

    @property
    def pending(self) -> dict[int, int]:
        """The current counting chunk (used by the fast counting loop)."""
        return self._pending

    def flush_if_full(self) -> None:
        if len(self._pending) >= self.chunk_size:
            self._flush()

    def add(self, ctx: int, token: int, amount: int = 1) -> None:
        if self._finalized:
            raise RuntimeError("counts are finalised; add to the session overlay instead")
        key = (ctx << TOKEN_BITS) | token
        self._pending[key] = self._pending.get(key, 0) + amount
        if len(self._pending) >= self.chunk_size:
            self._flush()

    def _flush(self) -> None:
        if not self._pending:
            return
        items = sorted(self._pending.items())
        keys = array("Q", (key for key, _ in items))
        values = array("I", (value for _, value in items))
        self._chunks.append((keys, values))
        self._pending.clear()

    def finalize(self) -> None:
        self._flush()
        chunks = self._chunks
        while len(chunks) > 1:
            merged: list[tuple[array, array]] = []
            for index in range(0, len(chunks), 2):
                if index + 1 < len(chunks):
                    merged.append(_merge(chunks[index], chunks[index + 1]))
                else:
                    merged.append(chunks[index])
            chunks = merged
        if chunks:
            self._keys, self._values = chunks[0]
        self._chunks = []
        self._build_aggregates()
        self._finalized = True

    def _build_aggregates(self) -> None:
        keys = self._keys
        values = self._values
        ctx_keys = array("Q")
        totals = array("I")
        types = array("I")
        index = 0
        size = len(keys)
        append_key = ctx_keys.append
        append_total = totals.append
        append_type = types.append
        while index < size:
            ctx = keys[index] >> TOKEN_BITS
            total = 0
            count = 0
            while index < size and (keys[index] >> TOKEN_BITS) == ctx:
                total += values[index]
                count += 1
                index += 1
            append_key(ctx)
            append_total(total)
            append_type(count)
        self._ctx_keys = ctx_keys
        self._ctx_totals = totals
        self._ctx_types = types
        self.cells = size
        self.contexts = len(ctx_keys)

    # ------------------------------------------------------------------
    # lookup
    # ------------------------------------------------------------------

    def count(self, ctx: int, token: int) -> int:
        key = (ctx << TOKEN_BITS) | token
        index = bisect_left(self._keys, key)
        if index < len(self._keys) and self._keys[index] == key:
            return self._values[index]
        return 0

    def context(self, ctx: int) -> tuple[int, int]:
        index = bisect_left(self._ctx_keys, ctx)
        if index < len(self._ctx_keys) and self._ctx_keys[index] == ctx:
            return self._ctx_totals[index], self._ctx_types[index]
        return 0, 0

    def continuations(self, ctx: int) -> Iterator[tuple[int, int]]:
        start = ctx << TOKEN_BITS
        low = bisect_left(self._keys, start)
        high = bisect_left(self._keys, (ctx + 1) << TOKEN_BITS)
        for index in range(low, high):
            yield self._keys[index] & TOKEN_MASK, self._values[index]

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------

    def to_payload(self) -> dict:
        return {
            "keys": self._keys,
            "values": self._values,
            "ctx_keys": self._ctx_keys,
            "ctx_totals": self._ctx_totals,
            "ctx_types": self._ctx_types,
            "cells": self.cells,
            "contexts": self.contexts,
        }

    @classmethod
    def from_payload(cls, payload: dict) -> "CountStore":
        store = cls()
        store._keys = payload["keys"]
        store._values = payload["values"]
        store._ctx_keys = payload["ctx_keys"]
        store._ctx_totals = payload["ctx_totals"]
        store._ctx_types = payload["ctx_types"]
        store.cells = int(payload["cells"])
        store.contexts = int(payload["contexts"])
        store._finalized = True
        return store


def _merge(left: tuple[array, array], right: tuple[array, array]) -> tuple[array, array]:
    """Merge two key-sorted count arrays, summing duplicate keys."""
    left_keys, left_values = left
    right_keys, right_values = right
    keys = array("Q")
    values = array("I")
    append_key = keys.append
    append_value = values.append
    i = j = 0
    left_size = len(left_keys)
    right_size = len(right_keys)
    while i < left_size and j < right_size:
        left_key = left_keys[i]
        right_key = right_keys[j]
        if left_key < right_key:
            append_key(left_key)
            append_value(left_values[i])
            i += 1
        elif right_key < left_key:
            append_key(right_key)
            append_value(right_values[j])
            j += 1
        else:
            append_key(left_key)
            append_value(left_values[i] + right_values[j])
            i += 1
            j += 1
    while i < left_size:
        append_key(left_keys[i])
        append_value(left_values[i])
        i += 1
    while j < right_size:
        append_key(right_keys[j])
        append_value(right_values[j])
        j += 1
    return keys, values
