"""Statistical next-token prediction: counts, not weights.

Genesis predicts the next token with an interpolated n-gram model estimated
from text the project already owns:

* the concept definitions in ``genesis-knowledge.jsonl``;
* the prose and examples in ``how-sentences-are-formed``;
* a corpus generated from the engine's own grammar (see ``wordgen/bootstrap.py``);
* everything said in the current session (observed incrementally).

The estimate is explicit.  For a context ``c`` and a candidate token ``w``::

    P(w | c) = max(count(c, w) - d, 0) / count(c)
               + (d * types(c) / count(c)) * P(w | c without its first token)

The recursion ends at a smoothed unigram estimate.  Absolute discounting
reserves probability mass for continuations that were never counted, and the
recursion lets a longer context dominate whenever it has evidence.  Every
prediction can therefore be explained by pointing at the counted contexts that
produced it: there is no gradient descent, no training loop, no hidden state,
no external model and no neural network anywhere in this module.

The honest limits are stated in the project documentation: a few thousand
counted tokens can rank plausible continuations and imitate the register of
the project's own writing, but counting cannot reason about facts, and long
free-form continuations eventually drift.
"""

from __future__ import annotations

import hashlib
import math
import pickle
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .countstore import (
    CONTEXT_MASK,
    EMPTY_CONTEXT,
    TOKEN_BITS,
    CountStore,
    _LENGTH_MIX,
    _MASK64,
    _PRIME,
    _SEED,
    context_hash,
    fold_context,
)
from .tokeniser import split_sentences

BOS = "<s>"
EOS = "</s>"
UNK = "<unk>"
TERMINALS = {".", "!", "?"}
PUNCTUATION = {".", ",", "!", "?", ";", ":"}

_WORD_PATTERN = r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:['’\-][A-Za-zÀ-ÖØ-öø-ÿ]+)*|\d+(?:[.,]\d+)*"
_TOKEN_RE = re.compile(rf"{_WORD_PATTERN}|[.,!?;:]", re.UNICODE)

_ORDINAL_NAMES = {0: "unigram", 1: "bigram", 2: "trigram"}


def tokenise_for_prediction(text: str) -> list[str]:
    """Split text into the tokens the predictor counts.

    Words are case-folded, numbers are kept whole, and sentence punctuation is
    a token of its own so that the model can learn where sentences end.
    """
    return [match.group(0).casefold() for match in _TOKEN_RE.finditer(text or "")]


def detokenise(tokens: Sequence[str]) -> str:
    """Join predictor tokens back into ordinary written English."""
    parts: list[str] = []
    for token in tokens:
        if not parts:
            parts.append(token)
        elif token in PUNCTUATION:
            parts[-1] = parts[-1] + token
        else:
            parts.append(token)
    return " ".join(parts)


def capitalise(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


@dataclass
class Prediction:
    """One candidate for the next token, with the evidence used."""

    token: str
    probability: float
    order: int = 0
    context: tuple[str, ...] = ()

    @property
    def source(self) -> str:
        if self.order in _ORDINAL_NAMES:
            return _ORDINAL_NAMES[self.order]
        return f"{self.order + 1}-gram"

    @property
    def is_end(self) -> bool:
        return self.token == EOS

    def to_dict(self) -> dict[str, Any]:
        return {
            "token": self.token,
            "probability": round(self.probability, 6),
            "source": self.source,
            "context_length": self.order,
        }


@dataclass
class Generation:
    """A token-by-token continuation and the decisions behind it."""

    text: str
    tokens: list[str]
    seed: str = ""
    steps: list[Prediction] = field(default_factory=list)
    stopped: str = "max_tokens"

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "seed": self.seed,
            "tokens": list(self.tokens),
            "stopped": self.stopped,
            "steps": [step.to_dict() for step in self.steps],
        }


@dataclass
class PredictionReport:
    """What the predictor reported for one turn of the engine."""

    context: list[str] = field(default_factory=list)
    candidates: list[Prediction] = field(default_factory=list)
    response_score: float = 0.0
    model: dict[str, Any] = field(default_factory=dict)
    policy_variant: dict[str, Any] = field(default_factory=dict)
    generation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "context": list(self.context),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "response_score": round(self.response_score, 4),
            "model": dict(self.model),
            "policy_variant": dict(self.policy_variant),
            "generation": dict(self.generation),
        }


class TokenPredictor:
    """An interpolated, absolute-discounting n-gram next-token predictor."""

    FORMAT = 2

    def __init__(self, order: int = 5, discount: float = 0.9, unk_alpha: float = 0.05) -> None:
        if order < 2:
            raise ValueError("an n-gram predictor needs an order of at least 2")
        if not 0.0 < discount < 1.0:
            raise ValueError("the discount must be between 0 and 1")
        self.order = int(order)
        self.discount = float(discount)
        self.unk_alpha = float(unk_alpha)
        self._tokens: list[str] = []
        self._vocab: dict[str, int] = {}
        self._unk = self._intern(UNK)
        self._bos = self._intern(BOS)
        self._eos = self._intern(EOS)
        self._store = CountStore()
        # Session observations are small and arrive after the main table is
        # built, so they are kept as a nested overlay and counted on top.
        self._session: dict[int, dict[int, int]] = {}
        self._unigram: dict[int, int] = {}
        self._token_total = 0
        self._sentences = 0
        self._session_tokens = 0
        self._session_sentences = 0
        self._empty = EMPTY_CONTEXT
        self._frequent: list[str] | None = None
        self.build_seconds = 0.0
        self.cache_hit = False

    # ------------------------------------------------------------------
    # vocabulary
    # ------------------------------------------------------------------

    def _intern(self, token: str) -> int:
        known = self._vocab.get(token)
        if known is not None:
            return known
        identifier = len(self._tokens)
        self._vocab[token] = identifier
        self._tokens.append(token)
        return identifier

    def _id(self, token: str) -> int:
        return self._vocab.get(token, self._unk)

    def _token(self, identifier: int) -> str:
        return self._tokens[identifier]

    @property
    def vocabulary(self) -> set[str]:
        return set(self._tokens)

    @property
    def trained(self) -> bool:
        return self._token_total > 0

    # ------------------------------------------------------------------
    # counting
    # ------------------------------------------------------------------

    def train(self, documents: Iterable[str]) -> "TokenPredictor":
        """Count every sentence in every document, then finalise the table."""
        for document in documents:
            self._count_document(document, session=False)
        self._store.finalize()
        return self

    def observe(self, text: str) -> None:
        """Add text to the counts, sentence by sentence.

        This is how the model adapts during a session: the words the user and
        the engine actually use become part of the evidence.
        """
        if not text or not text.strip():
            return
        self._count_document(text, session=True)

    def _count_document(self, text: str, *, session: bool) -> None:
        sentences = split_sentences(text) or [text]
        for sentence in sentences:
            tokens = tokenise_for_prediction(sentence)
            if tokens:
                self._count_tokens(tokens, session=session)
                if session:
                    self._session_sentences += 1
                else:
                    self._sentences += 1

    def _count_tokens(self, tokens: Sequence[str], *, session: bool) -> None:
        """Count one sentence at every order, folding contexts incrementally.

        This is the hot loop of the whole build, so it avoids helper calls and
        tuple allocation: each position folds its window from the newest token
        backwards and adds one cell per order directly to the counting chunk.
        """
        width = self.order - 1
        ids = [self._intern(token) for token in tokens]
        padded = [self._bos] * width + ids + [self._eos]
        bos, eos = self._bos, self._eos
        empty = self._empty
        unigram = self._unigram
        counted = 0
        if session:
            buckets = self._session
            for index in range(width, len(padded)):
                token = padded[index]
                bucket = buckets.setdefault(empty, {})
                bucket[token] = bucket.get(token, 0) + 1
                current = EMPTY_CONTEXT
                length = 0
                for previous in reversed(padded[max(0, index - width):index]):
                    length += 1
                    current = fold_context(current, previous, length)
                    bucket = buckets.setdefault(current, {})
                    bucket[token] = bucket.get(token, 0) + 1
                if token != bos and token != eos:
                    unigram[token] = unigram.get(token, 0) + 1
                    counted += 1
            self._session_tokens += counted
            self._token_total += counted
            return

        pending = self._store.pending
        limit = self._store.chunk_size
        empty_base = empty << TOKEN_BITS
        mask = CONTEXT_MASK
        for index in range(width, len(padded)):
            token = padded[index]
            key = empty_base | token
            pending[key] = pending.get(key, 0) + 1
            current = EMPTY_CONTEXT
            length = 0
            for previous in reversed(padded[max(0, index - width):index]):
                length += 1
                current = ((current ^ (previous + _SEED)) * _PRIME) & _MASK64
                current ^= (length + 1) * _LENGTH_MIX & _MASK64
                current &= mask
                key = (current << TOKEN_BITS) | token
                pending[key] = pending.get(key, 0) + 1
            if token != bos and token != eos:
                unigram[token] = unigram.get(token, 0) + 1
                counted += 1
            if len(pending) >= limit:
                self._store._flush()
        self._token_total += counted

    def _record(self, ctx: int, token: int, session: bool) -> None:
        if session:
            bucket = self._session.get(ctx)
            if bucket is None:
                bucket = self._session[ctx] = {}
            bucket[token] = bucket.get(token, 0) + 1
        else:
            self._store.add(ctx, token)

    # ------------------------------------------------------------------
    # probabilities
    # ------------------------------------------------------------------

    def context(self, source: str | Sequence[str]) -> tuple[str, ...]:
        """Return the most recent ``order - 1`` tokens, padded with BOS."""
        tokens = tokenise_for_prediction(source) if isinstance(source, str) else list(source)
        width = self.order - 1
        window = tokens[-width:] if width else []
        if len(window) < width:
            window = [BOS] * (width - len(window)) + window
        return tuple(window)

    def _context_stats(self, ctx: int) -> tuple[int, int]:
        total, types = self._store.context(ctx)
        bucket = self._session.get(ctx)
        if bucket:
            total += sum(bucket.values())
            types += len(bucket)
        return total, types

    def _count(self, ctx: int, token: int) -> int:
        seen = self._store.count(ctx, token)
        bucket = self._session.get(ctx)
        if bucket:
            seen += bucket.get(token, 0)
        return seen

    def _unigram_probability(self, token: int) -> float:
        alpha = self.unk_alpha
        denominator = self._token_total + alpha * max(1, len(self._unigram) + 1)
        return (self._unigram.get(token, 0) + alpha) / denominator

    def _probability_ids(self, context_ids: Sequence[int], token: int) -> tuple[float, int]:
        probability = self._unigram_probability(token)
        used = 0
        current = EMPTY_CONTEXT
        length = 0
        for previous in reversed(context_ids):
            length += 1
            current = fold_context(current, previous, length)
            ctx = current
            total, types = self._context_stats(ctx)
            if total <= 0:
                break
            seen = self._count(ctx, token)
            discounted = max(seen - self.discount, 0.0) / total
            backoff_mass = (self.discount * types) / total
            probability = discounted + backoff_mass * probability
            used = length
        return max(probability, 1e-9), used

    def _probability(self, context: tuple[str, ...], token: str) -> tuple[float, int]:
        context_ids = [self._id(value) for value in context]
        return self._probability_ids(context_ids, self._id(token))

    def _frequent_tokens(self) -> list[str]:
        if self._frequent is None:
            ranked = sorted(self._unigram.items(), key=lambda pair: (-pair[1], self._tokens[pair[0]]))
            self._frequent = [self._tokens[identifier] for identifier, _ in ranked if identifier > self._eos]
        return self._frequent

    def _continuations(self, ctx: int) -> Iterator[tuple[int, int]]:
        yield from self._store.continuations(ctx)
        bucket = self._session.get(ctx)
        if bucket:
            for token, count in bucket.items():
                yield token, count

    def distribution(
        self,
        context: str | Sequence[str],
        k: int = 5,
        allowed: Callable[[str], bool] | None = None,
    ) -> list[Prediction]:
        """Rank the most likely next tokens for *context*.

        Candidates come from the counted continuations of the longest available
        context, then of progressively shorter contexts, and finally from the
        most frequent tokens overall.  Ranking uses the interpolated estimate,
        so a token seen after a long matching context outranks one that is only
        frequent in general.
        """
        window = self.context(context)
        window_ids = [self._id(value) for value in window]
        candidates: list[int] = []
        seen: set[int] = set()
        current = EMPTY_CONTEXT
        length = 0
        for previous in reversed(window_ids):
            length += 1
            current = fold_context(current, previous, length)
            ctx = current
            for token, _ in self._continuations(ctx):
                if token not in seen:
                    seen.add(token)
                    candidates.append(token)
        if len(candidates) < k:
            for token in self._frequent_tokens():
                identifier = self._vocab[token]
                if identifier in seen:
                    continue
                seen.add(identifier)
                candidates.append(identifier)
                if len(candidates) >= max(k * 3, k):
                    break
        ranked: list[Prediction] = []
        for identifier in candidates:
            if identifier == self._bos:
                continue
            token = self._tokens[identifier]
            if allowed is not None and token not in PUNCTUATION and token != EOS and not allowed(token):
                continue
            probability, used = self._probability_ids(window_ids, identifier)
            ranked.append(Prediction(token=token, probability=probability, order=used, context=window))
        ranked.sort(key=lambda item: (-item.probability, item.token))
        return ranked[: max(1, k)]

    def sequence_logprob(self, text: str) -> float:
        """Mean log-probability per token of *text* (higher is more fluent)."""
        tokens = tokenise_for_prediction(text)
        if not tokens:
            return 0.0
        width = self.order - 1
        window = [self._id(BOS)] * width
        total = 0.0
        for token in tokens + [EOS]:
            identifier = self._id(token)
            probability, _ = self._probability_ids(window[-width:], identifier)
            total += math.log(probability)
            window.append(identifier)
        return total / (len(tokens) + 1)

    def perplexity(self, texts: Iterable[str]) -> float:
        scores = [self.sequence_logprob(text) for text in texts]
        if not scores:
            return float("inf")
        mean = sum(scores) / len(scores)
        return math.exp(-mean)

    # ------------------------------------------------------------------
    # generation
    # ------------------------------------------------------------------

    def generate(
        self,
        seed: str = "",
        *,
        max_tokens: int = 24,
        temperature: float = 0.0,
        rng: random.Random | None = None,
        allowed: Callable[[str], bool] | None = None,
        min_tokens: int = 2,
        stop_on_punctuation: bool = True,
        min_probability: float = 0.0,
    ) -> Generation:
        """Extend *seed* one token at a time.

        With ``temperature=0`` the most probable permitted token is taken at
        every step, so the same seed always produces the same continuation.
        A token may not appear more than twice in the recent window, which is
        what typically spoils raw n-gram generation.  With ``min_probability``
        the continuation stops as soon as the counts no longer support any
        candidate strongly enough, instead of emitting a barely attested word.
        """
        seed_tokens = tokenise_for_prediction(seed)
        produced: list[str] = []
        steps: list[Prediction] = []
        window = list(seed_tokens)
        stopped = "max_tokens"
        for _ in range(max(0, max_tokens)):
            candidates = self.distribution(window, k=16, allowed=allowed)
            permitted: list[Prediction] = []
            for candidate in candidates:
                if candidate.token in {EOS, "."} and len(produced) < min_tokens:
                    continue
                if candidate.token not in PUNCTUATION and self._repeats(candidate.token, produced):
                    continue
                permitted.append(candidate)
            if not permitted:
                stopped = "no permitted continuation"
                break
            best = max(permitted, key=lambda item: item.probability)
            if best.probability < min_probability:
                stopped = f"insufficient counted evidence (best p={best.probability:.3f})"
                break
            chosen = self._choose(permitted, temperature, rng)
            if chosen.is_end:
                stopped = "end of sentence"
                break
            produced.append(chosen.token)
            steps.append(chosen)
            window = (window + [chosen.token])[-self.order:]
            if stop_on_punctuation and chosen.token in TERMINALS:
                stopped = "terminal punctuation"
                break
        generated = detokenise(produced)
        if seed_tokens:
            text = (seed.rstrip() + (" " + generated if generated else "")).strip()
        else:
            text = capitalise(generated)
        return Generation(text=text, tokens=produced, seed=seed, steps=steps, stopped=stopped)

    @staticmethod
    def _repeats(token: str, produced: Sequence[str]) -> bool:
        if token in PUNCTUATION:
            return False
        return list(produced[-4:]).count(token) >= 2

    @staticmethod
    def _choose(candidates: Sequence[Prediction], temperature: float, rng: random.Random | None) -> Prediction:
        if temperature <= 0.0:
            return max(candidates, key=lambda item: item.probability)
        generator = rng or random.Random(0)
        weights = [max(item.probability, 1e-12) ** (1.0 / temperature) for item in candidates]
        return generator.choices(list(candidates), weights=weights, k=1)[0]

    # ------------------------------------------------------------------
    # reporting
    # ------------------------------------------------------------------

    def report(self, text: str, *, response: str = "", k: int = 5) -> PredictionReport:
        return PredictionReport(
            context=list(self.context(text)),
            candidates=self.distribution(text, k=k),
            response_score=self.sequence_logprob(response) if response else 0.0,
            model=self.stats(),
        )

    def capacity(self) -> dict[str, Any]:
        """Describe this model's capacity in parameter-equivalent terms.

        A transformer parameter is one learned floating-point weight.  The
        smallest learned unit here is one stored count for a (context, next
        token) pair: it is estimated from data, updated as more text is
        counted, and it changes which token is predicted.  That is the closest
        analogue, so ``learned_units`` is this model's parameter equivalent.
        """
        stats = self.stats()
        learned = int(stats["counted_continuations"])
        vocabulary = int(stats["vocabulary"])
        reference = 124_000_000  # GPT-2 small weights, for scale only
        return {
            "learned_unit": "one counted (context -> next token) pair",
            "learned_units": learned,
            "contexts": int(stats["contexts"]),
            "vocabulary": vocabulary,
            "possible_bigram_cells": vocabulary * vocabulary,
            "orders_counted": int(stats["order"]),
            "reference_name": "GPT-2 small (124M weights)",
            "reference_parameters": reference,
            "fraction_of_reference": round(learned / reference, 8) if learned else 0.0,
            "reference_per_learned_unit": round(reference / learned, 1) if learned else 0.0,
        }

    def stats(self) -> dict[str, Any]:
        session_cells = sum(len(bucket) for bucket in self._session.values())
        return {
            "order": self.order,
            "tokens": self._token_total,
            "sentences": self._sentences + self._session_sentences,
            "contexts": self._store.contexts + len(self._session),
            "vocabulary": len(self._unigram),
            "counted_continuations": self._store.cells + session_cells,
            "discount": self.discount,
            "cache_hit": self.cache_hit,
            "build_seconds": round(self.build_seconds, 2),
        }

    # ------------------------------------------------------------------
    # cache
    # ------------------------------------------------------------------

    def load_cache(self, path: Path, key: str) -> bool:
        """Restore the counted table if the cache matches *key*."""
        try:
            if not path.exists():
                return False
            with path.open("rb") as handle:
                payload = pickle.load(handle)
        except (OSError, pickle.PickleError, EOFError, ValueError):
            return False
        if not isinstance(payload, dict) or payload.get("key") != key:
            return False
        if payload.get("format") != self.FORMAT or payload.get("order") != self.order:
            return False
        self._tokens = list(payload["tokens"])
        self._vocab = {token: index for index, token in enumerate(self._tokens)}
        self._unk = self._vocab[UNK]
        self._bos = self._vocab[BOS]
        self._eos = self._vocab[EOS]
        self._store = CountStore.from_payload(payload["store"])
        # JSON object keys arrive as strings; the model needs integer ids.
        self._unigram = {int(key): int(value) for key, value in payload["unigram"].items()}
        self._token_total = int(payload["tokens_counted"])
        self._sentences = int(payload["sentences"])
        self._empty = EMPTY_CONTEXT
        self.cache_hit = True
        self._frequent = None
        return True

    # -- portable state --------------------------------------------------
    def to_payload(self) -> dict:
        """Return the complete counted state: vocabulary, totals and cells.

        The payload contains no sentences and no weights; the portable model
        file packs these arrays without pickling Python objects.
        """
        return {
            "format": self.FORMAT,
            "order": self.order,
            "discount": self.discount,
            "tokens": list(self._tokens),
            "tokens_counted": self._token_total,
            "sentences": self._sentences,
            "unigram": dict(self._unigram),
            "store": self._store.to_payload(),
        }

    def load_payload(self, payload: dict) -> bool:
        """Restore state produced by :meth:`to_payload`."""
        if payload.get("format") != self.FORMAT:
            return False
        if int(payload.get("order", 0)) != self.order:
            return False
        self.discount = float(payload.get("discount", self.discount))
        self._tokens = list(payload["tokens"])
        self._vocab = {token: index for index, token in enumerate(self._tokens)}
        if UNK not in self._vocab or BOS not in self._vocab or EOS not in self._vocab:
            return False
        self._unk = self._vocab[UNK]
        self._bos = self._vocab[BOS]
        self._eos = self._vocab[EOS]
        self._store = CountStore.from_payload(payload["store"])
        # JSON object keys arrive as strings; the model needs integer ids.
        self._unigram = {int(key): int(value) for key, value in payload["unigram"].items()}
        self._token_total = int(payload["tokens_counted"])
        self._sentences = int(payload["sentences"])
        self._empty = EMPTY_CONTEXT
        self.cache_hit = True
        self._frequent = None
        return True

    def save_cache(self, path: Path, key: str) -> None:
        """Write the counted table so the next start does not recount."""
        payload = {
            "key": key,
            "format": self.FORMAT,
            "order": self.order,
            "discount": self.discount,
            "tokens": self._tokens,
            "tokens_counted": self._token_total,
            "sentences": self._sentences,
            "unigram": self._unigram,
            "store": self._store.to_payload(),
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as handle:
                pickle.dump(payload, handle, protocol=5)
            temporary.replace(path)
            # Remove caches for older keys: they can never be used again.
            for stale in path.parent.glob(f"counts-{self.order}-*.pkl"):
                if stale.name != path.name:
                    try:
                        stale.unlink()
                    except OSError:
                        pass
        except OSError:
            # A read-only project still runs; it just rebuilds each time.
            return


CACHE_DIRECTORY = ".wordgen-cache"


def cache_location(order: int, root: Path | None = None) -> tuple[Path, str]:
    """Return the cache file and its key for the current data and code.

    The key changes when the word list, the knowledge file, the grammar or any
    module that shapes the corpus changes, so a stale cache is never used.  The
    cache stores counted cells only; it contains no sentences.
    """
    base = Path(root) if root else Path(__file__).resolve().parents[1]
    watched = [
        base / "data" / "british-words.txt",
        base / "data" / "how-sentences-are-formed",
        base / "data" / "genesis-knowledge.jsonl",
        base / "data" / "genesis-dialogue-lexicon.jsonl",
        base / "wordgen" / "bootstrap.py",
        base / "wordgen" / "predictor.py",
        base / "wordgen" / "countstore.py",
        base / "wordgen" / "speaker.py",
        base / "wordgen" / "wording.py",
        base / "README.md",
        base / "VERSION.txt",
        base / "docs" / "plan.txt",
    ]
    watched.extend(sorted((base / "docs").glob("*.md")))
    digest = hashlib.sha256()
    digest.update(f"format:{TokenPredictor.FORMAT}|order:{order}".encode())
    for path in watched:
        try:
            stat = path.stat()
        except OSError:
            digest.update(f"{path.name}:missing".encode())
            continue
        digest.update(f"{path.name}:{stat.st_size}:{int(stat.st_mtime)}".encode())
    key = digest.hexdigest()[:16]
    return base / CACHE_DIRECTORY / f"counts-{order}-{key}.pkl", key


# ---------------------------------------------------------------------------
# Training corpus from the project's own data files
# ---------------------------------------------------------------------------

_EXAMPLE_RE = re.compile(r"`([^`\n]{6,140})`")


_MARKDOWN_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_MARKDOWN_MARKS = re.compile(r"[*_`>]")
_HTML_ENTITY = re.compile(r"&#?[0-9a-zA-Z]+;")


def _grammar_source(path: str | Path | None = None) -> Path:
    return Path(path) if path else Path(__file__).resolve().parents[1] / "data" / "how-sentences-are-formed"


def plain_text_documents(text: str) -> list[str]:
    """Split supplied prose into countable sentences."""
    sentences: list[str] = []
    for sentence in split_sentences(text):
        sentence = sentence.strip()
        if len(sentence.split()) >= 4 and sentence[:1].isupper():
            sentences.append(sentence)
    return sentences


def _markdown_prose_sentences(text: str) -> list[str]:
    """Extract prose sentences from a Markdown document.

    Headings, tables, lists and code fences are skipped; the remaining
    paragraphs are cleaned of link and emphasis markup and split normally.
    """
    sentences: list[str] = []
    paragraph: list[str] = []
    in_fence = False

    def flush() -> None:
        if not paragraph:
            return
        cleaned = " ".join(paragraph)
        cleaned = _MARKDOWN_LINK.sub(lambda match: match.group(1), cleaned)
        cleaned = _MARKDOWN_MARKS.sub("", cleaned)
        for sentence in split_sentences(cleaned):
            sentence = sentence.strip()
            if len(sentence.split()) >= 5 and sentence[:1].isupper():
                sentences.append(sentence)
        paragraph.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            flush()
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if not stripped or stripped.startswith(("|", "#", "- ", "* ", ">")):
            flush()
            continue
        paragraph.append(stripped)
    flush()
    return sentences


def project_documents(root: Path | None = None) -> list[str]:
    """Return the project's own human-written British English prose.

    The README, documentation, version notes and original plan are real text
    written by people, unlike the grammar-generated corpus.  They are small but
    they contribute genuine sentence patterns and vocabulary.
    """
    base = Path(root) if root else Path(__file__).resolve().parents[1]
    sources = [base / "README.md", base / "VERSION.txt", base / "docs" / "plan.txt"]
    sources.extend(sorted((base / "docs").glob("*.md")))
    sentences: list[str] = []
    seen: set[str] = set()
    for source in sources:
        if not source.exists() or source.is_dir():
            continue
        text = source.read_text(encoding="utf-8", errors="replace")
        for sentence in _markdown_prose_sentences(text):
            if sentence not in seen:
                seen.add(sentence)
                sentences.append(sentence)
    return sentences


def grammar_examples(path: str | Path | None = None) -> list[str]:
    """Collect the worked example sentences in the grammar specification."""
    source = _grammar_source(path)
    if not source.exists():
        return []
    examples: list[str] = []
    for match in _EXAMPLE_RE.finditer(source.read_text(encoding="utf-8")):
        span = match.group(1).strip()
        if len(span.split()) < 3 or not span[:1].isupper() or span[-1] not in ".!?":
            continue
        if any(mark in span for mark in "+|=<>|{}"):
            continue
        examples.append(span)
    return examples


def grammar_prose(path: str | Path | None = None) -> list[str]:
    """Return the specification's explanatory prose as countable sentences.

    The grammar specification is the project's own written British English, so
    its sentences are legitimate evidence for word order and register.  Code
    fences, tables, headings markers and link markup are removed first; the
    remaining prose is split at sentence boundaries like any other document.
    """
    source = _grammar_source(path)
    if not source.exists():
        return []
    sentences: list[str] = []
    in_fence = False
    for line in source.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not stripped or stripped.startswith("|"):
            continue
        stripped = _MARKDOWN_LINK.sub(lambda match: match.group(1), stripped)
        stripped = _MARKDOWN_MARKS.sub("", stripped)
        stripped = _HTML_ENTITY.sub(" ", stripped)
        stripped = re.sub(r"\\([()\[\]-])", r"\1", stripped)
        stripped = re.sub(r"\s+", " ", stripped).strip()
        if not stripped or stripped in {"Cambridge University Press", "+1"}:
            continue
        for sentence in split_sentences(stripped):
            if len(sentence.split()) >= 3 and any(ch.isalpha() for ch in sentence):
                sentences.append(sentence)
    return sentences


def corpus_from_knowledge(
    knowledge: Any,
    *,
    include_grammar_examples: bool = True,
    include_grammar_prose: bool = True,
) -> list[str]:
    """Return the sentences the predictor should count at startup."""
    documents: list[str] = []
    for record in getattr(knowledge, "records", []) or []:
        kind = record.get("type")
        if kind == "concept" and record.get("definition"):
            documents.append(str(record["definition"]))
        elif kind == "capability" and record.get("description"):
            documents.append(str(record["description"]))
    if include_grammar_examples:
        documents.extend(grammar_examples())
    if include_grammar_prose:
        documents.extend(grammar_prose())
    return documents
