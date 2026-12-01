#!/usr/bin/env python3
"""Prototype: an adaptive context lattice with a distributional channel.

This is an experiment, not the production engine.  It exists to answer one
question with numbers: can a non-neural architecture that is *not* a fixed
interpolated n-gram predict held-out text better than the engine's current
5-gram, on exactly the same corpus and tokenisation?

The prototype model, called Lattice-1, has two channels:

1. **Adaptive context lattice.**  Counts of continuations are kept for every
   context length from one to four tokens.  At prediction time the longest
   matching context speaks first; whatever probability mass it cannot justify
   escapes to the next shorter context.  The escape mass is estimated from the
   number of distinct continuations (Witten-Bell), so it is learned per context
   rather than fixed at 0.9.  A token that no stored context has seen falls back
   to a smoothed unigram.

2. **Distributional channel.**  A sparse word-word association table built from
   a small window over the training text.  It proposes tokens that co-occur with
   the recent context, and is mixed with the count channel by a weight tuned on
   a held-out dev split.  No embeddings are trained and nothing is neural.

The comparison uses bits per character (BPC) on a held-out test split, which is
comparable across models with different tokenisation.  It also prints samples
drawn from both models so the difference can be read, not just measured.

Run::

    python3 experiments/architecture_comparison.py
    python3 experiments/architecture_comparison.py --sentences 40000
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wordgen.bootstrap import bootstrap_documents  # noqa: E402
from wordgen.knowledge import KnowledgeBase  # noqa: E402
from wordgen.lexicon import Lexicon  # noqa: E402
from wordgen.predictor import BOS, EOS, TokenPredictor, corpus_from_knowledge, tokenise_for_prediction  # noqa: E402
from wordgen.speaker import Speaker  # noqa: E402


class Lattice:
    """Adaptive-order count lattice plus a sparse co-occurrence channel."""

    def __init__(self, order: int = 4, pair_window: int = 2, min_pair_frequency: int = 8) -> None:
        self.order = order
        self.pair_window = pair_window
        self.min_pair_frequency = min_pair_frequency
        self.counts: list[dict[tuple[str, ...], Counter[str]]] = [dict() for _ in range(order + 1)]
        self.totals: list[dict[tuple[str, ...], int]] = [dict() for _ in range(order + 1)]
        self.vocab: Counter[str] = Counter()
        self.pairs: dict[str, Counter[str]] = defaultdict(Counter)
        self.pair_totals: Counter[str] = Counter()
        self.vocab_total = 0

    # -- training -------------------------------------------------------
    def train(self, sentences: list[str]) -> None:
        tokenised = [[BOS] + tokenise_for_prediction(text) for text in sentences]
        for ids in tokenised:
            for index in range(1, len(ids)):
                token = ids[index]
                self.vocab[token] += 1
                self.vocab_total += 1
                for length in range(1, min(self.order, index) + 1):
                    context = tuple(ids[index - length:index])
                    bucket = self.counts[length].get(context)
                    if bucket is None:
                        bucket = self.counts[length][context] = Counter()
                    bucket[token] += 1
                    self.totals[length][context] = self.totals[length].get(context, 0) + 1
        frequent = {token for token, count in self.vocab.items() if count >= self.min_pair_frequency}
        for ids in tokenised:
            for index, token in enumerate(ids):
                if token not in frequent:
                    continue
                low = max(0, index - self.pair_window)
                high = min(len(ids), index + self.pair_window + 1)
                for other_index in range(low, high):
                    if other_index == index:
                        continue
                    other = ids[other_index]
                    if other in frequent and other != token:
                        self.pairs[token][other] += 1
                        self.pair_totals[token] += 1

    # -- probabilities ---------------------------------------------------
    def count_probability(self, context: list[str], token: str) -> float:
        """PPM-style escape with exclusion of tokens already seen at longer orders."""
        mass = 1.0
        probability = 0.0
        excluded: set[str] = set()
        for length in range(min(self.order, len(context)), 0, -1):
            key = tuple(context[-length:])
            bucket = self.counts[length].get(key)
            if not bucket:
                continue
            available = {value: count for value, count in bucket.items() if value not in excluded}
            if not available:
                excluded.update(bucket)
                continue
            total = sum(available.values())
            types = len(available)
            escape = types / (total + types)
            if token in available:
                # The token was seen after this context, so shorter contexts
                # must not contribute: exclusion is what makes backoff sharp.
                return probability + mass * (1.0 - escape) * (available[token] / total)
            probability += 0.0
            mass *= escape
            excluded.update(available)
            if mass < 1e-9:
                break
        probability += mass * (self.vocab.get(token, 0) + 1.0) / (self.vocab_total + len(self.vocab))
        return probability

    def semantic_scores(self, context: list[str], decay: float = 0.6) -> dict[str, float]:
        scores: dict[str, float] = {}
        for distance, token in enumerate(reversed(context[-3:])):
            neighbours = self.pairs.get(token)
            if not neighbours:
                continue
            weight = decay ** distance
            total = self.pair_totals[token] or 1
            for other, count in neighbours.items():
                scores[other] = scores.get(other, 0.0) + weight * (count / total)
        return scores

    def probability(self, context: list[str], token: str, semantic_weight: float = 0.0) -> float:
        probability = self.count_probability(context, token)
        if semantic_weight > 0:
            scores = self.semantic_scores(context)
            total = sum(scores.values())
            if total > 0:
                probability = (1.0 - semantic_weight) * probability + semantic_weight * (scores.get(token, 0.0) / total)
        return probability

    # -- generation ------------------------------------------------------
    def sample(self, context: list[str], rng: random.Random, semantic_weight: float = 0.0,
               temperature: float = 0.85, limit: int = 18) -> str:
        produced: list[str] = []
        context = list(context)
        for _ in range(limit):
            candidates = self._candidates(context, semantic_weight, temperature)
            if not candidates:
                break
            tokens, weights = zip(*candidates)
            token = rng.choices(tokens, weights=weights, k=1)[0]
            if token == EOS:
                break
            produced.append(token)
            context.append(token)
            if token in {".", "!", "?"}:
                break
        text = " ".join(produced).replace(" ,", ",").replace(" .", ".").replace(" ?", "?")
        return text.strip()

    def _candidates(self, context: list[str], semantic_weight: float, temperature: float):
        scores: dict[str, float] = defaultdict(float)
        mass = 1.0
        for length in range(min(self.order, len(context)), 0, -1):
            bucket = self.counts[length].get(tuple(context[-length:]))
            if not bucket:
                continue
            total = self.totals[length][tuple(context[-length:])]
            types = len(bucket)
            escape = types / (total + types)
            for token, count in bucket.items():
                scores[token] += mass * (1.0 - escape) * (count / total)
            mass *= escape
            if mass < 1e-6:
                break
        for token, count in self.vocab.most_common(250):
            scores[token] += mass * (count + 1.0) / (self.vocab_total + len(self.vocab))
        if semantic_weight > 0:
            semantic = self.semantic_scores(context)
            semantic_total = sum(semantic.values()) or 1.0
            for token, score in semantic.items():
                scores[token] += semantic_weight * (score / semantic_total)
        adjusted = [(token, score ** (1.0 / max(temperature, 0.1))) for token, score in scores.items() if score > 0]
        adjusted.sort(key=lambda pair: pair[1], reverse=True)
        return adjusted[:60]


def bits_per_character_baseline(predictor: TokenPredictor, sentences: list[str]) -> tuple[float, float]:
    bits = 0.0
    characters = 0
    width = predictor.order - 1
    for text in sentences:
        ids = [predictor._id(token) for token in tokenise_for_prediction(text)]
        sequence = [predictor._bos] + ids
        for index in range(1, len(sequence)):
            context = sequence[max(0, index - width):index]
            probability, _ = predictor._probability_ids(context, sequence[index])
            bits += -math.log2(max(probability, 1e-12))
        characters += len(text)
    return bits, characters


def bits_per_character_hybrid(predictor: TokenPredictor, lattice: Lattice,
                              sentences: list[str], semantic_weight: float) -> tuple[float, float]:
    """The engine's 5-gram mixed with Lattice-1's distributional channel."""
    bits = 0.0
    characters = 0
    width = predictor.order - 1
    for text in sentences:
        tokens = tokenise_for_prediction(text)
        ids = [predictor._id(token) for token in tokens]
        sequence = [predictor._bos] + ids
        context: list[str] = []
        for index in range(1, len(sequence)):
            count_probability, _ = predictor._probability_ids(sequence[max(0, index - width):index], sequence[index])
            scores = lattice.semantic_scores(context) if semantic_weight else {}
            semantic_total = sum(scores.values())
            semantic_probability = scores.get(tokens[index - 1], 0.0) / semantic_total if semantic_total else 0.0
            probability = (1.0 - semantic_weight) * count_probability + semantic_weight * semantic_probability
            bits += -math.log2(max(probability, 1e-12))
            context.append(tokens[index - 1])
        characters += len(text)
    return bits, characters


def bits_per_character_lattice(lattice: Lattice, sentences: list[str], semantic_weight: float) -> tuple[float, float]:
    bits = 0.0
    characters = 0
    for text in sentences:
        tokens = tokenise_for_prediction(text)
        context = [BOS]
        for token in tokens:
            probability = lattice.probability(context, token, semantic_weight)
            bits += -math.log2(max(probability, 1e-12))
            context.append(token)
        characters += len(text)
    return bits, characters


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare the engine's 5-gram with the Lattice-1 prototype")
    parser.add_argument("--sentences", type=int, default=25_000, help="total generated sentences to split (default 25000)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dev", type=int, default=2_000)
    parser.add_argument("--test", type=int, default=2_000)
    parser.add_argument("--samples", type=int, default=6)
    args = parser.parse_args(argv)

    lexicon = Lexicon()
    knowledge = KnowledgeBase()
    predictor = TokenPredictor(order=5, discount=0.9)
    speaker = Speaker(predictor, lexicon)
    documents = corpus_from_knowledge(knowledge) + bootstrap_documents(speaker, max_sentences=args.sentences, seed=args.seed)
    documents = list(dict.fromkeys(documents))
    if len(documents) < args.dev + args.test + 1_000:
        print("not enough sentences", file=sys.stderr)
        return 2
    test = documents[-args.test:]
    dev = documents[-(args.test + args.dev):-args.test]
    train = documents[:-(args.test + args.dev)]
    print(f"Corpus: {len(documents):,} distinct sentences -> train {len(train):,}, dev {len(dev):,}, test {len(test):,}")
    print(f"Average sentence length: {sum(len(s.split()) for s in train) / len(train):.1f} words")

    print("\nTraining the engine's 5-gram baseline ...")
    started = time.perf_counter()
    predictor.train(train)
    print(f"  {predictor.stats()['tokens']:,} tokens, {predictor.capacity()['learned_units']:,} cells, "
          f"{time.perf_counter() - started:.1f}s")

    print("Training Lattice-1 ...")
    started = time.perf_counter()
    lattice = Lattice(order=5)
    lattice.train(train)
    print(f"  {lattice.vocab_total:,} tokens, "
          f"{sum(len(b) for buckets in lattice.counts for b in buckets.values()):,} counted cells, "
          f"{time.perf_counter() - started:.1f}s")

    baseline_bits, baseline_chars = bits_per_character_baseline(predictor, test)
    baseline_bpc = baseline_bits / baseline_chars
    print(f"\nBaseline 5-gram test BPC: {baseline_bpc:.4f}  (perplexity per token "
          f"{2 ** (baseline_bits / sum(len(tokenise_for_prediction(t)) for t in test)):.2f})")

    print("\nTuning the distributional channel on the dev split ...")
    best_weight, best_dev = 0.0, None
    for weight in (0.0, 0.05, 0.1, 0.2, 0.3):
        bits, characters = bits_per_character_lattice(lattice, dev, weight)
        bpc = bits / characters
        print(f"  semantic weight {weight:.2f}: dev BPC {bpc:.4f}")
        if best_dev is None or bpc < best_dev:
            best_weight, best_dev = weight, bpc
    print(f"  selected weight: {best_weight:.2f}")

    lattice_bits, lattice_chars = bits_per_character_lattice(lattice, test, best_weight)
    lattice_bpc = lattice_bits / lattice_chars
    tokens = sum(len(tokenise_for_prediction(text)) for text in test)
    print(f"\nLattice-1 test BPC:      {lattice_bpc:.4f}  (perplexity per token {2 ** (lattice_bits / tokens):.2f})")
    change = (baseline_bpc - lattice_bpc) / baseline_bpc * 100
    print(f"Change vs baseline:      {change:+.2f}% bits per character "
          f"({'better' if change > 0 else 'worse'})")

    print("\nTuning the distributional channel on top of the 5-gram ...")
    best_hybrid_weight, best_hybrid_dev = 0.0, None
    for weight in (0.0, 0.02, 0.05, 0.1, 0.15, 0.2):
        bits, characters = bits_per_character_hybrid(predictor, lattice, dev, weight)
        bpc = bits / characters
        print(f"  semantic weight {weight:.2f}: dev BPC {bpc:.4f}")
        if best_hybrid_dev is None or bpc < best_hybrid_dev:
            best_hybrid_weight, best_hybrid_dev = weight, bpc
    hybrid_bits, hybrid_chars = bits_per_character_hybrid(predictor, lattice, test, best_hybrid_weight)
    hybrid_bpc = hybrid_bits / hybrid_chars
    hybrid_change = (baseline_bpc - hybrid_bpc) / baseline_bpc * 100
    print(f"  5-gram + distributional channel: test BPC {hybrid_bpc:.4f}, "
          f"{hybrid_change:+.2f}% vs baseline (weight {best_hybrid_weight:.2f})")

    print(f"\nSamples (Lattice-1, semantic weight {best_weight:.2f}):")
    rng = random.Random(11)
    for _ in range(args.samples):
        print("  -", lattice.sample([BOS], rng, semantic_weight=best_weight))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
