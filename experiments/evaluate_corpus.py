#!/usr/bin/env python3
"""A small held-out evaluation harness for the counted model.

The engine needs an objective check, not just good-looking replies.  This script
builds a corpus from the grammar, the project's real prose and any files you
supply, splits it into train and test, trains several predictor configurations
on exactly the same training text, and reports bits per character (BPC) on the
held-out split.

Lower BPC is better.  A configuration that wins on test but not on train is
memorising; a configuration that wins on both has genuinely learned something.

Examples::

    python3 experiments/evaluate_corpus.py
    python3 experiments/evaluate_corpus.py --sentences 60000 --orders 3 4 5
    python3 experiments/evaluate_corpus.py --corpus my-book.txt --corpus notes.txt
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wordgen.bootstrap import bootstrap_documents  # noqa: E402
from wordgen.knowledge import KnowledgeBase  # noqa: E402
from wordgen.lexicon import Lexicon  # noqa: E402
from wordgen.predictor import (  # noqa: E402
    TokenPredictor,
    corpus_from_knowledge,
    plain_text_documents,
    project_documents,
    tokenise_for_prediction,
)
from wordgen.speaker import Speaker  # noqa: E402


def held_out_bpc(predictor: TokenPredictor, sentences: list[str]) -> tuple[float, float]:
    bits = 0.0
    characters = 0
    width = predictor.order - 1
    for text in sentences:
        ids = [predictor._id(token) for token in tokenise_for_prediction(text)]
        sequence = [predictor._bos] + ids
        for index in range(1, len(sequence)):
            probability, _ = predictor._probability_ids(sequence[max(0, index - width):index], sequence[index])
            bits += -math.log2(max(probability, 1e-12))
        characters += len(text)
    return bits, characters


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Held-out evaluation of the counted next-token model")
    parser.add_argument("--sentences", type=int, default=30_000, help="generated sentences (default 30000)")
    parser.add_argument("--orders", type=int, nargs="+", default=[4, 5], help="orders to compare")
    parser.add_argument("--discounts", type=float, nargs="+", default=[0.75, 0.9, 0.95], help="discounts to compare")
    parser.add_argument("--corpus", action="append", default=[], metavar="FILE", help="extra plain-text corpus (repeatable)")
    parser.add_argument("--test-size", type=int, default=2_000, help="held-out sentences (default 2000)")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    lexicon = Lexicon()
    knowledge = KnowledgeBase()
    speaker = Speaker(TokenPredictor(), lexicon)
    documents = corpus_from_knowledge(knowledge) + project_documents()
    for source in args.corpus:
        documents.extend(plain_text_documents(Path(source).read_text(encoding="utf-8", errors="replace")))
    documents.extend(bootstrap_documents(speaker, max_sentences=args.sentences, seed=args.seed))
    documents = list(dict.fromkeys(documents))
    random.Random(args.seed).shuffle(documents)

    test = documents[: args.test_size]
    train = documents[args.test_size:]
    tokens = sum(len(tokenise_for_prediction(text)) for text in train)
    print(f"Train {len(train):,} sentences ({tokens:,} tokens); test {len(test):,} sentences")
    print(f"{'order':>5} {'discount':>9} {'train BPC':>10} {'test BPC':>10} {'seconds':>8}")

    results = []
    for order in args.orders:
        for discount in args.discounts:
            started = time.perf_counter()
            predictor = TokenPredictor(order=order, discount=discount)
            predictor.train(train)
            train_bits, train_chars = held_out_bpc(predictor, train[:1_000])
            test_bits, test_chars = held_out_bpc(predictor, test)
            elapsed = time.perf_counter() - started
            train_bpc = train_bits / train_chars
            test_bpc = test_bits / test_chars
            results.append((test_bpc, order, discount, train_bpc, elapsed))
            print(f"{order:>5} {discount:>9.2f} {train_bpc:>10.4f} {test_bpc:>10.4f} {elapsed:>8.1f}")

    best = min(results)
    print(f"\nBest test BPC: {best[0]:.4f} with order {best[1]}, discount {best[2]:.2f} "
          f"(train BPC {best[3]:.4f}).")
    print("If a configuration wins by less than ~0.5%, prefer the simpler/existing setting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
