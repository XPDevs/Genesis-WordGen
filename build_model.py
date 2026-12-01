#!/usr/bin/env python3
"""Build a portable ``.gwm`` model bundle.

The bundle carries its own word list, knowledge records, vocabulary and counted
next-token cells, so it can be copied to another checkout of this project and
opened with ``main.py --model`` or from the ``chat.sh`` menu.

    python3 build_model.py                          # default experimental scale
    python3 build_model.py --sentences 300000
    python3 build_model.py --out models/small.gwm --sentences 50000

Counting is exact and deterministic for a given ``--sentences`` and ``--seed``:
the corpus is generated from this engine's own grammar, deduplicated, and then
counted.  No text is downloaded and no neural weights are trained.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from wordgen.bootstrap import bootstrap_documents
from wordgen.knowledge import DEFAULT_DIALOGUE_LEXICON, DEFAULT_KNOWLEDGE, KnowledgeBase
from wordgen.lexicon import DEFAULT_WORDS, Lexicon
from wordgen.modelfile import write_model
from wordgen.predictor import TokenPredictor, corpus_from_knowledge, plain_text_documents, project_documents
from wordgen.speaker import Speaker


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a portable Genesis-SPT-7.0 model file")
    parser.add_argument("--out", default="models/genesis-experimental.gwm",
                        help="destination .gwm file (default: models/genesis-experimental.gwm)")
    parser.add_argument("--sentences", type=int, default=600_000,
                        help="generated sentences to count (default: 600000)")
    parser.add_argument("--order", type=int, default=5, help="n-gram order (default: 5)")
    parser.add_argument("--discount", type=float, default=0.9, help="absolute discount (default: 0.9)")
    parser.add_argument("--seed", type=int, default=7, help="corpus sampling seed (default: 7)")
    parser.add_argument("--corpus", action="append", default=[], metavar="FILE",
                        help="additional plain-text corpus file to count (repeatable)")
    args = parser.parse_args(argv)
    if args.sentences < 1_000:
        parser.error("--sentences must be at least 1000")

    started = time.perf_counter()
    print(f"Loading data from {DEFAULT_WORDS.parent} ...")
    lexicon = Lexicon()
    knowledge = KnowledgeBase()
    predictor = TokenPredictor(order=args.order, discount=args.discount)
    speaker = Speaker(predictor, lexicon)

    print(f"Generating and counting up to {args.sentences:,} sentences (seed {args.seed}) ...")
    documents = corpus_from_knowledge(knowledge)
    # Real human-written prose: the project's documentation, plus any corpus
    # files the user supplies.  This is the largest quality lever available.
    documents.extend(project_documents())
    for source in args.corpus:
        extra = Path(source).read_text(encoding="utf-8", errors="replace")
        added = plain_text_documents(extra)
        documents.extend(added)
        print(f"  {source}: {len(added):,} sentences")
    documents.extend(bootstrap_documents(speaker, max_sentences=args.sentences, seed=args.seed))
    print(f"  {len(documents):,} distinct sentences collected; counting {args.order}-grams ...")
    predictor.train(documents)

    stats = predictor.stats()
    capacity = predictor.capacity()
    print(f"  tokens: {stats['tokens']:,}  cells: {capacity['learned_units']:,}  "
          f"contexts: {capacity['contexts']:,}  vocabulary: {stats['vocabulary']:,}")

    destination = Path(args.out)
    manifest = write_model(
        destination,
        predictor=predictor,
        words_path=DEFAULT_WORDS,
        knowledge_path=DEFAULT_KNOWLEDGE,
        dialogue_path=DEFAULT_DIALOGUE_LEXICON,
        manifest_extra={
            "builder": "build_model.py",
            "requested_sentences": args.sentences,
            "seed": args.seed,
            "knowledge_records": knowledge.stats()["records"],
            "concepts": knowledge.stats()["concepts"],
            "project_prose_sentences": len(project_documents()),
            "supplied_corpora": [str(path) for path in args.corpus],
        },
    )
    size_mb = destination.stat().st_size / (1024 * 1024)
    print(f"Wrote {destination} ({size_mb:.1f} MiB) in {time.perf_counter() - started:.1f}s")
    print(f"  {manifest['cells']:,} counted cells, {manifest['contexts']:,} contexts, "
          f"{manifest['vocabulary']:,} tokens")
    print(f"Run it with: python3 main.py --model {destination}   (or ./chat.sh)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
