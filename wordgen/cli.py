"""CLI for the British English language engine."""

from __future__ import annotations

import argparse
import json
import sys

from .engine import Engine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="British English language engine")
    parser.add_argument("text", nargs="*", help="Text to process (if omitted, start interactive session)")
    parser.add_argument("--json", action="store_true", help="Output full analysis as JSON")
    parser.add_argument("--parse-only", action="store_true", help="Only show parse tree")
    parser.add_argument("--show-reasoning", action="store_true", help="Show an auditable trace of parsing, evidence, rules and response selection")
    parser.add_argument("--predict", action="store_true", help="Show the most probable next tokens for the text and exit")
    parser.add_argument("--continue", dest="continuation", action="store_true", help="Extend the text one predicted token at a time and exit")
    parser.add_argument("--tokens", type=int, default=24, help="Maximum number of tokens for --continue")
    parser.add_argument("--data", action="store_true", help="Show what the engine knows and where its data and statistics come from")
    parser.add_argument("--model", metavar="FILE", help="Load a portable .gwm model bundle instead of the project's data and cache")
    args = parser.parse_args(argv)

    if args.model:
        from .modelfile import ModelFileError, load_engine

        try:
            engine, _manifest, _holder = load_engine(args.model)
        except (ModelFileError, OSError, KeyError, ValueError) as exc:
            print(f"error: cannot load model {args.model}: {exc}", file=sys.stderr)
            return 2
    else:
        engine = Engine()

    if args.data:
        _print_data(engine)
        return 0

    if args.predict or args.continuation:
        text = " ".join(args.text).strip()
        if not text:
            print("error: --predict and --continue need some text to work from", file=sys.stderr)
            return 2
        if args.continuation:
            _print_continuation(engine, text, args.tokens)
        else:
            _print_predictions(engine, text)
        return 0

    if args.text:
        text = " ".join(args.text)
        result = engine.process(text)
        if args.json:
            data = {
                "input": result.input,
                "response": result.response,
                "intent": result.intent.to_dict() if result.intent else None,
                "parse": result.parse.root.pretty() if result.parse and result.parse.root else None,
                "shallow": result.parse.shallow if result.parse else None,
                "notes": result.parse.notes if result.parse else [],
                "validation": result.validation.to_dict() if result.validation else None,
                "generated_validation": result.generated_validation.to_dict() if result.generated_validation else None,
                "context": result.context_summary,
                "prediction": result.prediction.to_dict() if result.prediction else None,
                "capacity": engine.predictor.capacity(),
                "reasoning_trace": [step.to_dict() for step in result.reasoning_trace],
            }
            print(json.dumps(data, indent=2))
            return 0
        if args.parse_only:
            if result.parse and result.parse.root:
                print(result.parse.root.pretty())
            else:
                print(result.parse.notes if result.parse else "no parse")
            return 0
        if args.show_reasoning:
            _print_trace(result.reasoning_trace)
            print("\n--- Final answer ---")
        print(result.response)
        return 0

    print(f"{engine.knowledge_base.identity.get('name', 'British English language engine')} by {engine.knowledge_base.identity.get('creator', 'XPDevs')} (rule-based)")
    print("Loads lexical, grammar, concept and dialogue data files. Type 'quit' or 'exit' to leave.")
    print("Type /think on to show the decision/evidence trace, /think off to hide it. This trace explains observable processing; it is not private free-form chain-of-thought.")
    print("Type /predict <text> for ranked next-token estimates, /continue <text> to extend text token by token, /model for model statistics.")
    print("Run main.py --data (or /data) to see what is loaded and where the statistics come from.\n")
    show_reasoning = False
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        except KeyboardInterrupt:
            break
        if not text:
            continue
        if text.lower() in {"quit", "exit", "q"}:
            break
        if text.lower() in {"/think on", "/reasoning on", "/trace on"}:
            show_reasoning = True
            print("Decision trace enabled.\n")
            continue
        if text.lower() in {"/think off", "/reasoning off", "/trace off"}:
            show_reasoning = False
            print("Decision trace disabled.\n")
            continue
        if text.lower() == "/model":
            _print_model(engine)
            continue
        if text.lower() == "/data":
            _print_data(engine)
            continue
        if text.lower().startswith("/predict"):
            argument = text[len("/predict"):].strip()
            if argument:
                _print_predictions(engine, argument)
            else:
                print("Usage: /predict <text>\n")
            continue
        if text.lower().startswith("/continue"):
            argument = text[len("/continue"):].strip()
            if argument:
                _print_continuation(engine, argument, 24)
            else:
                print("Usage: /continue <text>\n")
            continue
        result = engine.process(text)
        if show_reasoning:
            _print_trace(result.reasoning_trace)
            print("\n--- Final answer ---")
        print(result.response)
        print()
    print("Goodbye.")
    return 0


def _print_trace(trace):
    print("\n--- Genesis reasoning trace (observable steps, rules and evidence) ---")
    for index, step in enumerate(trace, 1):
        confidence = "" if step.confidence is None else f" [confidence={step.confidence:.2f}]"
        print(f"{index}. {step.stage}: {step.result}{confidence}")
        if step.evidence:
            print(f"   Evidence: {step.evidence}")
    print("--- End reasoning trace ---")


def _print_data(engine: Engine) -> None:
    """Report the knowledge inventory and the sources of the statistics."""
    from collections import Counter
    from .knowledge import DEFAULT_DIALOGUE_LEXICON
    from .predictor import cache_location

    knowledge = engine.knowledge_base
    stats = knowledge.stats()
    concepts = [record for record in knowledge.records if record.get("type") == "concept"]
    domains = Counter(str(record.get("domain", "unspecified")) for record in concepts)
    aliases = sum(len(record.get("aliases") or []) for record in concepts)
    edges = sum(len(record.get("is_a") or []) for record in concepts)
    properties = sum(len(record.get("properties") or {}) for record in concepts)

    model_path = getattr(engine, "model_path", None)
    if model_path:
        manifest = getattr(engine, "model_manifest", {}) or {}
        print("\n--- Portable model ---")
        print(f"File: {model_path}")
        print(f"  {manifest.get('format')} built {manifest.get('created')} by engine {manifest.get('engine')}")
        print(f"  order {manifest.get('order')}; {manifest.get('cells'):,} counted cells in "
              f"{manifest.get('contexts'):,} contexts; {manifest.get('vocabulary'):,} tokens")

    print("\n--- What the engine knows ---")
    print(f"Knowledge file: {knowledge.path}")
    print(f"  {stats['records']} records: {stats['concepts']} concepts, "
          f"{stats['identity_records']} identity facts, {stats['capabilities']} capability statements")
    print(f"  relationships: {aliases} aliases, {edges} is-a links, {properties} explicit properties")
    print("  domains: " + ", ".join(f"{name} {count}" for name, count in domains.most_common()))
    print("  every answer about the world is looked up here or derived by the engine's rules;")
    print("  the word list is not treated as a dictionary and no facts are invented.")
    print()
    print(f"Word inventory: {engine.lexicon.path}")
    print(f"  {len(engine.lexicon.inventory):,} distinct forms loaded; a listed word is not a verified definition")
    lexicon_records = sum(1 for line in DEFAULT_DIALOGUE_LEXICON.read_text(encoding="utf-8").splitlines() if line.strip())
    print(f"Dialogue vocabulary: {DEFAULT_DIALOGUE_LEXICON}")
    print(f"  {lexicon_records} records of relation verbs and cue words (words, not sentences)")
    print()
    print("--- Where the training data is ---")
    print("  1. data/genesis-knowledge.jsonl          concept definitions and capability statements")
    print("  2. data/how-sentences-are-formed         the grammar's own prose and worked examples")
    print("  3. wordgen/bootstrap.py                  a corpus generated from that grammar and the word list")
    print("  4. the current session                   each turn is counted as it happens")
    counted = engine.predictor.stats()
    capacity = engine.predictor.capacity()
    print(f"  counted now: {counted['tokens']:,} tokens in {counted['sentences']:,} sentences, "
          f"{capacity['learned_units']:,} learned cells in {capacity['contexts']:,} contexts")
    path, _ = cache_location(engine.predictor.order)
    print(f"  compiled counts: {path}")
    print("  nothing is downloaded: no external corpus, no pretrained weights, no network access.\n")


def _print_predictions(engine: Engine, text: str) -> None:
    """Show the counted evidence for the next token after *text*."""
    predictor = engine.predictor
    predictions = predictor.distribution(text, k=8)
    print(f"\n--- Next-token prediction after: {text.strip()} ---")
    if not predictions:
        print("No counted evidence is available yet.")
        print()
        return
    for item in predictions:
        if item.is_end:
            label = "<end of sentence>"
        elif item.token == ".":
            label = "'.' (full stop)"
        else:
            label = item.token
        print(f"  {label:<22} p={item.probability:.3f}  ({item.source})")
    stats = predictor.stats()
    print(
        f"Model: {stats['order']}-gram interpolated absolute discounting; "
        f"{stats['tokens']} counted tokens in {stats['sentences']} sentences; "
        f"{stats['counted_continuations']} counted continuations. "
        "Counts, not weights: no neural network and no external model."
    )
    print()


def _print_continuation(engine: Engine, text: str, max_tokens: int) -> None:
    """Extend *text* one predicted token at a time, showing each decision."""
    generation = engine.predictor.generate(
        text,
        max_tokens=max_tokens,
        allowed=engine.lexicon.is_known_inventory,
        # A continuation is only offered while the counts support it.
        min_probability=0.08,
    )
    print(f"\n--- Token-by-token continuation of: {text.strip()} ---")
    for index, step in enumerate(generation.steps, 1):
        print(f"  {index:>2}. {step.token:<16} p={step.probability:.3f}  ({step.source})")
    print(f"Stopped after {len(generation.steps)} generated tokens: {generation.stopped}.")
    print()
    print(generation.text)
    print()


def _print_model(engine: Engine) -> None:
    stats = engine.predictor.stats()
    print("\n--- Next-token model ---")
    print(f"Order: {stats['order']}-gram, {stats['order'] - 1} tokens of context (interpolated absolute discounting)")
    print(f"Counted tokens: {stats['tokens']} in {stats['sentences']} sentences")
    print(f"Contexts: {stats['contexts']}; counted continuations: {stats['counted_continuations']}")
    print(f"Vocabulary: {stats['vocabulary']} types; discount: {stats['discount']}")
    capacity = engine.predictor.capacity()
    print("\n--- Parameter equivalents ---")
    print("A transformer parameter is one learned weight. Here the learned unit is")
    print(f"{capacity['learned_unit']}, so the statistical model has {capacity['learned_units']:,}")
    print(f"parameter-equivalents across {capacity['contexts']:,} distinct contexts.")
    print(f"{capacity['reference_name']} has {capacity['reference_parameters']:,} weights,")
    print(f"about {capacity['reference_per_learned_unit']:,.0f}x more than this model's counted units.")
    spoken = engine.speaker.last_spoken
    if spoken is not None:
        print(f"Last reply: {len(spoken.tokens)} tokens, mean log-probability {spoken.mean_logprob:.3f}")
        if spoken.choices:
            choice = spoken.choices[-1]
            print(f"Last wording choice: {choice.get('purpose')} ({len(choice.get('candidates', []))} licensed variants)")
    print("The model is a table of counts. It has no weights, no layers and no external training data.\n")


if __name__ == "__main__":
    raise SystemExit(main())
