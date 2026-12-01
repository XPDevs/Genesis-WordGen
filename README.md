# Genesis-SPT-7.0 by XPDevs

Genesis is a British English language engine written in Python. It parses a
turn with explicit grammatical rules, interprets it, decides what to
communicate, and then **generates the reply one word at a time**, choosing
between the wordings its grammar licenses with a counted n-gram model.

There is no large language model, no neural network, no pretrained weights, no
external AI service and no stored reply in the project. It runs locally on the
Python standard library.

## Quick start

Python 3.10 or newer; no third-party packages are required.

```bash
./chat.sh                                       # interactive session
python3 main.py "What is a knowledge graph?"    # one turn
python3 main.py --show-reasoning "Who are you?" # trace: evidence and token probabilities
python3 main.py --predict "I would like to"     # ranked next-token estimates
python3 main.py --continue "A knowledge graph is" --tokens 12
python3 main.py --data                          # what it knows, and where the data is
python3 build_model.py                          # build a portable model file (~3 min)
python3 build_model.py --corpus my-book.txt     # add real text you supply
python3 experiments/evaluate_corpus.py          # held-out bits-per-character check
./train.sh                                      # compile, validate, test
./chat.sh                                       # menu: normal session or portable model
```

In a session, `/think on` shows the decision trace, `/predict <text>` shows the
next-token distribution, `/continue <text>` extends text one token at a time,
`/model` prints the model's statistics and `/data` prints the knowledge and
training-data inventory. `./chat.sh` with no arguments offers a menu: the
normal session, or any portable model file in `models/`.

## How a turn becomes a reply

```
tokenise -> parse -> meaning -> intent -> knowledge / dialogue facts
        -> communicative plan (what to say)
        -> clause specifications (grammatical roles)
        -> word-by-word generation, with the predictor choosing licensed wordings
        -> validation -> session counting
```

1. **Parse and interpret** (`tokeniser`, `grammar`, `semantics`, `intent`).
2. **Retrieve grounded content** (`knowledge`, `dialogue_knowledge`): definitions,
   taxonomy paths, remembered facts, the user's own words.
3. **Plan what to say** (`wording`): a communicative function such as *define*,
   *report uncertainty*, *acknowledge an event* or *ask a follow-up*.
4. **Realise it** (`speaker`): the function becomes clause specifications —
   subject, verb lemma, tense, aspect, modality, negation, complements, embedded
   clauses — and English grammar produces the words (auxiliary order,
   do-support, agreement, particle placement, inversion, punctuation).
5. **Choose among licensed wordings** (`predictor`): where the grammar allows
   more than one structure or verb, each complete candidate is scored with the
   counted token statistics and the most probable one is spoken. Every emitted
   token is recorded with its probability.
6. **Validate and remember** (`validator`, `context`): the response is checked,
   and the turn is counted into the language model for later predictions.

Because the plan and the content change every turn, the sentences change too.
Nothing is looked up from a bank of replies: `genesis-dialogue.jsonl`, which
previously held response templates, has been removed.

## Running like a language model — without one

The engine predicts a token at every position, and those predictions decide its
wording:

* where several grammatical structures or verbs are licensed, the candidate
  whose full token sequence is most probable under the counts is chosen;
* the trace and `--json` output report the probability of every word in the
  reply, plus the mean log-probability of the sentence;
* `--predict` and `--continue` expose the same next-token machinery directly.

The normal session model holds about **2.75 million counted cells** — one per
(context, next token) pair, across contexts of one to four tokens — built from
about 1.55 million tokens in 222,000 sentences. It is an **interpolated,
absolute-discounting 5-gram** predictor with a discount of 0.9. The portable
experimental model in `models/` is larger: about 11.7 million cells over 6.2
million contexts from 8.7 million tokens. For a context `c` and a candidate token `w`:

```
P(w | c) = max(count(c, w) - d, 0) / count(c)
           + (d * types(c) / count(c)) * P(w | shorter context)
```

The recursion ends at a smoothed unigram estimate. Absolute discounting holds
back probability mass for continuations never counted, and the recursion lets a
longer context dominate whenever it has evidence. The default order is 5.

Counted text comes from the project's own resources only:

| Source | Contribution |
| --- | --- |
| `data/genesis-knowledge.jsonl` | concept definitions and capability descriptions |
| `how-sentences-are-formed` | the specification's own British English prose and examples |
| `wordgen/bootstrap.py` | a corpus the engine generates from its own grammar, deduplicated |
| the current session | each user turn and each reply is counted as it happens |

The bootstrap corpus exists because a statistical model needs text in the
register it must speak, and the project downloads nothing. It is generated by
sampling the engine's own noun, verb, adjective, adverb and preposition
inventories into its own grammatical constructions, so the model sees hundreds
of thousands of distinct words in context instead of the few thousand a fixed
sentence set can supply. The first build takes about 14 seconds and writes the
counted cells to `.wordgen-cache/` (32 MB); later starts load them in about a
tenth of a second. Deleting that directory is safe: it is rebuilt, and `clean.sh`
removes it. It is generated at
startup from lexical data and the grammar, is never retrieved, and contains no
repeated sentence. It supplies counts only; a reply is always composed fresh.

## Holding a conversation

The engine keeps a discourse state across turns, so a session is not a list of
unrelated questions:

- **It answers the question it asked.** If its last turn ended in a question, a
  short reply ("The taste.", "No.") is read as the answer and acknowledged,
  with a follow-up about the same topic.
- **It remembers the thread.** The focus topic, the user's name, the topics
  discussed so far and the last answer are all available to the next turn, so
  "what were we talking about?", "what is my name?" and "say that again" work.
- **It can be asked to continue.** "Tell me more about compilers" retrieves and
  elaborates the loaded record; "tell me more about zargleflorp" says plainly
  that nothing more is loaded.
- **It handles the rituals.** Greetings (including time of day), small talk about
  itself without claiming feelings, farewells, backchannels ("ok", "right"),
  thanks, apologies and requests for help.
- **It does not loop.** When the grammar offers more than one licensed wording,
  a sentence spoken in the last few turns is skipped, so repeated moves vary
  while the meaning and the deterministic model stay the same.

## Project layout

```
main.py                     entry point
build_model.py              build a portable .gwm model file
chat.sh                     session menu (normal or portable model)
train.sh                    build, validate, test, smoke-check
clean.sh                    remove caches (never source or data or models)
README.md  VERSION.txt

data/                       everything the engine loads
  british-words.txt         word inventory (103,494 lines)
  how-sentences-are-formed  British English grammar specification
  genesis-knowledge.jsonl   831 concepts, definitions, is-a links, identity, capabilities
  genesis-dialogue-lexicon.jsonl  relation vocabulary and cue word lists

models/                     portable single-file models (*.gwm, git-ignored)
experiments/                architecture comparison and held-out evaluation
  genesis-experimental.gwm  about 11.7M counted cells, 74 MiB

docs/
  DATA.md                   what it knows and where the training data is
  KNOWLEDGE.md              how concept knowledge and answers work
  PARAMETERS.md             what one parameter equals here, with measurements
  THINKING_MODE.md          using and reading the decision trace
  IMPROVEMENTS.md           change history
  plan.txt                  the original project plan (historical)

wordgen/
  cli.py engine.py          command line and orchestration
  tokeniser.py lexicon.py morphology.py grammar.py
  semantics.py context.py intent.py reasoning.py
  knowledge.py dialogue_knowledge.py conversation.py social.py
  planner.py realiser.py wording.py speaker.py validator.py
  predictor.py              counted next-token model
  countstore.py             compact array-backed count tables
  modelfile.py              portable .gwm bundles (save, inspect, load)
  bootstrap.py              grammar-generated corpus for the model
  trace.py train.py

tests/                      101 unit tests
.wordgen-cache/             compiled counts (derived, git-ignored, safe to delete)
```

## Data files

The engine has two kinds of data: the knowledge it answers from, and the text it
counts. Both live in `data/`, and both are described in full in
[`docs/DATA.md`](docs/DATA.md).

| File | Purpose |
| --- | --- |
| `data/british-words.txt` | 103,494 word lines; a listed word is not a verified definition |
| `data/how-sentences-are-formed` | the British English grammar specification (read and counted) |
| `data/genesis-knowledge.jsonl` | 831 concepts across 19 domains, plus identity and capabilities |
| `data/genesis-dialogue-lexicon.jsonl` | relation verbs and cue word lists (words, not sentences) |

Malformed records are reported rather than silently ignored, and duplicate
definitions, relation forms and cue forms have been removed. There is no
response-template file, so the project cannot fall back on stored replies.

## Tests

```bash
python3 -m unittest discover -s tests -q
```

108 tests cover tokenisation, morphology, the lexicon, the parser, validation,
knowledge answering, the reasoning trace, the next-token model, the clause
realiser (agreement, negation, aspect, inversion, particle order), the wording
compositions, the portable model files, generalisation for unknown terms and
the absence of any sentence bank.

## Limits

- Counting is not understanding. The model ranks plausible wording; it cannot
  establish facts, and it is never used to answer a factual question.
- The bootstrap corpus is generated from the engine's own grammar, so replies
  are consistent and conservative rather than creative.
- Content phrases are taken from the user's utterance and the knowledge file.
  When those phrases are awkward, the composed sentence can be awkward too.
- The parser and semantic interpreter cover a subset of English; when no analysis
  is available the engine says so instead of guessing.
- Concept knowledge is curated and finite; an absent concept produces an explicit
  statement of uncertainty.
- Dialogue memory lasts for the session only.
- Nothing here is conscious, and it is not equivalent to a modern large language
  model. It is a rule-based engine that predicts one word at a time.

See `docs/ARCHITECTURE.md` for the measured comparison with GPT-2, the
Lattice-1 architecture experiment and the realistic improvement path,
`docs/DATA.md` for exactly what the engine knows and where every counted
token comes from, `docs/IMPROVEMENTS.md` for the change history,
`docs/THINKING_MODE.md` for the trace, `docs/KNOWLEDGE.md` for the knowledge
architecture and `docs/PARAMETERS.md` for what counts as one parameter here
compared with a normal LLM.
