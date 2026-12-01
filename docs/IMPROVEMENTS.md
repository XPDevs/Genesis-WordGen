# Genesis-SPT-7.0 — knowledge and dialogue expansion

## Identity

- Name: Genesis-SPT-7.0
- Developer: XPDevs
- Approach: rule-based Python language and dialogue engine; no neural language model or external AI API.

## v1.8 - generalisation, real prose and measurement

- Added grounded **generalisation** for unknown definitions: a known head noun,
  the nearest loaded concept, or the word's morphological pattern. Answers are
  labelled as generalisations ("Nearest concept: ...", "By its form, ...") and
  the engine no longer stops at "I do not have a definition" when any anchor
  exists. Unknown topics in ordinary questions use the same rule with a
  two-word-overlap threshold so incidental matches cannot hijack a dialogue.
- Counted the project's **real prose** (README, documentation, VERSION, original
  plan) alongside the generated corpus, and added `build_model.py --corpus
  FILE` for plain-text corpora the user supplies.
- Added `experiments/evaluate_corpus.py`, a held-out bits-per-character harness;
  it confirmed order 5 within 0.16% of the best order/discount grid, so the
  production setting was kept.
- Raised the default session corpus to ~222k sentences (~2.75M cells) and rebuilt
  the portable model at ~1.25M sentences (~11.7M cells, 74 MB).
- Fixed word-probability reporting so unseen but licensed tokens no longer
  round to exactly zero in the generation trace.

## v1.7 - knowledge growth and portable models

- Grew the curated knowledge base from 660 to **831 concepts** (840 records):
  added data structures, databases, networks, security, web formats, compilers,
  hardware, astronomy, environmental science, geometry and statistics,
  psychology and law topics. Aliases now number 502 and every concept keeps an
  audited `is_a` link.
- Added **portable single-file models** (`.gwm`): a ZIP holding the word list,
  knowledge records, dialogue vocabulary, token vocabulary and counted cells as
  plain integer arrays. `wordgen/modelfile.py` writes and loads them without
  pickle or the project's `data/` directory.
- Added `build_model.py`, which generates and counts a larger corpus and writes
  the bundle. The shipped experimental model counts 1,001,814 sentences
  (6,941,986 tokens, **9,747,618 counted cells**, 5,190,864 contexts, 62 MB).
- `chat.sh` now shows a menu: normal session or any `models/*.gwm` file;
  `main.py --model FILE` runs a bundle directly and `--data` reports its
  provenance. Scripted use (`./chat.sh "text"`) is unchanged.
- Added payload-level model save/load to `TokenPredictor` and bundle tests
  (104 tests total). The normal session model is unchanged at 1,527,800 cells.

## Expanded data-driven resources

- Expanded `data/genesis-knowledge.jsonl` to 660 concept records, plus identity and capability records.
- Added `genesis-dialogue.jsonl` for response templates and conversational wording.
- Added `data/genesis-dialogue-lexicon.jsonl` for relation vocabulary and question cues.
- Updated startup validation and build reporting to include these files.

## Conversational and reasoning improvements

- Response wording is loaded from a data file instead of being scattered throughout the realiser.
- Added token-overlap concept retrieval to return related loaded concepts where appropriate.
- Expanded the curated concept inventory from 289 to 660 records across computing, AI, programming, language, mathematics, logic, physics, chemistry, biology, astronomy, geography, health, society, economics and environment.
- Added comparison questions based on loaded concept definitions.
- Added user-centred relation extraction for likes/dislikes, wants, purchases, ownership, use, study, work and location.
- Added follow-up retrieval for preferences and location, plus a summary of explicitly extracted session facts.
- Kept measurement recall grounded in the original utterance.
- Added tests for expanded concepts, comparison, data-driven response policies and general relation recall.

## Important distinction

The Python code still contains the general algorithms and grammatical rules needed to interpret input. Those are not individual memorised answers. Facts, definitions, identity, response wording and relation vocabularies are externalised into editable files. The project avoids a table of hardcoded prompt/response pairs, but it is not literally possible to make an executable language engine contain no rules or code.

## Limits

The 101,668-form word inventory is not a 101,668-definition dictionary. The concept records are curated starter knowledge, not a complete reference corpus. The program remains a symbolic system with limited coverage, and session memory is not persisted after exit.

## Inspectable reasoning mode

- Added `wordgen/trace.py` to produce a structured, auditable decision trace from actual engine component outputs.
- Trace stages include parsing, intent, semantic representation, knowledge retrieval, inference notes, dialogue memory, response selection, output validation and loaded resource counts.
- Added evidence metadata for loaded concept records and an explicit taxonomy inference path, for example `dog -> mammal -> animal -> living thing`.
- Unknown concepts are marked as unsupported rather than being reported as grounded knowledge.
- Interactive CLI supports `/think on` and `/think off`; single-turn CLI supports `--show-reasoning`; JSON output includes `reasoning_trace`.
- See `THINKING_MODE.md` for usage and limitations.
- Automated test suite now contains 50 tests.

The displayed trace is an explanation of observable rules, evidence and decisions. It is not private free-form chain-of-thought, and heuristic confidence values are not calibrated probabilities.

- Updated thinking-mode output order: when enabled, Genesis prints its observable reasoning/evidence trace first and then prints the final answer under a separate heading. Added a regression test for this order.

## Statistical next-token prediction (v1.3.0)

- Added `wordgen/predictor.py`, an interpolated absolute-discounting n-gram
  predictor. It predicts the next token from counted contexts, with no neural
  network, no pretrained weights and no downloaded training data. The estimate
  for a candidate token mixes the longest matching context with progressively
  shorter ones and ends at a smoothed unigram count.
- The model is trained at startup from text the project already owns: the
  concept definitions and capability descriptions in `data/genesis-knowledge.jsonl`,
  the prose of `how-sentences-are-formed` (markdown, tables and code fences are
  stripped first) and, since v1.4.0, a corpus generated from the engine's own
  grammar. Roughly 44,000 tokens over 5,600 sentences are counted by default.
- The model adapts during a session: every user turn and every reply is counted
  as it happens, so later predictions reflect the words actually in use.
- Responses now choose between the alternative wordings a policy offers instead
  of always using the first one. The first wording remains canonical, and the
  statistical model only overrides it when it is clearly more probable; the
  decision, both scores and the margin are recorded.
- Added `--predict` and `--continue` CLI modes and the `/predict`, `/continue`
  and `/model` session commands. `--continue` reports the probability and the
  context size behind every predicted token, is deterministic by default, and
  stops when the counts no longer support a continuation.
- Every turn now produces a next-token report (`EngineResult.prediction`) with
  ranked candidates, the response's mean log-probability and the model's size.
  It is included in `--json` output and shown as a `token prediction` stage in
  the reasoning trace.
- `wordgen/train.py` and therefore `./train.sh` now report the model's order,
  counted tokens, sentences and counted continuations alongside the existing
  knowledge statistics.
- Removed the stale README and change-log section that described a PyTorch
  character-level GRU under `neural/`. That directory is not part of this
  project, and the documentation should not claim a neural path that does not
  exist. The project's documented position is now consistent: no LLM and no
  neural network anywhere in the engine.
- Added `tests/test_predictor.py` (16 tests): ranking and probability ordering,
  backoff for unseen contexts, fluency scoring, adaptive counting, vocabulary-
  constrained deterministic generation, selector behaviour, corpus assembly,
  per-turn reports and trace integration, and both new CLI modes. The suite now
  contains 67 tests.

## Removed claims

The previous README described a PyTorch GRU prototype, its download script and
DailyDialog licensing. Those files were never present in this folder, so the
documentation promised a path that could not be run. The README, `VERSION.txt`
and the change log now describe only what this project actually contains.

## Word-by-word composition, no sentence bank (v1.4.0)

- Removed `genesis-dialogue.jsonl`, which held 64 stored reply sentences
  ("response policies"). The project now contains no bank of replies to retrieve
  or pick from.
- Added `wordgen/speaker.py`, a clause realiser that builds every sentence from
  grammatical roles: auxiliary order, do-support, negation placement,
  subject–verb agreement (including the plural heuristic and irregular forms),
  pronoun/particle order ("carry it out" against "carry out the box"),
  perfect and progressive aspect, wh- and yes/no-question inversion, subject
  questions, embedded clauses, imperatives and punctuation.
- Added `wordgen/wording.py`, which states each communicative function (greet,
  thank, refuse an action, disclaim personal preferences, report uncertainty,
  define a term, compare concepts, recall a measurement, acknowledge an event,
  reflect an opinion, ask each kind of follow-up) and composes it from clause
  specifications and grounded content.
- Where the grammar licenses more than one structure or verb, each complete
  candidate is scored with the counted token statistics and the most probable is
  spoken. Every emitted token is recorded with its probability, and the reply's
  mean log-probability is reported in the trace and in `--json` output.
- Added `wordgen/bootstrap.py`. A statistical model needs text in the register it
  must speak, and the project downloads nothing, so the engine generates a
  corpus from its own grammar and lexical data at startup. The corpus is
  deduplicated, used only as counts, and never retrieved: replies are always
  composed fresh.
- The knowledge, realiser and conversation layers now call the wording layer
  instead of rendering stored sentences. `KnowledgeBase` keeps cue word lists
  only, and `stats()` no longer reports response policies.
- Uncertainty detection in `knowledge.answer()` is now an explicit flag rather
  than a search for template wording, so it cannot drift when wording changes.

## Repository cleanup (v1.4.0)

- Deleted `txt_files/`, a mirror of the whole project (61 files, 1.9 MB) whose
  copies of the word list and knowledge file were byte-identical to the
  originals and whose module copies were stale near-duplicates.
- Removed the duplicated definition shared by `cell` and `cell biology`; cell
  biology now has its own curated definition.
- Deduplicated repeated cue forms inside the dialogue-lexicon records. The word
  inventory contains no duplicate lines, and every concept term is unique.
- Moved the long-form documentation into `docs/` (`IMPROVEMENTS.md`,
  `KNOWLEDGE.md`, `THINKING_MODE.md`) so the project root holds only the
  entry point, the scripts, the data files and the package.
- Removed dead helpers left by the template path (`_SafeFormat`, placeholder
  filling) and generated caches.

## Tests (v1.4.0)

- Added `tests/test_speaker.py`: agreement, negation with do-support, perfect and
  progressive aspect, question inversion, subject questions, particle order,
  imperatives, embedded clauses, per-token probabilities, deterministic wording
  choice, definition articles, follow-up question punctuation, identity
  sentences, absence of a sentence bank, and per-turn generation reports.
- The suite now contains 84 tests, all passing.

## Conversation state and parameter accounting (v1.5.0)

- Added `wordgen/social.py`: a conversational-rituals layer that recognises
  greetings (including time of day), small talk about the engine without
  claiming feelings, farewells, backchannels, name introductions and recall,
  recaps of the session, requests to repeat or to continue, and requests for
  help. Every reply is composed from clause grammar; no exchange is stored.
- Extended `DialogueState` with discourse state: the focus topic, the user's
  name, the last answer (so it can be repeated), the topics discussed so far,
  and the question the assistant is waiting on.
- Short replies such as "The taste." or "No." are now read as answers to the
  assistant's own question, acknowledged, and followed up on the same topic,
  instead of being treated as a new command or an unknown message.
- Added continuation: "tell me more about compilers" elaborates the loaded
  record; an unknown concept produces an explicit statement that nothing more
  is loaded, plus a question about what the user wants to know.
- The speaker now skips sentences it has just spoken when another licensed
  wording exists, so repeated conversational moves vary instead of looping.
  Determinism is preserved: the same prompt in the same state still produces the
  same reply.
- Added `TokenPredictor.capacity()` and a "Parameter equivalents" section to
  `/model`, `--json` and `train.sh`: one learned unit here is one counted
  (context, token) cell, of which this build has 59,619, against 124M weights in
  GPT-2 small (about 2,080x more). The full explanation is in
  `docs/PARAMETERS.md`.
- Added `tests/test_conversation.py` (16 tests) covering the rituals, answers to
  the assistant's question, recap, repetition, continuation, variety and the
  capacity arithmetic. The suite now contains 100 tests.

## Millions of counted cells (v1.6.0)

- Replaced the dictionary-of-tuples count table with `wordgen/countstore.py`:
  44-bit context hashes and 20-bit token ids packed into 64-bit cells, counted in
  chunks and merged into sorted integer arrays, with per-context totals and type
  counts precomputed. Lookups are binary searches, so millions of cells fit in a
  few tens of megabytes instead of hundreds.
- Raised the model from a 4-gram over 44,100 tokens to a 5-gram over 777,280
  tokens in 111,643 sentences: **1,527,800 counted (context, token) cells and
  897,508 distinct contexts**, against 59,619 before (25.6x).
- Rewrote `wordgen/bootstrap.py` to sample the loaded noun, verb, adjective,
  adverb and preposition inventories into twelve of the engine's own
  constructions, seeded and deduplicated, instead of walking a small fixed set
  of objects. This is what supplies the diverse four-token contexts the larger
  model needs; the output is still only counts, never a reply.
- Tuned the discount from 0.75 to 0.9 on held-out generated text. The same
  mechanism now predicts held-out sentences at perplexity 33.5, against 60.5 at
  the old scale (45% lower).
- Added a counted-cell cache in `.wordgen-cache/`, keyed by the sizes and
  modification times of the data files and the modules that shape the corpus.
  The first build takes about 14 seconds; later starts load in about 0.1
  seconds. Stale caches are deleted, `clean.sh` removes the directory, and a
  read-only workspace simply rebuilds.
- `/model`, `--json` (`capacity`) and `train.sh` now report 1.53M learned units,
  1.232% of GPT-2 small or one unit per 81 weights. `docs/PARAMETERS.md` records
  the arithmetic and the perplexity measurements.
- The suite now has 101 tests, including a cache-reload test and assertions that
  the counted table is in the millions.
