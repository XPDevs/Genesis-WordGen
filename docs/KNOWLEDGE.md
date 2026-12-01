# Genesis-SPT-7.0 knowledge architecture

Genesis-SPT-7.0 is a conventional, rule-based language engine by XPDevs. It
does not use a neural language model or any external AI service, and it stores
no replies: every sentence it says is composed from grammar, grounded content
and counted token statistics.

## Loaded data files

- `data/british-words.txt` — the surface-form word inventory. A word appearing
  here is not automatically a verified definition.
- `data/how-sentences-are-formed` — the human-readable British English grammar
  specification. Its prose and examples are also counted by the predictor.
- `data/genesis-knowledge.jsonl` — concepts, definitions, taxonomic `is_a`
  links, properties, identity and capability records.
- `data/genesis-dialogue-lexicon.jsonl` — relation vocabulary, question cues
  and emotion/preference cue word lists. These are *words*, never sentences.

A full inventory of what the engine knows, and of every source the statistics
are counted from, is in [`DATA.md`](DATA.md).

There is no response-template file. The former `genesis-dialogue.jsonl`
contained 64 sentence templates; it has been removed, and replies are composed
instead (see `wordgen/wording.py` and `wordgen/speaker.py`).

## Knowledge scale

The concept file contains 831 curated records across computing, programming,
language, mathematics, science, biology, physics, chemistry, society, logic,
geography, health and general reasoning. The word inventory is far larger, but
those word forms do not each have a verified definition. The project does not
claim to be a complete dictionary or encyclopaedia.

Each concept record can include:

- `term`: canonical concept name
- `aliases`: alternative names
- `definition`: explanation grounded in the project's curated data
- `domain`: subject area
- `is_a`: parent concepts used by symbolic category inference
- `properties`: explicit structured properties
- `relations`: reserved for typed relations
- `source`: provenance label
- `confidence`: editorial confidence estimate, not a model probability

## Conversational knowledge

Dialogue facts are extracted from what the user explicitly says and are held in
memory for the current session. The system can retrieve certain measurements,
preferences, purchases, study topics, work relationships and location
statements in follow-up questions. It stores the source utterance and marks
recalled facts as grounded in the conversation. It does not independently verify
what the user says.

## How replies get their words

1. A communicative function is selected from the meaning and context (define,
   report uncertainty, acknowledge an event, ask a follow-up, recall a fact).
2. The function produces clause specifications: subject, verb lemma, tense,
   aspect, modality, negation, complements, embedded clauses.
3. `wordgen/speaker.py` applies English grammar to those specifications:
   auxiliary order, do-support, subject–verb agreement, particle placement,
   question inversion, punctuation.
4. Where the grammar licenses more than one structure or verb, each complete
   candidate is scored with the counted token statistics and the most probable
   is spoken. Every emitted token is recorded with its probability.

## Statistical counts over the same files

`wordgen/predictor.py` counts tokens in the files above, in the live session,
and in a corpus generated from the engine's own grammar (`wordgen/bootstrap.py`,
deduplicated). The generated corpus exists only as counts: it is never retrieved
or returned, and it exists so that the model has statistics in the register the
engine speaks. Adding a definition or a concept to `data/genesis-knowledge.jsonl`
changes both what the engine can say and what it predicts next; no retraining
step is needed.

## How to add knowledge

Add one JSON object per line to `data/genesis-knowledge.jsonl`. Give the concept a
unique `term`, a definition, domain and only justified relationships. Add
alternate forms to `aliases`. If a parent concept is not present or the
relationship is not recorded, the engine should not infer it as established
fact.

Add relation or query vocabulary to `data/genesis-dialogue-lexicon.jsonl` to extend
supported user-fact relations, and cue words to extend emotion/intent
recognition. Keep every file valid JSON Lines, and do not duplicate a
definition or a cue form: `wordgen/knowledge.py` reports malformed records, and
the project deliberately ships none.

## Limitations

The system is not equivalent to a modern large language model. It generalises
through explicit grammar, lexical information, structured knowledge retrieval
and symbolic rules. It cannot reliably answer arbitrary factual questions
without suitable knowledge or a relevant reasoning procedure. It prefers an
explicit uncertainty response to inventing an answer. Dialogue memory lasts only
for the active session.
